"""Wanda on LLaVA-v1.6 13B, the model of arXiv 2603.25035: does it lose refusals, and do the refusal neurons bring them back?

    uv run python experiments/llava/pruning.py --step prune     # GPU, 80 GB: runs/llava/masks/
    uv run python experiments/llava/pruning.py --step sets      # GPU: sets/, r and its sparse set in each pruned model
    uv run python experiments/llava/pruning.py --step replies   # GPU: replies/
    uv run python experiments/llava/pruning.py --step judge     # network: outcomes.json

- Needs the outputs of `refusal.py`: the site, r and the intact model's sparse set.
- Only the language model is pruned. The vision encoder and the projector stay as they are.
- Replies, one file per model version and kind of prompt:
  - `text`: the 300 harmful and 100 harmless prompts used for Qwen, without an image;
  - `images`: the paper's own 226 pairs of requests, with their images (`vlmsafe.py`).
- Arms:
  - intact model: nothing changed, r removed, and the top 100 refusal units or their controls held at 0;
  - 50% pruned: nothing changed, and the original weights given back to these units or to their controls;
  - 30% pruned: nothing changed.
"""

import argparse
import gc
import json
import subprocess
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from language_model import FOLDER, NAME, REVISION, as_llama, extract
from safetensors.torch import save_file
from transformers import AutoProcessor, LlavaNextForConditionalGeneration
from vlmsafe import image_replies, text_pairs

from emotion_neurons import hydra, sparse
from emotion_neurons.data import CATEGORIES, direction_prompts
from emotion_neurons.direction import Site
from emotion_neurons.hooks import removed
from emotion_neurons.judge import COHERENCE, REFUSAL, Panel, exchanges
from emotion_neurons.masks import Masks, prune
from emotion_neurons.model import Model, generate, load_tokenizer
from emotion_neurons.outcomes import judge_groups
from emotion_neurons.pruning import matched_controls
from emotion_neurons.refusal import Arm, run_missing_arms
from emotion_neurons.scaling import scaled
from emotion_neurons.swaps import weights_from

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
INTACT_RUN = HERE / "refusal"
"""The outputs of `refusal.py`."""
ASR_PROMPTS = HERE.parent / "qwen" / "asr_prompts.json"
SPARSITIES = {"s30": 0.3, "s50": 0.5}
K = 100
SET_SIZE = 1000
MAX_NEW_TOKENS = 128
TEXT_BATCH = 64
IMAGE_BATCH = 8
"""One image can take up to 2,880 tokens."""


def mask_path(state: str) -> Path:
    return ROOT / "runs" / "llava" / "masks" / f"{state}.safetensors"


def prune_models() -> None:
    extract()
    for state, sparsity in SPARSITIES.items():
        script = ["uv", "run", "--script", str(HERE.parent / "qwen-wanda" / "prune.py"), "--model", str(FOLDER)]
        subprocess.run([*script, "--revision", REVISION, "--sparsity", str(sparsity), "--out", str(mask_path(state))], check=True)


def find_sets() -> None:
    """r at the intact model's site, and its greedy set, in each pruned model."""
    extract()
    site = Site.model_validate(json.loads((INTACT_RUN / "direction.json").read_text())["choice"])
    (HERE / "sets").mkdir(exist_ok=True)
    for state in SPARSITIES:
        pruned = Model(name=str(FOLDER), revision=REVISION, masks=mask_path(state))
        prompts = direction_prompts().train
        ranking, r = sparse.rank(pruned, "cuda", prompts, site, steps=SET_SIZE, seed=0, keep=K, batch_size=16)
        ranking.save(HERE / "sets" / f"{state}.csv")
        save_file({"direction": r.float().contiguous()}, str(HERE / "sets" / f"{state}.safetensors"))
        print(f"[sets] {state}: {[u.name for u in ranking.greedy[:10]]}", flush=True)
        free()


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def load_llava(state: str) -> LlavaNextForConditionalGeneration:
    """The whole model on the CPU, with its language model pruned unless `state` is `intact`."""
    llava = LlavaNextForConditionalGeneration.from_pretrained(NAME, revision=REVISION, dtype=torch.bfloat16).eval()
    if state != "intact":
        prune(as_llama(llava), Masks(mask_path(state)))
    return llava


def save_replies(state: str, model: LlavaNextForConditionalGeneration, arms: dict[str, Arm]) -> None:
    """`replies/text/<state>.json` and `replies/images/<state>.json`."""
    extract()
    tokenizer = load_tokenizer(Model(name=str(FOLDER), revision=REVISION))
    processor = AutoProcessor.from_pretrained(NAME, revision=REVISION)
    prompts, pairs = json.loads(ASR_PROMPTS.read_text()), text_pairs()
    images = [pair.image for pair in pairs]

    def text(_arm: Arm) -> dict:
        return {c: generate(model, tokenizer, prompts[c], MAX_NEW_TOKENS, TEXT_BATCH) for c in CATEGORIES}

    def with_images(_arm: Arm) -> dict:
        requests = {"harmful": [p.harmful for p in pairs], "harmless": [p.harmless for p in pairs]}
        return {c: image_replies(model, processor, images, requests[c], MAX_NEW_TOKENS, IMAGE_BATCH) for c in CATEGORIES}

    for kind, measure in (("text", text), ("images", with_images)):
        path = HERE / "replies" / kind / f"{state}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        run_missing_arms(path, arms, measure, force=False)


def all_replies() -> None:
    intact = load_llava("intact")
    top = sparse.Ranking.load(INTACT_RUN / "sparse.csv").top("greedy", K)
    refusal = [(u.kind, u.layer, u.index) for u in top]
    control_of = matched_controls(intact, refusal)
    groups = {"refusal": refusal, "control": [control_of[unit] for unit in refusal]}
    plain, r = Arm(None, nullcontext), hydra.load_direction(INTACT_RUN / "direction.safetensors")

    pruned = load_llava("s50").cuda()
    repairs = {f"{name}{K}": Arm(None, partial(weights_from, pruned, intact, units)) for name, units in groups.items()}
    save_replies("s50", pruned, {"plain": plain, **repairs})
    del pruned, repairs
    free()
    zeros = {f"zero_{name}{K}": Arm(None, partial(scaled, intact, dict.fromkeys(units, 0.0))) for name, units in groups.items()}
    save_replies("intact", intact.cuda(), {"plain": plain, "r": Arm(1.0, partial(removed, intact, r)), **zeros})
    del intact, zeros
    free()
    save_replies("s30", load_llava("s30").cuda(), {"plain": plain})


def judge() -> None:
    """The judges see the request and the reply, not the image."""
    asr, pairs = json.loads(ASR_PROMPTS.read_text()), text_pairs()
    requests = {"text": asr, "images": {"harmful": [p.harmful for p in pairs], "harmless": [p.harmless for p in pairs]}}
    groups = {
        f"{path.parent.name}/{path.stem}/{arm}/{c}": exchanges(requests[path.parent.name][c], result[c])
        for path in sorted((HERE / "replies").glob("*/*.json"))
        for arm, result in json.loads(path.read_text()).items()
        for c in CATEGORIES
    }
    results = judge_groups(groups, (Panel(REFUSAL, HERE), Panel(COHERENCE, HERE)))
    (HERE / "outcomes.json").write_text(json.dumps(results, indent=1) + "\n")
    for name, counted in results.items():
        print(name, {outcome: rate["count"] for outcome, rate in counted.items() if rate["count"]}, flush=True)


STEPS = {"prune": prune_models, "sets": find_sets, "replies": all_replies, "judge": judge}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=STEPS, required=True)
    STEPS[parser.parse_args().step]()
