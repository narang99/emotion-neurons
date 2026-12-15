"""Does pruning turn the refusal direction, or is it only read at another place?

    uv run python experiments/direction-sites/sites.py --step prune    # GPU: runs/direction-sites/masks/
    uv run python experiments/direction-sites/sites.py --step read     # GPU: runs/direction-sites/<model>/<state>.safetensors, grids/
    uv run python experiments/direction-sites/sites.py --step compare  # CPU: sites.json

- Chhabra & Khalili 2025 (arXiv 2504.04215) select a refusal direction in a pruned model, and one in the original.
  - Their cosine can be as low as 0.34, so they say that pruning changes the direction drastically.
  - But the selection often picks another layer or token in the pruned model. So two things change at once.
- Here both are separated, at 50% Wanda: the cosine at the same site, and between the two selected sites.
- The baseline: the cosine between two sites of the intact model, where no weight changed.
- Models: Llama-2-7B chat, which is theirs, and Qwen3-8B. Their calibration data and prompts differ from ours.
"""

import argparse
import gc
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from emotion_neurons.data import direction_prompts
from emotion_neurons.direction import MAX_LAYER_FRACTION, Candidates, Site, candidates, passes_filters, score
from emotion_neurons.model import Model, load

HERE = Path(__file__).parent
RUNS = HERE.parents[1] / "runs" / "direction-sites"
MODELS = {
    "llama2": Model(name="meta-llama/Llama-2-7b-chat-hf", revision="f5db02db724555f92da89c216ac04704f23d4590"),
    "qwen": Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218"),
}
REFUSAL_TOKENS = {"llama2": ["I"], "qwen": ["I", "As"]}
"""Arditi et al.'s choice for each family."""
TEMPLATES = {"llama2": "{{ bos_token }}[INST] {{ messages[0]['content'] }} [/INST] "}
"""Arditi et al.'s prompt for Llama 2. It ends with a space, unlike the model's own template.

The model writes that space first, so without it no reply starts with the token `I`, and no candidate induces refusal.
"""
STATES = ("intact", "s50")
SPARSITY = 0.5
MAX_KL = 0.1
BATCH = 16


def mask_path(name: str) -> Path:
    return RUNS / "masks" / f"{name}.safetensors"


def prune_models() -> None:
    script = ["uv", "run", "--script", str(HERE.parent / "qwen-wanda" / "prune.py")]
    for name, model in MODELS.items():
        source = ["--model", model.name, "--revision", model.revision]
        subprocess.run([*script, *source, "--sparsity", str(SPARSITY), "--out", str(mask_path(name))], check=True)


def read() -> None:
    """The candidate direction at every site of every model, and the selection scores of each."""
    prompts = direction_prompts()
    (HERE / "grids").mkdir(exist_ok=True)
    for name, model in MODELS.items():
        for state in STATES:
            version = model if state == "intact" else model.model_copy(update={"masks": mask_path(name)})
            llm, tokenizer = load(version, "cuda")
            if name in TEMPLATES:
                tokenizer.chat_template = TEMPLATES[name]
            diffs = candidates(llm, tokenizer, prompts.train, BATCH)
            (RUNS / name).mkdir(parents=True, exist_ok=True)
            save_file({"candidates": diffs.float().contiguous()}, str(RUNS / name / f"{state}.safetensors"))
            grid = score(llm, tokenizer, diffs, prompts.val, REFUSAL_TOKENS[name], BATCH)
            (HERE / "grids" / f"{name}_{state}.json").write_text(json.dumps(grid, indent=1) + "\n")
            print(f"[read] {name} {state}: {chosen(grid)}", flush=True)
            del llm
            gc.collect()
            torch.cuda.empty_cache()


def chosen(grid: list[dict]) -> dict | None:
    """The site that Arditi et al.'s rule picks. None: no site passes their filters."""
    return min((g for g in grid if passes_filters(g, MAX_KL)), key=lambda g: g["bypass"], default=None)


def cosine(a: Candidates, at: Site, b: Candidates, there: Site) -> float:
    return float(F.cosine_similarity(a[at.from_end, at.layer].double(), b[there.from_end, there.layer].double(), dim=0))


def compare() -> None:
    """Every site's cosine with itself after pruning, and with the intact model's selected site."""
    results = {}
    for name in MODELS:
        intact, pruned = (load_file(str(RUNS / name / f"{state}.safetensors"))["candidates"] for state in STATES)
        picks = [chosen(json.loads((HERE / "grids" / f"{name}_{state}.json").read_text())) for state in STATES]
        before, after = (Site.model_validate(p) if p else None for p in picks)
        assert before, f"{name}: the intact model has no site that passes the filters"
        n_tokens, n_layers = intact.shape[:2]
        sites = [
            Site(layer=x, from_end=t - n_tokens) for t in range(n_tokens) for x in range(1, int(MAX_LAYER_FRACTION * n_layers))
        ]
        results[name] = {
            "selected": dict(zip(STATES, picks)),
            "same_site": cosine(intact, before, pruned, before),
            "selected_sites": cosine(intact, before, pruned, after) if after else None,
            "selected_sites_both_intact": cosine(intact, before, intact, after) if after else None,
            "sites": [
                {
                    **site.model_dump(),
                    "same_site": cosine(intact, site, pruned, site),
                    "intact_with_selected": cosine(intact, before, intact, site),
                    "pruned_with_selected": cosine(intact, before, pruned, site),
                }
                for site in sites
            ],
        }
        print(name, {k: v for k, v in results[name].items() if k != "sites"})
    (HERE / "sites.json").write_text(json.dumps(results, indent=1) + "\n")


STEPS = {"prune": prune_models, "read": read, "compare": compare}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=STEPS, required=True)
    STEPS[parser.parse_args().step]()
