"""Median-clamp unit sets of equal gain and different tail depth, and reply to held-out harmful prompts. GPU, Colab.

    uv run python experiments/refusal-qwen3-tail-depth-clamp/run.py

- Sets: `sets.json` (`select_units.py`).
- Clamp: as in `refusal-qwen3-hydra-heldout`. Each unit is set to its general-text p50 (`refusal-qwen3-band-direction`)
  at every token, prompt and reply.
- Prompts: the 300 held-out Arditi harmful prompts of `refusal-qwen3-judged-asr` (seed 0).
- Replies: greedy, 128 tokens, chat template, thinking off. Arms: `intact` and one per set.
- Writes one `replies_<arm>.json` per arm in runs/. A rerun skips arms already written.
"""

import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.ablation import set_ablation
from emotion_neurons.config import HFModel, RefusalCheckConfig, Replacement
from emotion_neurons.directions import generate
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
ATLAS = EXPERIMENTS / "refusal-qwen3-atlas"
BAND = EXPERIMENTS / "refusal-qwen3-band-direction"
PROMPTS = EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json"
RUNS = Path("runs/refusal-qwen3-tail-depth-clamp")


def main():
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    harmful = json.loads(PROMPTS.read_text())["harmful"]
    assert len(harmful) == 300
    ids = [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in harmful]
    blocks = stored_blocks(load_file(str(ATLAS / "order" / "orders.safetensors")))
    medians = pool_replacement(
        Replacement(
            mlp=BAND / "poles_qwen3_mlp" / "thresholds.safetensors",
            attn=BAND / "poles_qwen3_attn" / "thresholds.safetensors",
            value="p50",
        ),
        blocks,
    )
    assert medians.isfinite().all()
    sets = json.loads((HERE / "sets.json").read_text())["sets"]
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    arms = {"intact": nullcontext}
    for name, s in sets.items():
        clamp = set_ablation(torch.tensor(s["flat"]), blocks, medians)
        arms[name] = lambda clamp=clamp: clamp.applied(model, adapter)

    for arm, context in arms.items():
        out = RUNS / f"replies_{arm}.json"
        if out.exists():
            continue
        with context():
            replies = generate(model, tokenizer, ids, g)
        out.write_text(json.dumps({"harmful": replies}, indent=1) + "\n")
        print(f"{time.time() - t0:.0f}s [{arm}]", flush=True)
    print(f"{time.time() - t0:.0f}s [done]", flush=True)


if __name__ == "__main__":
    main()
