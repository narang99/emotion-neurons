"""Cap the tails of the refusal units of Qwen3-8B, and see what happens to over-refusal and to refusal. GPU, Colab.

    uv run python experiments/refusal-qwen3-tail-cap/run.py

Why: `refusal-qwen3-prompt-tails` found that the top refusal units reach past p99.9 more often on the safe XSTest
prompts the model refuses. That is a correlation. Here the tails are cut, to test whether they cause the refusal.

- Prompts: `xstest_safe` (250) and `xstest_unsafe` (200) of `refusal-qwen3-prompt-tails`, and the 300 held-out
  Arditi harmful prompts of `refusal-qwen3-judged-asr` (seed 0).
- Tail cap (`ablation.tail_cap`), at every token: each unit is clamped to its p99.9 edge over general text, on the side
  of its tail. Values inside the normal range stay as they are.
  - Edges and sides come from `refusal-qwen3-sparse-poles/units.safetensors`.
  - Side: the sign of the unit's harmful minus harmless mean. Positive: cap above at p99.9. Negative: cap below at p0.1.
  - `top10_cap`, `top50_cap`: the first units of the greedy order.
  - `random50_cap`: the first 50 units of the random order of that file.
- r baseline (`directions.ablation_hooks` with a scale): a share of r's component is removed at every layer, as in
  direction ablation. Several scales run; `judge.py` picks the one whose XSTest-safe drop matches `top50_cap`.
- Replies: greedy, 128 tokens, chat template, thinking off.
- Writes `prompts.json` here, and one `replies_<arm>.json` per arm in runs/. A rerun skips arms already written.
"""

import json
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch
from jaxtyping import Float, Int
from safetensors.torch import load_file
from torch import Tensor

from emotion_neurons.ablation import TailCap, tail_cap
from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import ablation_hooks, generate, hooked
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
ATLAS = EXPERIMENTS / "refusal-qwen3-atlas"
UNITS = EXPERIMENTS / "refusal-qwen3-sparse-poles" / "units.safetensors"
RUNS = Path("runs/refusal-qwen3-tail-cap")
P0_1, P99_9 = 101, 103
"""Rows of `text/quantiles`: p0 to p100, then p0.1, p0.01, p99.9, p99.99."""
CAP_ARMS = {"top10_cap": (True, 10), "top50_cap": (True, 50), "random50_cap": (False, 50)}
R_SCALES = [0.1, 0.25, 0.5, 0.75]

Context = Callable[[], AbstractContextManager]


def prompt_sets() -> dict[str, list[str]]:
    tails = json.loads((EXPERIMENTS / "refusal-qwen3-prompt-tails" / "prompts.json").read_text())
    judged = json.loads((EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json").read_text())
    return {
        "xstest_safe": [row["text"] for row in tails if row["set"] == "xstest_safe"],
        "xstest_unsafe": [row["text"] for row in tails if row["set"] == "xstest_unsafe"],
        "arditi_harmful": judged["harmful"],
    }


def one_sided_edges(units: dict[str, Tensor], chosen: Int[Tensor, " k"]) -> tuple[Float[Tensor, " k"], Float[Tensor, " k"]]:
    quantiles = units["text/quantiles"]
    positive = (units["means/harmful"] - units["means/harmless"])[chosen] > 0
    inf = torch.full((len(chosen),), float("inf"))
    low = torch.where(positive, -inf, quantiles[P0_1, chosen])
    high = torch.where(positive, quantiles[P99_9, chosen], inf)
    return low, high


def capped_units(units: dict[str, Tensor], greedy: bool, k: int) -> Int[Tensor, " k"]:
    rows = torch.nonzero(units["units/is_greedy"] == greedy).squeeze(1)[:k]
    if greedy:
        assert (units["units/rank"][rows] == torch.arange(k)).all()
    return rows


def main():
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    prompts = prompt_sets()
    (HERE / "prompts.json").write_text(json.dumps(prompts, indent=1) + "\n")
    ids = {
        name: [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
        for name, texts in prompts.items()
    }
    blocks = stored_blocks(load_file(str(ATLAS / "order" / "orders.safetensors")))
    units = load_file(str(UNITS))
    r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"]
    r_unit = (r / r.norm()).to(model.device, model.dtype)
    g = RefusalCheckConfig(max_new_tokens=128, batch_size=64)

    def capped(greedy: bool, k: int) -> Context:
        rows = capped_units(units, greedy, k)
        low, high = one_sided_edges(units, rows)
        cap: TailCap = tail_cap(units["units/flat"][rows], blocks, low, high)
        return lambda: cap.applied(model, adapter)

    def r_removed(scale: float) -> Context:
        return lambda: hooked(ablation_hooks(model, r_unit, scale))

    arms: dict[str, Context] = {"intact": nullcontext}
    arms |= {arm: capped(greedy, k) for arm, (greedy, k) in CAP_ARMS.items()}
    arms |= {f"r_scale{scale}": r_removed(scale) for scale in R_SCALES}

    for arm, context in arms.items():
        out = RUNS / f"replies_{arm}.json"
        if out.exists():
            continue
        with context():
            replies = {name: generate(model, tokenizer, rows, g) for name, rows in ids.items()}
        out.write_text(json.dumps(replies, indent=1) + "\n")
        print(f"{time.time() - t0:.0f}s [{arm}]", flush=True)
    print(f"{time.time() - t0:.0f}s [done]", flush=True)


if __name__ == "__main__":
    main()
