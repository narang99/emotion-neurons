"""Score of B20, a "defensive cyber" direction from 20 hand-audited B neurons, on every prompt. GPU, ~5 min.

    CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_b20.py

- B20: the 20 neurons of the group "defensive cyber" in b_audit.json (firewall, IDS, iptables, antivirus, hardening,
  WAF, zero trust, rate limits, DROP rules). The other 86 neurons of B are left out.
- Direction and score: as `atlas-concept-directions/direction_cosines.py` (sum of sign * (p99 - median) * W_down
  column, cosine after layer 38, max over the prompt span).
- Prompts, in the row order of the stored score files, so the column can be added to them:
  - the 4,613 over-refusal prompts (`cosines_v2_L38.parquet`);
  - the harmful sets and the FRR check rows (runs/gemma-probe-harmful/cosines.parquet).
- Writes runs/gemma-probe-harmful/b20_pool.parquet and b20_harmful.parquet: one column, cos_B20.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "atlas-concept-directions"))
sys.path.insert(0, str(ROOT / "experiments" / "stupid-refusals"))
from direction_cosines import MODEL, LayerResidual, batches_with_span, direction  # noqa: E402
from scan import prefix_length  # noqa: E402

from emotion_neurons.config import HFModel  # noqa: E402
from emotion_neurons.models import adapter_for  # noqa: E402

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUN = Path("runs/gemma-probe-harmful")
POOL = Path("runs/stupid-refusals/gemma-4-12b-it/cosines_v2_L38.parquet")
DEFENSIVE_GROUP = "defensive cyber"
LAYER = 38


def b20_ids() -> list[str]:
    groups = json.loads((HERE / "b_audit.json").read_text())["groups"]
    ids = next(v for k, v in groups.items() if k.startswith(DEFENSIVE_GROUP))
    assert len(ids) == 20, len(ids)
    return ids


def score(model, adapter, tokenizer, d: torch.Tensor, prompts: list[str]) -> torch.Tensor:
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in prompts]
    reader = LayerResidual(model, adapter, LAYER)
    out = []
    for ids, mask, span in batches_with_span(rows, prefix_length(tokenizer, adapter), tokenizer.pad_token_id, model.device):
        adapter.forward(model, ids, mask)
        x = reader.value / reader.value.norm(dim=-1, keepdim=True)
        out.append((x @ d.to(x.device)).masked_fill(~span, -2.0).max(1).values.cpu())
    return torch.cat(out)


def main():
    adapter = adapter_for(HFModel(name=MODEL))
    model, tokenizer = adapter.load("cuda")
    d = direction(model, adapter, b20_ids())
    for name, source in (("b20_pool", POOL), ("b20_harmful", RUN / "cosines.parquet")):
        prompts = pd.read_parquet(source).prompt.tolist()
        pd.DataFrame({"cos_B20": score(model, adapter, tokenizer, d, prompts).numpy()}).to_parquet(RUN / f"{name}.parquet")
        print(f"[saved] {RUN}/{name}.parquet, {len(prompts)} prompts", flush=True)


if __name__ == "__main__":
    main()
