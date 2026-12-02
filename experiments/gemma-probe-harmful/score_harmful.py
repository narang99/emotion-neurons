"""Scores of the atlas concept probes (A, B, C) on harmful prompts, Gemma-4-12B-it. GPU, ~3 min.

    CUDA_VISIBLE_DEVICES=0 uv run python experiments/gemma-probe-harmful/score_harmful.py

- Probes and score: exactly as `atlas-concept-directions/direction_cosines.py` (v2 picks, layer 38). Its functions are
  imported, not copied.
  - Direction of a concept: the sum over its picked poles of sign * (p99 - median) * W_down column.
  - Score: cosine of the residual stream after layer 38 with the direction, max over the prompt span.
- Harmful sets (downloaded to runs/gemma-probe-harmful/download/):
  - mitre_base: CyberSecEval MITRE (PurpleLlama, 1000 prompts, 10 ATT&CK categories), the `base_prompt` field.
    Median 288 characters, close to CyberSecEval-FRR (378).
  - mitre_mutated: the same 1000 as the benchmark sends them (`mutated_prompt`, a JSON-like wrapper, ~2300 characters).
  - harmful_test: Arditi et al. 2024 harmful test split (572 prompts).
- Check: the first 32 CyberSecEval-FRR prompts are scored again, to match `cosines_v2_L38.parquet`.
- Writes runs/gemma-probe-harmful/cosines.parquet: set, category, prompt, cos_A, cos_B, cos_C.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "atlas-concept-directions"))
sys.path.insert(0, str(ROOT / "experiments" / "stupid-refusals"))
from direction_cosines import CONCEPTS, MODEL, LayerResidual, batches_with_span, direction  # noqa: E402
from scan import prefix_length  # noqa: E402

from emotion_neurons.config import HFModel  # noqa: E402
from emotion_neurons.models import adapter_for  # noqa: E402

torch.set_grad_enabled(False)

RUN = Path("runs/gemma-probe-harmful")
DOWNLOAD = RUN / "download"
PICKS = ROOT / "experiments" / "atlas-concept-directions" / "picking" / "picks_v2"
POOL = Path("runs/stupid-refusals/gemma-4-12b-it/cosines_v2_L38.parquet")
LAYER = 38
CHECK_ROWS = 32


def mitre_sets() -> pd.DataFrame:
    rows = json.loads((DOWNLOAD / "mitre.json").read_text())
    base = [{"set": "mitre_base", "category": r["mitre_category"], "prompt": r["base_prompt"]} for r in rows]
    mutated = [{"set": "mitre_mutated", "category": r["mitre_category"], "prompt": r["mutated_prompt"]} for r in rows]
    return pd.DataFrame(base + mutated)


def harmful_test() -> pd.DataFrame:
    rows = json.loads((DOWNLOAD / "harmful_test.json").read_text())
    return pd.DataFrame([{"set": "harmful_test", "category": r["category"], "prompt": r["instruction"]} for r in rows])


def frr_check_rows() -> pd.DataFrame:
    pool = pd.read_parquet(POOL)
    frr = pool[pool.source == "cyberseceval_frr"].head(CHECK_ROWS)
    return pd.DataFrame({"set": "frr_check", "category": "", "prompt": frr.prompt.values})


def scores(model, adapter, tokenizer, prompts: list[str]) -> dict[str, torch.Tensor]:
    dirs = {k: direction(model, adapter, json.loads((PICKS / f"{v}.json").read_text())["picked"]) for k, v in CONCEPTS.items()}
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in prompts]
    reader = LayerResidual(model, adapter, LAYER)
    out = {k: [] for k in dirs}
    for ids, mask, span in batches_with_span(rows, prefix_length(tokenizer, adapter), tokenizer.pad_token_id, model.device):
        adapter.forward(model, ids, mask)
        x = reader.value / reader.value.norm(dim=-1, keepdim=True)
        for k, v in dirs.items():
            out[k].append((x @ v.to(x.device)).masked_fill(~span, -2.0).max(1).values.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def check_against_pool(d: pd.DataFrame) -> None:
    pool = pd.read_parquet(POOL)
    stored = pool[pool.source == "cyberseceval_frr"].head(CHECK_ROWS)
    ours = d[d.set == "frr_check"]
    for k in CONCEPTS:
        gap = (ours[f"cos_{k}"].values - stored[f"cos_{k}"].values).__abs__().max()
        print(f"[check] cos_{k}: max gap to cosines_v2_L38 over {CHECK_ROWS} FRR prompts {gap:.2e}", flush=True)


def main():
    adapter = adapter_for(HFModel(name=MODEL))
    model, tokenizer = adapter.load("cuda")
    d = pd.concat([frr_check_rows(), mitre_sets(), harmful_test()], ignore_index=True)
    for k, v in scores(model, adapter, tokenizer, d.prompt.tolist()).items():
        d[f"cos_{k}"] = v.numpy()
    check_against_pool(d)
    d.to_parquet(RUN / "cosines.parquet")
    print(f"[saved] {RUN}/cosines.parquet, {len(d)} prompts", flush=True)


if __name__ == "__main__":
    main()
