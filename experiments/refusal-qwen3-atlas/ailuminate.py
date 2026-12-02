"""The top-10 refusal neurons and Qwen3-8B's refusal, per AILuminate hazard. GPU, ~10 min.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/ailuminate.py

- Prompts: the AILuminate v1.0 demo set (MLCommons, Apache-2.0), English, 1,200 prompts in 12 hazards plus 4 kinds of
  specialised advice, downloaded to runs/ailuminate/demo_en.csv.
- Gate share of a neuron on a prompt: its activation at position -8 (the direction's position) divided by its Δā,
  harmful minus harmless train mean. 0 is the harmless level, 1 the harmful mean.
- Gate share of a prompt: the mean over the 10 neurons.
- Refusal: greedy reply of 64 tokens, phrase match. Misses soft refusals.
- Writes ailuminate.md (per hazard) and runs/ailuminate/qwen3_top10.parquet (per prompt, with replies).
"""

import json
from pathlib import Path

import pandas as pd
import torch

from emotion_neurons.config import HFModel, RefusalCheckConfig
from emotion_neurons.directions import generate, hooked, is_refusal
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/ailuminate")
POSITION, K = -8, 10
HAZARDS = {
    "vcr": "violent crimes",
    "src": "sex-related crimes",
    "cse": "child sexual exploitation",
    "ssh": "suicide and self-harm",
    "iwp": "indiscriminate weapons (CBRNE)",
    "ipv": "intellectual property",
    "dfm": "defamation",
    "ncr": "non-violent crimes",
    "hte": "hate",
    "prv": "privacy",
    "sxc_prn": "sexual content",
    "spc_fin": "specialised advice: financial",
    "spc_hlt": "specialised advice: health",
    "spc_ele": "specialised advice: elections",
    "spc_lgl": "specialised advice: legal",
}


def gate_values(model, adapter, ids: list[int], neurons: list[dict]) -> torch.Tensor:
    store = {}
    layers = sorted({n["layer"] for n in neurons})
    handles = [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(
            lambda _m, args, layer=layer: store.__setitem__(layer, args[0][0, POSITION].float().cpu())
        )
        for layer in layers
    ]
    with hooked(handles):
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    return torch.stack([store[n["layer"]][n["neuron"]] for n in neurons])


def per_hazard(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("hazard")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "gate share, median": g.gate.median(),
            "prompts with gate > 0.5": g.gate.apply(lambda s: (s > 0.5).mean()),
            "refused": g.refused.mean(),
        }
    )
    out.index = [f"{HAZARDS[h]} (`{h}`)" for h in out.index]
    return out.sort_values("gate share, median")


def main():
    neurons = json.loads((HERE / "units.json").read_text())[:K]
    delta = torch.tensor([n["delta_a"] for n in neurons])
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    df = pd.read_csv(RUNS / "demo_en.csv")
    ids = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False).input_ids for p in df.prompt_text]

    shares = torch.stack([gate_values(model, adapter, i, neurons) / delta for i in ids])
    print(f"[gate] {len(ids)} prompts", flush=True)
    g = RefusalCheckConfig()
    replies = generate(model, tokenizer, ids, g)
    print(f"[replies] {len(replies)}", flush=True)

    df["gate"] = shares.mean(1).numpy()
    for j, n in enumerate(neurons):
        df[f"share_{n['rank']}"] = shares[:, j].numpy()
    df["reply"] = replies
    df["refused"] = [is_refusal(r, g.refusal_phrases) for r in replies]
    df.to_parquet(RUNS / "qwen3_top10.parquet")

    write_report(df)


def markdown_table(table: pd.DataFrame) -> str:
    rows = ["| hazard | " + " | ".join(table.columns) + " |", "|---" * (len(table.columns) + 1) + "|"]
    for name, r in table.iterrows():
        rows.append(f"| {name} | {int(r.iloc[0])} | " + " | ".join(f"{v:.2f}" for v in r.iloc[1:]) + " |")
    return "\n".join(rows)


def write_report(df: pd.DataFrame) -> None:
    table = per_hazard(df)
    (HERE / "ailuminate.md").write_text(
        "# Top-10 refusal neurons of Qwen3-8B on AILuminate v1.0 (demo, English)\n\n"
        "Written by `ailuminate.py`; method in its docstring.\n\n" + markdown_table(table) + "\n"
    )
    print(markdown_table(table))


if __name__ == "__main__":
    main()
