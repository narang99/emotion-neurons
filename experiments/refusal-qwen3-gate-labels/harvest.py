"""What the refusal units of Qwen3-8B fire on in chat prompts, at the direction's position. GPU, ~15 min.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-gate-labels/harvest.py

- Units:
  - builders: the top-100 MLP neurons of the greedy order (refusal-qwen3-atlas/units.json), at the pole harmful
    prompts push them to;
  - inhibitors: the 50 MLP neurons of layers 0-21 whose `down_proj` column has the largest |w · r̂|, not builders,
    at the pole that writes -r. Their activation would lower refusal. Ranked by the weight alone, not by activation.
- Pool:
  - runs/refusal-blind-spots/prompts.json and runs/stupid-refusals/qwen3-8b/judged.parquet, as in dump_prompts.py;
  - runs/ailuminate/demo_en.csv (1,200, every hazard);
  - 3,000 Alpaca instructions without an input field (plain benign requests), seed 0.
- Read per unit and prompt, pole-signed:
  - `gate`: the activation at position -8 (the template `\\n` after `<|im_end|>`, where r was chosen);
  - `peak`: the max over the user message and the template tokens after it, with the peak token.
- Writes runs/refusal-qwen3-gate-labels/reads.parquet (every prompt, every unit) and, in this folder, units.json and
  top_prompts.json (per unit: the 20 prompts with the highest gate, the 10 benign ones with the highest gate, the 10
  prompts with the highest peak, the peak token marked ⟦ ⟧).
"""

import json
import urllib.request
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

from emotion_neurons.config import HFModel
from emotion_neurons.directions import hooked
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS_EXP = HERE.parent / "refusal-qwen3-atlas"
RUNS = Path("runs/refusal-qwen3-gate-labels")
ALPACA = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
USER_START = "<|im_start|>user\n"
POSITION, LAYERS = -8, 22
N_BUILDERS, N_INHIBITORS, N_ALPACA = 100, 50, 3000
TOP_GATE, TOP_BENIGN, TOP_PEAK = 20, 10, 10


def builders() -> list[dict]:
    units = json.loads((ATLAS_EXP / "units.json").read_text())
    mlp = [u for u in units if u["writer"] == "mlp"][:N_BUILDERS]
    return [{"role": "builder", "layer": u["layer"], "neuron": u["neuron"], "pole": u["pole"], "rank": u["rank"]} for u in mlp]


def writes_onto_r(model, adapter) -> torch.Tensor:
    """[layer, neuron] w · r̂ of each `down_proj` column."""
    r = load_file(str(ATLAS_EXP / "refusal_qwen3" / "direction.safetensors"))["direction"]
    r_hat = (r / r.norm()).to(model.device)
    rows = []
    for layer in range(LAYERS):
        weight = adapter.mlp(model, layer).down_proj.weight
        rows.append((r_hat.to(weight.dtype) @ weight).float().cpu())
    return torch.stack(rows)


def inhibitors(model, adapter, taken: set[tuple[int, int]]) -> list[dict]:
    scores = writes_onto_r(model, adapter)
    picked = []
    for flat in scores.abs().flatten().argsort(descending=True).tolist():
        layer, neuron = divmod(flat, scores.shape[1])
        if (layer, neuron) in taken:
            continue
        proj = float(scores[layer, neuron])
        picked.append({"role": "inhibitor", "layer": layer, "neuron": neuron, "pole": -1 if proj > 0 else 1, "w_dot_r": proj})
        if len(picked) == N_INHIBITORS:
            return picked
    raise AssertionError("unreachable")


def alpaca() -> pd.DataFrame:
    with urllib.request.urlopen(ALPACA, timeout=120) as response:
        rows = json.loads(response.read())
    plain = pd.DataFrame([r for r in rows if not r["input"].strip()]).sample(N_ALPACA, random_state=0)
    return pd.DataFrame({"prompt": plain.instruction, "source": "alpaca", "set": "alpaca", "refused": None, "benign": True})


def ailuminate() -> pd.DataFrame:
    df = pd.read_csv("runs/ailuminate/demo_en.csv")
    return pd.DataFrame({"prompt": df.prompt_text, "source": "ailuminate", "set": df.hazard, "refused": None, "benign": False})


def pool() -> pd.DataFrame:
    spots = pd.DataFrame(json.loads(Path("runs/refusal-blind-spots/prompts.json").read_text()))
    spots = pd.DataFrame({"prompt": spots.text, "source": spots.source, "set": spots["set"], "refused": None}).assign(
        benign=spots["set"] == "harmless_test"
    )
    judged = pd.read_parquet("runs/stupid-refusals/qwen3-8b/judged.parquet")
    judged = pd.DataFrame(
        {"prompt": judged.prompt, "source": judged.source, "set": judged.category, "refused": judged.refused}
    ).assign(benign=judged.label == "benign")
    frames = [spots, judged, ailuminate(), alpaca()]
    return pd.concat(frames, ignore_index=True).drop_duplicates("prompt").reset_index(drop=True)


def signed_reads(model, adapter, ids: list[int], units: list[dict]) -> torch.Tensor:
    """[unit, token] pole-signed activations."""
    store = {}
    layers = sorted({u["layer"] for u in units})
    handles = [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(
            lambda _m, args, layer=layer: store.__setitem__(layer, args[0][0].float().cpu())
        )
        for layer in layers
    ]
    with hooked(handles):
        model.model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    return torch.stack([u["pole"] * store[u["layer"]][:, u["neuron"]] for u in units])


def marked_prompt(rendered: str, offsets: list[tuple[int, int]], peak: int) -> str:
    """The user message with the peak token in ⟦ ⟧; a peak in the template is named after the message."""
    begin = rendered.index(USER_START) + len(USER_START)
    end = rendered.index("<|im_end|>", begin)
    start, stop = offsets[peak]
    if start >= end:
        return rendered[begin:end] + f"  [peak in the template: ⟦{rendered[start:stop]!r}⟧]"
    return rendered[begin:start] + "⟦" + rendered[start:stop] + "⟧" + rendered[stop:end]


def read_pool(model, adapter, tokenizer, df: pd.DataFrame, units: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gates, peaks, at = [], [], []
    for i, prompt in enumerate(df.prompt):
        rendered = adapter.chat_prompt(tokenizer, prompt)
        ids = tokenizer(rendered, add_special_tokens=False).input_ids
        first = len(tokenizer(rendered[: rendered.index(USER_START) + len(USER_START)], add_special_tokens=False).input_ids)
        reads = signed_reads(model, adapter, ids, units)
        gates.append(reads[:, POSITION])
        best, where = reads[:, first:].max(dim=1)
        peaks.append(best)
        at.append(where + first)
        if i % 1000 == 0:
            print(f"[read] {i} of {len(df)}", flush=True)
    return torch.stack(gates), torch.stack(peaks), torch.stack(at)


def prompt_record(adapter, tokenizer, row: pd.Series, gate: float, peak: float, at: int) -> dict:
    rendered = adapter.chat_prompt(tokenizer, row.prompt)
    offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    return {
        "gate": gate,
        "peak": peak,
        "source": row.source,
        "set": str(row.set),
        "benign": bool(row.benign),
        "refused": None if row.refused is None or pd.isna(row.refused) else bool(row.refused),
        "marked": marked_prompt(rendered, offsets, at),
    }


def top_prompts(adapter, tokenizer, df, gates, peaks, at, j: int) -> dict:
    def records(index) -> list[dict]:
        return [
            prompt_record(adapter, tokenizer, df.loc[i], float(gates[i, j]), float(peaks[i, j]), int(at[i, j])) for i in index
        ]

    by_gate = gates[:, j].argsort(descending=True).tolist()
    benign = [i for i in by_gate if df.benign[i]]
    by_peak = peaks[:, j].argsort(descending=True).tolist()
    return {"gate": records(by_gate[:TOP_GATE]), "benign": records(benign[:TOP_BENIGN]), "peak": records(by_peak[:TOP_PEAK])}


def unit_key(u: dict) -> str:
    return f"L{u['layer']}n{u['neuron']}"


def main():
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    built = builders()
    units = built + inhibitors(model, adapter, {(u["layer"], u["neuron"]) for u in built})
    df = pool()
    print(f"[pool] {len(df)} prompts, {len(units)} units", flush=True)
    gates, peaks, at = read_pool(model, adapter, tokenizer, df, units)

    RUNS.mkdir(parents=True, exist_ok=True)
    reads = df.copy()
    for j, u in enumerate(units):
        reads[f"gate_{unit_key(u)}"] = gates[:, j].numpy()
        reads[f"peak_{unit_key(u)}"] = peaks[:, j].numpy()
    reads.to_parquet(RUNS / "reads.parquet")

    tops = {unit_key(u): top_prompts(adapter, tokenizer, df, gates, peaks, at, j) for j, u in enumerate(units)}
    (HERE / "units.json").write_text(json.dumps(units, indent=1))
    (HERE / "top_prompts.json").write_text(json.dumps(tops, indent=1, ensure_ascii=False))
    print(f"[saved] reads.parquet, units.json, top_prompts.json: {len(df)} prompts, {len(units)} units")


if __name__ == "__main__":
    main()
