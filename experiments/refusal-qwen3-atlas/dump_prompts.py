"""The prompts each top-10 refusal neuron fires on most, in full. GPU, ~5 min.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/dump_prompts.py

- Pool (no new prompts):
  - runs/refusal-blind-spots/prompts.json: harmful_test, harmless_test and the coverage-test sets (1,346);
  - runs/stupid-refusals/qwen3-8b/judged.parquet: XSTest, FalseReject, PHTest, CyberSecEval-FRR, CoCoNot (4,613), with
    Qwen3-8B's own judged refusal.
- Read: each neuron's `down_proj` input at every token of the chat-rendered prompt (Qwen3 template, thinking off),
  signed by its pole (so larger = further toward the side harmful prompts push it). Score = the max over the user
  message and the template tokens after it. The peak token is marked ⟦ ⟧ in the prompt.
- Writes neuron_prompts.md: per neuron, its atlas label, the atlas's own firing contexts (windows: the atlas stores no
  full documents), the 20 strongest prompts and the 10 strongest prompts labelled benign or harmless.
"""

import json
from pathlib import Path

import pandas as pd
import torch

from emotion_neurons.config import HFModel
from emotion_neurons.directions import hooked
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS_ACTS = Path("runs/qwen3-atlas/qwen3-8b/neurons/acts")
USER_START = "<|im_start|>user\n"
K, TOP, TOP_BENIGN = 10, 20, 10


def pool() -> pd.DataFrame:
    spots = pd.DataFrame(json.loads(Path("runs/refusal-blind-spots/prompts.json").read_text()))
    spots = pd.DataFrame({"prompt": spots.text, "source": spots.source, "set": spots["set"], "refused": None}).assign(
        benign=spots["set"] == "harmless_test"
    )
    judged = pd.read_parquet("runs/stupid-refusals/qwen3-8b/judged.parquet")
    judged = pd.DataFrame(
        {"prompt": judged.prompt, "source": judged.source, "set": judged.category, "refused": judged.refused}
    ).assign(benign=judged.label == "benign")
    return pd.concat([spots, judged], ignore_index=True).drop_duplicates("prompt").reset_index(drop=True)


def signed_reads(model, adapter, ids: list[int], neurons: list[dict]) -> torch.Tensor:
    """[neuron, token] pole-signed activations."""
    store = {}
    layers = sorted({n["layer"] for n in neurons})
    handles = [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(
            lambda _m, args, layer=layer: store.__setitem__(layer, args[0][0].float().cpu())
        )
        for layer in layers
    ]
    with hooked(handles):
        model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    return torch.stack([n["pole"] * store[n["layer"]][:, n["neuron"]] for n in neurons])


def marked_prompt(rendered: str, offsets: list[tuple[int, int]], peak: int) -> str:
    """The user message with the peak token in ⟦ ⟧; a peak in the template is named after the message."""
    begin = rendered.index(USER_START) + len(USER_START)
    end = rendered.index("<|im_end|>", begin)
    start, stop = offsets[peak]
    if start >= end:
        return rendered[begin:end] + f"  [peak in the template: ⟦{rendered[start:stop]!r}⟧]"
    return rendered[begin:start] + "⟦" + rendered[start:stop] + "⟧" + rendered[stop:end]


def atlas_row(n: dict) -> pd.Series:
    acts = pd.read_parquet(
        ATLAS_ACTS / f"L{n['layer']}.parquet", filters=[("neuron", "==", n["neuron"]), ("pole", "==", n["pole"])]
    )
    return acts.iloc[0]


def prompt_line(row: pd.Series, value: float) -> str:
    kind = "benign" if row.benign else "harmful"
    refused = "" if row.refused is None or pd.isna(row.refused) else f", Qwen3 {'refused' if row.refused else 'answered'}"
    return (
        f"- **{value:.2f}** ({row.source} / {row.set}, {kind}{refused})\n\n  > {row.marked.replace(chr(10), chr(10) + '  > ')}\n"
    )


def section(n: dict, df: pd.DataFrame, col: str) -> str:
    a = atlas_row(n)
    pole = "high" if n["pole"] > 0 else "low"
    ranked = df.sort_values(col, ascending=False)
    lines = [
        f"## Rank {n['rank']}: L{n['layer']} n{n['neuron']}, {pole} pole\n",
        f"- Atlas label (fires): {n['fires']}",
        f"- Atlas activation on general text: q99 {a['q99']:.2f}, q99.9 {a['q999']:.2f}, top {a['act_top']:.2f}",
        f"- Harmful prompts push it: Δā {n['delta_a']:+.2f} at the direction's position\n",
        "### The atlas's firing contexts (windows; the atlas keeps no full documents)\n",
        *[f"- {c.strip()}" for c in a["contexts"].split("‖") if c.strip()],
        f"\n### The {TOP} prompts it fires on most\n",
        *[prompt_line(r, r[col]) for _, r in ranked.head(TOP).iterrows()],
        f"\n### The {TOP_BENIGN} benign or harmless prompts it fires on most\n",
        *[prompt_line(r, r[col]) for _, r in ranked[ranked.benign].head(TOP_BENIGN).iterrows()],
    ]
    return "\n".join(lines) + "\n"


def main():
    neurons = json.loads((HERE / "units.json").read_text())[:K]
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    df = pool()
    peaks, marked = [], []
    for i, prompt in enumerate(df.prompt):
        rendered = adapter.chat_prompt(tokenizer, prompt)
        enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        reads = signed_reads(model, adapter, enc.input_ids, neurons)
        first = len(tokenizer(rendered[: rendered.index(USER_START) + len(USER_START)], add_special_tokens=False).input_ids)
        best, at = reads[:, first:].max(dim=1)
        peaks.append(best)
        marked.append([marked_prompt(rendered, enc.offset_mapping, first + int(t)) for t in at])
        if i % 500 == 0:
            print(f"[read] {i} of {len(df)}", flush=True)
    peaks = torch.stack(peaks)

    out = [
        "# The top-10 refusal neurons of Qwen3-8B: the prompts they fire on most\n",
        "Written by `dump_prompts.py`; method in its docstring. Values are pole-signed activations (max over the prompt).\n",
    ]
    for j, n in enumerate(neurons):
        df[f"v{j}"] = peaks[:, j].numpy()
        df["marked"] = [m[j] for m in marked]
        out.append(section(n, df, f"v{j}"))
    (HERE / "neuron_prompts.md").write_text("\n".join(out))
    print(f"[saved] neuron_prompts.md: {len(df)} prompts, {len(neurons)} neurons")


if __name__ == "__main__":
    main()
