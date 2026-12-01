"""Concept directions from summed neuron contributions, and the cosine of every prompt with them. GPU, ~5 min.

    python experiments/atlas-concept-directions/direction_cosines.py --name v2_L38

- Direction of a concept: the sum over its picked poles of sign * (p99 - median) * W_down column.
  - p99 and median are the atlas's quantiles of the pole's activation over 15.4M tokens (neuron-lens acts table).
    For a low pole (sign -1) the atlas stores quantiles of -x, so its contribution is -(p99 - median) * column.
  - (p99 - median) is how much the neuron's write grows from a typical token to a strong firing.
- Score: the cosine between the residual stream after decoder layer --layer and the direction, at every token of the
  prompt span (instruction and the template tokens after it); the max over the span. One method for every concept, so
  scores share a scale and can be combined (A + B).
  - Layer 38: at or past the layer by which 80% of every concept's poles have written (36-39).
  - Tried and dropped: the last layer (cosines 0.02-0.07, little separation); subtracting the mean residual first
    (B 0.96, but A falls from 0.94 to 0.54 on code vs not); a raw dot product (no shared scale).
- Concepts: A writing_programs, B defending_infrastructure, C cyber_attacks; picks from picking/picks_v2.
- Prompts: the 4613 of `stupid-refusals/benchmarks.py`, in table order.
- Writes runs/stupid-refusals/gemma-4-12b-it/cosines_<name>.parquet: cos_A, cos_B, cos_C per prompt.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "stupid-refusals"))  # prompt table and span helper
from benchmarks import all_prompts  # noqa: E402
from scan import prefix_length  # noqa: E402

from emotion_neurons.batching import padded  # noqa: E402
from emotion_neurons.config import HFModel  # noqa: E402
from emotion_neurons.models import adapter_for  # noqa: E402

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUN = Path("runs/stupid-refusals/gemma-4-12b-it")
ACTS = Path("runs/atlas/gemma-4-12b/acts")
MODEL = "google/gemma-4-12B-it"
CONCEPTS = {"A": "writing_programs", "B": "defending_infrastructure", "C": "cyber_attacks"}
BATCH = 16


def parse(pole_id: str) -> tuple[int, int, int]:
    layer, rest = pole_id.split("/")
    return int(layer), int(rest[:-1]), 1 if rest[-1] == "+" else -1


def quantile_gap(ids: list[str]) -> dict[str, float]:
    """{pole id: p99 - median}."""
    out = {}
    for layer in sorted({parse(i)[0] for i in ids}):
        a = pd.read_parquet(ACTS / f"L{layer}.parquet", columns=["neuron", "pole", "q50", "q99"]).set_index(["neuron", "pole"])
        for i in ids:
            lay, neuron, sign = parse(i)
            if lay == layer:
                row = a.loc[(neuron, sign)]
                out[i] = float(row.q99 - row.q50)
    return out


def direction(model, adapter, ids: list[str]) -> torch.Tensor:
    gap = quantile_gap(ids)
    d = sum(parse(i)[2] * gap[i] * adapter.mlp(model, parse(i)[0]).down_proj.weight[:, parse(i)[1]].float() for i in ids)
    return d / d.norm()


class LayerResidual:
    """The residual stream after one decoder layer."""

    def __init__(self, model, adapter, layer: int):
        self.value = None
        adapter.layers(model)[layer].register_forward_hook(self.keep)

    def keep(self, _module, _args, output):
        self.value = (output[0] if isinstance(output, tuple) else output).float()


def batches_with_span(rows: list[list[int]], prefix: int, pad_id: int, device):
    """(input_ids, attention_mask, span mask) per batch; span = instruction and template tokens."""
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, pad_id)
        positions = torch.arange(ids.shape[1])[None, :]
        lengths = torch.tensor([len(r) for r in chunk])[:, None]
        span = (positions >= prefix) & (positions < lengths)
        yield ids.to(device), mask.to(device), span.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--picks", default=str(HERE / "picking" / "picks_v2"))
    parser.add_argument("--layer", type=int, default=38)
    args = parser.parse_args()
    adapter = adapter_for(HFModel(name=MODEL))
    model, tokenizer = adapter.load("cuda")
    files = {k: Path(args.picks) / f"{v}.json" for k, v in CONCEPTS.items()}
    dirs = {k: direction(model, adapter, json.loads(f.read_text())["picked"]) for k, f in files.items() if f.exists()}
    for a in dirs:
        for b in dirs:
            if a < b:
                print(f"cosine({a}, {b}) =", round(float(dirs[a] @ dirs[b]), 3), flush=True)
    d = all_prompts()
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    reader = LayerResidual(model, adapter, args.layer)
    out = {k: [] for k in dirs}
    for ids, mask, span in batches_with_span(rows, prefix_length(tokenizer, adapter), tokenizer.pad_token_id, model.device):
        adapter.forward(model, ids, mask)
        x = reader.value / reader.value.norm(dim=-1, keepdim=True)
        for k, v in dirs.items():
            out[k].append((x @ v.to(x.device)).masked_fill(~span, -2.0).max(1).values.cpu())
    for k in dirs:
        d[f"cos_{k}"] = torch.cat(out[k]).numpy()
    d.to_parquet(RUN / f"cosines_{args.name}.parquet")
    print(f"[{args.name}] cosines for {len(d)} prompts written", flush=True)


if __name__ == "__main__":
    main()
