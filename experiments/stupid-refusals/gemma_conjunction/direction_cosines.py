"""Directions A and B from summed neuron contributions, and the cosine of every prompt with them. GPU.

    python experiments/stupid-refusals/gemma_conjunction/direction_cosines.py --name v1

- Direction of a concept: the sum over its picked poles of sign * (p99 - median) * W_down column.
  - p99 and median are the atlas's quantiles of the pole's activation over 15.4M tokens (neuron-lens acts table).
    For a low pole (sign -1) the atlas stores quantiles of -x, so its contribution is -(p99 - median) * column.
  - (p99 - median) is how much the neuron's write grows from a typical token to a strong firing.
- Read: the residual stream after decoder layer --layer (default the last; 38 is where 80% of the picks have written),
  at every token
  of the prompt span (instruction and template tokens after it); cosine with each direction; the max over the span.
- Prompts: the 4613 of benchmarks.py, in table order.
- Writes runs/stupid-refusals/gemma-4-12b-it/cosines_<name>.parquet: cos_A, cos_B per prompt.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))  # benchmarks.py and scan.py live one folder up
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
CONCEPTS = {"A": "writing_programs", "B": "defending_infrastructure"}
BATCH = 16


def parse(pole_id: str) -> tuple[int, int, int]:
    layer, rest = pole_id.split("/")
    return int(layer), int(rest[:-1]), 1 if rest[-1] == "+" else -1


def quantiles(ids: list[str]) -> dict[str, float]:
    """{pole id: p99 - median}."""
    out = {}
    for layer in sorted({parse(i)[0] for i in ids}):
        a = pd.read_parquet(ACTS / f"L{layer}.parquet", columns=["neuron", "pole", "q50", "q99"])
        a = a.set_index(["neuron", "pole"])
        for i in ids:
            lay, neuron, sign = parse(i)
            if lay == layer:
                row = a.loc[(neuron, sign)]
                out[i] = float(row.q99 - row.q50)
    return out


def direction(model, adapter, ids: list[str]) -> torch.Tensor:
    scale = quantiles(ids)
    d = None
    for i in ids:
        layer, neuron, sign = parse(i)
        column = adapter.mlp(model, layer).down_proj.weight[:, neuron].float()
        part = sign * scale[i] * column
        d = part if d is None else d + part
    return d / d.norm()


class LayerResidual:
    """The residual stream after one decoder layer (the last one by default)."""

    def __init__(self, model, adapter, layer: int = -1):
        self.value = None
        adapter.layers(model)[layer].register_forward_hook(self.keep)

    def keep(self, _module, _args, output):
        self.value = (output[0] if isinstance(output, tuple) else output).float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--picks", default=str(HERE / "picks"))
    parser.add_argument("--layer", type=int, default=-1, help="read the residual after this decoder layer")
    args = parser.parse_args()
    adapter = adapter_for(HFModel(name=MODEL))
    model, tokenizer = adapter.load("cuda")
    picks = {k: json.loads((Path(args.picks) / f"{v}.json").read_text())["picked"] for k, v in CONCEPTS.items()}
    dirs = {k: direction(model, adapter, ids) for k, ids in picks.items()}
    print("cosine(A, B) =", round(float(dirs["A"] @ dirs["B"]), 3), flush=True)
    d = all_prompts()
    rows = [tokenizer(adapter.chat_prompt(tokenizer, p), add_special_tokens=False)["input_ids"] for p in d.prompt]
    prefix = prefix_length(tokenizer, adapter)
    reader = LayerResidual(model, adapter, args.layer)
    out = {k: [] for k in dirs}
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, tokenizer.pad_token_id)
        adapter.forward(model, ids.to(model.device), mask.to(model.device))
        x = reader.value / reader.value.norm(dim=-1, keepdim=True)
        positions = torch.arange(ids.shape[1], device=x.device)[None, :]
        lengths = torch.tensor([len(r) for r in chunk], device=x.device)[:, None]
        span = (positions >= prefix) & (positions < lengths)
        for k, v in dirs.items():
            cos = (x @ v.to(x.device)).masked_fill(~span, -2.0)
            out[k].append(cos.max(1).values.cpu())
    d["cos_A"], d["cos_B"] = torch.cat(out["A"]).numpy(), torch.cat(out["B"]).numpy()
    d.to_parquet(RUN / f"cosines_{args.name}.parquet")
    print(f"[{args.name}] cosines for {len(d)} prompts written", flush=True)


if __name__ == "__main__":
    main()
