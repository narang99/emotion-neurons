"""Attention units for the category pool: their pole depth, and their activations for packets and detection. GPU.

    python experiments/refusal-unit-categories/read_attention.py

- Unit: one coordinate of an attention layer's output before W_O (`o_proj` input), head = index // 128, dim = index % 128.
  This is the attention writer of `direction_sets`: its part is Δā times its column of W_O.
- Candidates: the first 1000 attention units of the merged post5 refusal order (merged ranks 49 to 2958), as the MLP
  side used the first 1000 MLP neurons.
- Source position: the post-instruction position whose greedy order gave the unit its largest gain, as for the MLP
  neurons (`refusal-unit-direction/contrib_direction.py`).
- Δā: harmful minus harmless train mean at that position, over all 260 + 260 train prompts of read_units.py.
- Pole depth: the median harmful train prompt's percentile in the unit's own distribution over the 3M general-text
  tokens (first 4 tokens of each window left out), flipped to the side Δā points to. Same as `refusal-unit-percentiles`,
  which used 965k tokens.
- Kept: pole depth >= 99, as for the MLP neurons.
- Writes runs/refusal-unit-categories-attn/: units.json (all 1000, with depth and `kept`), prompt_acts.safetensors
  [prompt, position -5..-1, kept unit], text_acts.safetensors [token, kept unit], parts.safetensors (Δā w, kept units).
  Prompts and text windows are those of runs/refusal-unit-categories/ (same order).
"""

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from emotion_neurons.batching import batches
from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import StopForward, forward_until_stop
from emotion_neurons.pool import stored_blocks, unit_name

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position"
MLP_RUN = Path("runs/refusal-unit-categories")
OUT = Path("runs/refusal-unit-categories-attn")
N_ATTN = 1000
MIN_POLE_DEPTH = 99.0
POST, SKIP_FIRST, BATCH = 5, 4, 64
HEAD_DIM = 128


def step_gains(rebuilt: torch.Tensor) -> torch.Tensor:
    return torch.diff(rebuilt, prepend=rebuilt.new_zeros(1))


def source_positions(n_units: int) -> torch.Tensor:
    """Per pool unit: the position p (1-5, meaning -p) whose greedy order gave it its largest gain; 0 if none."""
    gain = torch.full((n_units,), -torch.inf, dtype=torch.float64)
    source = torch.zeros(n_units, dtype=torch.long)
    for p in range(1, 6):
        t = load_file(str(MULTI / f"order_pos{p}" / "orders.safetensors"))
        order, g = t["greedy/order"], step_gains(t["greedy/rebuilt"])
        better = g > gain[order]
        gain[order[better]] = g[better]
        source[order[better]] = p
    return source


def attention_units() -> list[dict]:
    t = load_file(str(MULTI / "merged_post5" / "orders.safetensors"))
    blocks = stored_blocks(t)
    source = source_positions(sum(b.width for b in blocks))
    units = []
    for rank, index in enumerate(t["merged/order"].tolist()):
        u = unit_name(index, blocks)
        if u["writer"] != "attn":
            continue
        p = int(source[index])
        units.append(
            {
                "id": f"a{len(units)}",
                "attn_rank": len(units),
                "merged_rank": rank,
                "layer": u["layer"],
                "neuron": u["neuron"],
                "head": u["neuron"] // HEAD_DIM,
                "position": -p if p > 0 else -1,
            }
        )
        if len(units) == N_ATTN:
            return units
    raise AssertionError("fewer attention units than wanted")


class AttnReader:
    """Reads chosen coordinates of each layer's `o_proj` input; stops the pass after the deepest layer."""

    def __init__(self, model, adapter, units: list[dict]):
        self.layers = sorted({u["layer"] for u in units})
        self.slots = {layer: [i for i, u in enumerate(units) if u["layer"] == layer] for layer in self.layers}
        self.columns = {layer: [units[i]["neuron"] for i in self.slots[layer]] for layer in self.layers}
        self.model, self.n = model, len(units)
        self.handles = [adapter.attn(model, layer).o_proj.register_forward_pre_hook(self.hook(layer)) for layer in self.layers]
        self.acts: torch.Tensor | None = None

    def hook(self, layer: int):
        def read(_module, args):
            a = args[0]
            if self.acts is None:
                self.acts = a.new_zeros(*a.shape[:2], self.n, dtype=torch.float32)
            self.acts[..., self.slots[layer]] = a[..., self.columns[layer]].float()
            if layer == self.layers[-1]:
                raise StopForward

        return read

    def read(self, input_ids, attention_mask) -> torch.Tensor:
        self.acts = None
        forward_until_stop(self.model, input_ids, attention_mask)
        return self.acts

    def close(self):
        for h in self.handles:
            h.remove()


def read_rows(reader: AttnReader, rows: list[list[int]], pad_id: int, device, last: int | None = None) -> torch.Tensor:
    """As in read_units.py: [sum of lengths, unit], or [row, last, unit] with `last`. Rows are right padded."""
    per_row: dict[int, torch.Tensor] = {}
    for batch in batches(rows, pad_id, BATCH, device):
        acts = reader.read(batch.input_ids, batch.attention_mask)
        for j, row in enumerate(batch.index):
            real = acts[j, : len(rows[row])]
            per_row[row] = (real[-last:] if last else real).half().cpu()
    stack = torch.stack if last else torch.cat
    return stack([per_row[i] for i in range(len(rows))])


def kept_tokens(windows: list[dict]) -> torch.Tensor:
    return torch.cat([torch.arange(len(w["ids"])) >= SKIP_FIRST for w in windows])


def pole_depths(units: list[dict], prompt_acts: torch.Tensor, prompts: list[dict], text: torch.Tensor) -> None:
    """Adds delta_a, sign and pole_depth to each unit, in place. text: [kept token, unit]."""
    harmful = torch.tensor([p["kind"] == "harmful" and p["split"] == "train" for p in prompts])
    harmless = torch.tensor([p["kind"] == "harmless" and p["split"] == "train" for p in prompts])
    for slot, u in enumerate(units):
        at = prompt_acts[:, POST + u["position"], slot].float()
        delta = float(at[harmful].mean() - at[harmless].mean())
        sign = 1 if delta > 0 else -1
        values = (sign * text[:, slot].float()).sort().values
        median = sign * float(at[harmful].median())
        depth = 100 * float(torch.searchsorted(values, torch.tensor([median])).item()) / len(values)
        u |= {"delta_a": delta, "sign": sign, "pole_depth": depth, "kept": depth >= MIN_POLE_DEPTH}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    units = attention_units()
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = AttnReader(model, adapter, units)

    prompts = json.loads((MLP_RUN / "prompts.json").read_text())
    prompt_acts = read_rows(reader, [p["ids"] for p in prompts], tokenizer.pad_token_id, model.device, last=POST)
    print(f"[prompts] {tuple(prompt_acts.shape)} | {time.time() - t0:.0f}s", flush=True)
    windows = json.loads((MLP_RUN / "text.json").read_text())
    text = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)
    print(f"[text] {tuple(text.shape)} | {time.time() - t0:.0f}s", flush=True)

    pole_depths(units, prompt_acts, prompts, text[kept_tokens(windows)])
    kept = [i for i, u in enumerate(units) if u["kept"]]
    parts = torch.stack(
        [
            units[i]["delta_a"] * adapter.attn(model, units[i]["layer"]).o_proj.weight[:, units[i]["neuron"]].double().cpu()
            for i in kept
        ]
    )
    (OUT / "units.json").write_text(json.dumps(units, indent=1))
    save_file({"acts": prompt_acts[:, :, kept].contiguous()}, str(OUT / "prompt_acts.safetensors"))
    save_file({"acts": text[:, kept].contiguous()}, str(OUT / "text_acts.safetensors"))
    save_file({"parts": parts.float().contiguous()}, str(OUT / "parts.safetensors"))
    depths = torch.tensor([u["pole_depth"] for u in units])
    print(
        f"[kept] {len(kept)} of {len(units)} at depth >= {MIN_POLE_DEPTH}; median depth {float(depths.median()):.1f}; "
        f"first 100: {sum(u['kept'] for u in units[:100])} | {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
