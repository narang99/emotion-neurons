"""Every token of every test prompt: the labelled units' activations and resid_pre of layer 18. GPU, a minute.

    python experiments/refusal-unit-categories/read_tokens.py

- Why: the detectors so far read only the 5 post-instruction template tokens. The kind of harm is in the
  instruction's own words, so a unit may carry it there and not after.
- Units: the MLP pole neurons (runs/refusal-unit-categories/units.json), the kept attention units
  (runs/refusal-unit-categories-attn/) and the kept wider-pool MLP neurons (runs/refusal-unit-categories-mlp2/),
  in the column order of their stored activations.
- Prompts: harmful_test and harmless_test (the "test" split of prompts.json), in order.
- Instruction tokens: the tokens between the chat template's prefix and its 5 post-instruction tokens. The prefix is
  the same for every prompt; its length comes from rendering an empty instruction.
- Writes runs/refusal-unit-categories/tokens.safetensors:
  - mlp [token, mlp unit], attn [token, attn unit], mlp2 [token, mlp2 unit], resid [token, d_model] (fp16);
  - start [prompt], length [prompt] into the token axis; instruction_start [prompt] relative to the prompt's start.
"""

import json
import time
from pathlib import Path

import torch
from read_attention import AttnReader
from read_units import UnitReader
from safetensors.torch import save_file

from emotion_neurons.batching import padded
from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import read_resid_pre

torch.set_grad_enabled(False)

MLP_RUN = Path("runs/refusal-unit-categories")
ATTN_RUN = Path("runs/refusal-unit-categories-attn")
MLP2_RUN = Path("runs/refusal-unit-categories-mlp2")
LAYER, POST, BATCH = 18, 5, 32


def chunks(rows: list[list[int]], pad_id: int, device):
    """(rows, input_ids, attention_mask) per batch, right padded."""
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, pad_id)
        yield chunk, ids.to(device), mask.to(device)


def per_token(reader, rows: list[list[int]], pad_id: int, device) -> list[torch.Tensor]:
    out = []
    for chunk, ids, mask in chunks(rows, pad_id, device):
        acts = reader.read(ids, mask)
        out += [acts[j, : len(r)].half().cpu() for j, r in enumerate(chunk)]
    reader.close()
    return out


def prefix_length(tokenizer, adapter) -> int:
    ids = tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]
    return len(ids) - POST


def main():
    t0 = time.time()
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    mlp_units = json.loads((MLP_RUN / "units.json").read_text())
    attn_units = [u for u in json.loads((ATTN_RUN / "units.json").read_text()) if u["kept"]]
    prompts = [p for p in json.loads((MLP_RUN / "prompts.json").read_text()) if p["split"] == "test"]
    rows = [p["ids"] for p in prompts]

    # Three passes, one reader at a time: each reader's hooks write its own buffer and stop the pass at its own
    # deepest layer, so two readers hooked at once would interfere.
    mlp = per_token(UnitReader(model, adapter, mlp_units), rows, tokenizer.pad_token_id, model.device)
    attn = per_token(AttnReader(model, adapter, attn_units), rows, tokenizer.pad_token_id, model.device)
    mlp2_units = [u for u in json.loads((MLP2_RUN / "units.json").read_text()) if u["kept"]]
    mlp2 = per_token(UnitReader(model, adapter, mlp2_units), rows, tokenizer.pad_token_id, model.device)
    resid = []
    for chunk, ids, mask in chunks(rows, tokenizer.pad_token_id, model.device):
        x = read_resid_pre(model, LAYER, ids, mask)
        for j, r in enumerate(chunk):
            resid.append(x[j, : len(r)].half().cpu())
    lengths = torch.tensor([len(r) for r in rows])
    start = torch.cumsum(lengths, 0) - lengths
    instruction_start = torch.full_like(lengths, prefix_length(tokenizer, adapter))
    save_file(
        {
            "mlp": torch.cat(mlp).contiguous(),
            "attn": torch.cat(attn).contiguous(),
            "mlp2": torch.cat(mlp2).contiguous(),
            "resid": torch.cat(resid).contiguous(),
            "start": start,
            "length": lengths,
            "instruction_start": instruction_start,
        },
        str(MLP_RUN / "tokens.safetensors"),
    )
    print(f"[tokens] {int(lengths.sum())} tokens, {len(rows)} prompts | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
