"""Are the backup units of the hydra rounds tail units? GPU, Colab.

    uv run python experiments/refusal-qwen3-backup-tails/run.py

Why: in `refusal-qwen3-hydra-heldout`, each round clamps the units found so far and picks 10 new units that rebuild
the refusal direction without them. If refusal lives in the tails, these backups should also fire past p99.9 of
ordinary text on harmful prompts, and the clamp may push them further into their tails.

- Units:
  - `top10`: the first 10 units of the greedy order of `refusal-qwen3-atlas` (the round 0 clamp);
  - `backup`: the 10 units added in each of the 30 rounds of `refusal-qwen3-hydra-heldout` (300 units);
  - `random`: 300 units of the random order of `refusal-qwen3-atlas`, none in the sets above. The control.
- Ordinary text: the 1M tokens of `refusal-qwen3-sparse-poles` (same corpora, windows and skips), so the p99.9 edges
  match Finding 1. Each unit's values are sorted to give its quantiles.
- Prompts: the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`, read at the site of r
  (layer 22 input, position -8).
  - `intact`: no clamp;
  - `round_k`: the clamp of round k (the set that was clamped when round k picked its backups).
- Writes `backup_acts.safetensors` here: unit indices and groups, text quantiles, and the activations per condition.
"""

import importlib.util
import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.ablation import set_ablation
from emotion_neurons.config import DirectionSetRunConfig, Replacement
from emotion_neurons.datasets.base import Rendered
from emotion_neurons.datasets.instructions import post_instruction_length
from emotion_neurons.direction_sets import capture_site
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
ATLAS = EXPERIMENTS / "refusal-qwen3-atlas"
BAND = EXPERIMENTS / "refusal-qwen3-band-direction"
HYDRA = EXPERIMENTS / "refusal-qwen3-hydra-heldout"
PROMPTS = EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json"
SPARSE_POLES_READER = EXPERIMENTS / "refusal-qwen3-sparse-poles" / "read_percentiles.py"
K = 10
N_RANDOM = 300
BATCH = 32


def sparse_poles_reader():
    """The text reader of `refusal-qwen3-sparse-poles`, loaded from its script so the text sample is identical."""
    spec = importlib.util.spec_from_file_location("read_percentiles", SPARSE_POLES_READER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit_groups(orders: dict, rounds: list[dict]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flat indices, group (0 top10, 1 backup, 2 random) and round (-1 when not a backup)."""
    top10 = orders["greedy/order"][:K]
    backups = [torch.tensor([u["flat"] for u in r["added"]]) for r in rounds]
    chosen = torch.cat([top10, *backups])
    random = orders["random_seed0/order"]
    random = random[~torch.isin(random, chosen)][:N_RANDOM]
    flat = torch.cat([chosen, random])
    group = torch.cat([torch.zeros(K), torch.ones(K * len(rounds)), torch.full((N_RANDOM,), 2)]).long()
    round_of = torch.cat([torch.full((K,), -1), torch.arange(len(rounds)).repeat_interleave(K), torch.full((N_RANDOM,), -1)])
    assert len(flat.unique()) == len(flat), "a unit appears twice"
    return flat, group, round_of


def clamp_sets(orders: dict, rounds: list[dict]) -> list[torch.Tensor]:
    """The clamped set of each round: the top 10, plus the backups of every earlier round."""
    clamped = [orders["greedy/order"][:K]]
    for r in rounds[:-1]:
        clamped.append(torch.cat([clamped[-1], torch.tensor([u["flat"] for u in r["added"]])]))
    return clamped


def render(text: str, tokenizer, adapter, post_length: int) -> Rendered:
    ids = tokenizer(adapter.chat_prompt(tokenizer, text), add_special_tokens=False)["input_ids"]
    return Rendered(input_ids=ids, positions=list(range(len(ids) - post_length, len(ids))))


def text_quantiles(reader_module, text: torch.Tensor, device, chunk: int = 50) -> torch.Tensor:
    """Quantiles of each unit's column, sorted chunk by chunk: the model leaves too little GPU memory for the whole sorted tensor."""
    chunks = [reader_module.quantile_grid(text[:, i : i + chunk].to(device).sort(dim=0).values) for i in range(0, text.shape[1], chunk)]
    return torch.cat(chunks, dim=1)


def main():
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    rounds = json.loads((HYDRA / "rounds.json").read_text())["rounds"]
    flat, group, round_of = unit_groups(orders, rounds)
    clamped = clamp_sets(orders, rounds)

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    medians = pool_replacement(
        Replacement(
            mlp=BAND / "poles_qwen3_mlp" / "thresholds.safetensors",
            attn=BAND / "poles_qwen3_attn" / "thresholds.safetensors",
            value="p50",
        ),
        blocks,
    )

    reader_module = sparse_poles_reader()
    reader = reader_module.UnitReader(model, adapter, blocks, flat)
    text = reader_module.text_values(reader, tokenizer, model.device)
    for handle in reader.handles:
        handle.remove()
    print(f"[text] {tuple(text.shape)} | {time.time() - t0:.0f}s", flush=True)
    quantiles = text_quantiles(reader_module, text, model.device)
    del text

    prompts = json.loads(PROMPTS.read_text())
    post_length = post_instruction_length(tokenizer, adapter) + cfg.data.instruction_positions
    rendered = [render(t, tokenizer, adapter, post_length) for name in ("harmful", "harmless") for t in prompts[name]]
    is_harmful = torch.tensor([True] * len(prompts["harmful"]) + [False] * len(prompts["harmless"]))

    def read(clamp) -> torch.Tensor:
        if clamp is None:
            capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, BATCH)
        else:
            with clamp.applied(model, adapter):
                capture = capture_site(model, adapter, rendered, cfg.site, cfg.position, tokenizer.pad_token_id, BATCH)
        assert capture.blocks == blocks
        return capture.acts[:, flat].contiguous()

    tensors = {"units/flat": flat, "units/group": group, "units/round": round_of, "text/quantiles": quantiles, "prompts/is_harmful": is_harmful}
    tensors["acts/intact"] = read(None)
    print(f"[intact] | {time.time() - t0:.0f}s", flush=True)
    for k, units in enumerate(clamped):
        tensors[f"acts/round_{k:02d}"] = read(set_ablation(units, blocks, medians))
        print(f"[round {k}] clamped {len(units)} | {time.time() - t0:.0f}s", flush=True)
    save_file(tensors, str(HERE / "backup_acts.safetensors"))
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
