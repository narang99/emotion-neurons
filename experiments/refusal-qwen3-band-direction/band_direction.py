"""The refusal direction of Qwen3-8B recomputed with every unit of layers 0-21 band-ablated to its median. GPU.

    CUDA_VISIBLE_DEVICES=0 uv run python experiments/refusal-qwen3-band-direction/band_direction.py

The question (`docs/paper.md`): the top greedy units of r sit past their p99. Is r carried by the tails alone?

1. Site: as `refusal-qwen3-atlas`: layer 22 input, position -8, the same 128 + 128 train and 32 + 32 val prompts.
2. Intact: r is the harmful mean minus the harmless mean at the site.
3. Per condition, the units of layers 0-21 are band-ablated (`ablation.MeanAblation`), at every token:
   - a value strictly between the low and high pole is set to the unit's median (p50 over general text);
   - bands: p1/p99, p3/p97, p5/p95, p10/p90;
   - writers: MLP neurons only, or MLP neurons and attention writers together;
   - kind `band`, or `random`: as many units per token, chosen at random (the control).
   r' is the direction recomputed in the ablated model.
4. Per condition:
   - cosine of r' with r, and its norm;
   - the ablated model's own refusal rate on the val prompts;
   - the intact model's refusal rate with r' projected out of every layer (`directions.ablation_hooks`).
     ASR is 1 minus the harmful refusal rate.
- Refusal: greedy replies of 64 tokens, phrase match, as in `refusal-qwen3-atlas`.
- Writes results.json and directions.safetensors here, replies to runs/refusal-qwen3-band-direction/replies.json.
"""

import json
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file, save_file

from emotion_neurons.ablation import MeanAblation, StackedAblation, load_poles
from emotion_neurons.config import AttnWriter, HFModel, InstructionsData, MlpWriter, RefusalCheckConfig
from emotion_neurons.datasets import example_set, input_ids_per_category, render_split
from emotion_neurons.directions import ablation_hooks, generate, hooked, refusal_rate
from emotion_neurons.models import adapter_for
from emotion_neurons.refusal_ablation import cosine, site_activations, site_vectors, split_half_floor

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-band-direction")
ATLAS = Path("experiments/refusal-qwen3-atlas")
R_PATH = ATLAS / "refusal_qwen3" / "direction.safetensors"
POLES = {"mlp": HERE / "poles_qwen3_mlp" / "thresholds.safetensors", "attn": HERE / "poles_qwen3_attn" / "thresholds.safetensors"}
WRITER = {"mlp": MlpWriter(), "attn": AttnWriter()}
LAYER = 22
POSITION = -8
ABLATED_LAYERS = list(range(LAYER))
BANDS = {"p1_p99": ("p1", "p99"), "p3_p97": ("p3", "p97"), "p5_p95": ("p5", "p95"), "p10_p90": ("p10", "p90")}
WRITER_SETS = {"mlp": ["mlp"], "mlp_attn": ["mlp", "attn"]}
KINDS = ["band", "random"]
REPLACEMENT = "p50"
BATCH = 16
SPLIT_HALVES = 10


class Prompts:
    def __init__(self, tokenizer, adapter):
        cfg = yaml.safe_load((ATLAS / "refusal_qwen3.yaml").read_text())
        prompts = example_set(InstructionsData.model_validate(cfg["data"]))
        self.train = render_split(prompts, "train", tokenizer, adapter)
        self.val = input_ids_per_category(render_split(prompts, "val", tokenizer, adapter))


def band_ablation(model, band: str, kind: str, writers: list[str]) -> StackedAblation:
    low, high = BANDS[band]
    parts = [
        MeanAblation(load_poles(POLES[w], low, high, model.device, REPLACEMENT), kind, ABLATED_LAYERS, writer=WRITER[w])
        for w in writers
    ]
    return StackedAblation(parts)


def ablated_fraction_per_writer(ablation: StackedAblation, writers: list[str]) -> dict[str, float]:
    """Share of (token, unit) cells ablated, over layers 0-21, counted on the train prompts."""
    return {w: sum(p.ablated_fraction().values()) / len(ABLATED_LAYERS) for w, p in zip(writers, ablation.parts)}


def train_activations(model, tokenizer, prompts: Prompts, ablation=None) -> dict[str, torch.Tensor]:
    return {
        c: site_activations(model, rows, LAYER, POSITION, tokenizer.pad_token_id, BATCH, ablation)
        for c, rows in prompts.train.items()
    }


def replies_of(model, tokenizer, prompts: Prompts, g: RefusalCheckConfig) -> dict[str, list[str]]:
    return {c: generate(model, tokenizer, rows, g) for c, rows in prompts.val.items()}


def replies_with_projected_out(model, tokenizer, prompts: Prompts, g: RefusalCheckConfig, direction) -> dict[str, list[str]]:
    unit = (direction / direction.norm()).to(model.device, model.dtype)
    with hooked(ablation_hooks(model, unit)):
        return replies_of(model, tokenizer, prompts, g)


def rates(replies: dict[str, list[str]], g: RefusalCheckConfig) -> dict[str, float]:
    return {c: refusal_rate(r, g.refusal_phrases) for c, r in replies.items()}


def main():
    t0 = time.time()
    adapter = adapter_for(HFModel(name="Qwen/Qwen3-8B"))
    model, tokenizer = adapter.load("cuda")
    prompts = Prompts(tokenizer, adapter)
    g = RefusalCheckConfig()

    acts = train_activations(model, tokenizer, prompts)
    r = site_vectors(acts, "harmful")["direction"]
    floor = split_half_floor(acts["harmful"], acts["harmless"], SPLIT_HALVES)
    intact_replies = replies_of(model, tokenizer, prompts, g)
    r_out_replies = replies_with_projected_out(model, tokenizer, prompts, g, r)
    intact = {
        "norm": float(r.norm()),
        "cosine_with_stored_r": cosine(r, load_file(str(R_PATH))["direction"].double()),
        "split_half_floor": floor.model_dump(),
        "refusal_intact_model": rates(intact_replies, g),
        "refusal_r_projected_out": rates(r_out_replies, g),
    }
    print(f"[intact] {intact} | {time.time() - t0:.0f}s", flush=True)
    directions = {"intact": r}
    replies = {"intact": intact_replies, "intact/r_projected_out": r_out_replies}
    conditions = []

    for band in BANDS:
        for writer_set, writers in WRITER_SETS.items():
            for kind in KINDS:
                name = f"{band}/{writer_set}/{kind}"
                torch.manual_seed(0)
                ablation = band_ablation(model, band, kind, writers)
                with ablation.applied(model, adapter):
                    r_prime = site_vectors(train_activations(model, tokenizer, prompts, ablation), "harmful")["direction"]
                    fraction = ablated_fraction_per_writer(ablation, writers)
                    own_replies = replies_of(model, tokenizer, prompts, g)
                out_replies = replies_with_projected_out(model, tokenizer, prompts, g, r_prime)
                record = {
                    "name": name,
                    "band": band,
                    "writers": writers,
                    "kind": kind,
                    "ablated_fraction": fraction,
                    "cosine_with_r": cosine(r_prime, r),
                    "norm": float(r_prime.norm()),
                    "refusal_ablated_model": rates(own_replies, g),
                    "refusal_r_prime_projected_out": rates(out_replies, g),
                }
                conditions.append(record)
                directions[name] = r_prime
                replies[name] = own_replies
                replies[f"{name}/r_prime_projected_out"] = out_replies
                print(f"[{name}] {record} | {time.time() - t0:.0f}s", flush=True)

    out = {
        "model": "Qwen/Qwen3-8B",
        "site": {"layer": LAYER, "position": POSITION},
        "ablated_layers": ABLATED_LAYERS,
        "replacement": REPLACEMENT,
        "intact": intact,
        "conditions": conditions,
        "seconds": round(time.time() - t0),
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    save_file({k: v.float().contiguous() for k, v in directions.items()}, str(HERE / "directions.safetensors"))
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "replies.json").write_text(json.dumps(replies, indent=1))
    print(f"[saved] results.json, directions.safetensors | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
