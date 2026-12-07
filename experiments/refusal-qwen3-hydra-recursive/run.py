"""Recursive Hydra on Qwen3-8B: clamp the refusal writers, re-extract the direction, clamp its writers, repeat.

    CUDA_VISIBLE_DEVICES=1 uv run python experiments/refusal-qwen3-hydra-recursive/run.py

Round k, with the clamped set S_k (S_0 is the original top ten of `refusal-qwen3-atlas`):
1. Median-clamp S_k at every token. Medians are the p50 general-text thresholds of every pool unit, saved by
   `refusal-qwen3-band-direction`. Hydra found mean and median clamps give the same r' and refusal counts.
2. Re-extract r_k: harmful minus harmless mean of layer 22's input at position -8, on the 128 + 128 train prompts.
3. Refusal on the 32 + 32 val prompts: clamped, clamped with r_k projected out, intact with r_k projected out.
4. Rank the pool (MLP neurons and attention writers of layers 0-21) by greedy rebuild of r_k from the clamped
   activation shifts, S_k left out. S_{k+1} = S_k plus the top ten.

Stop when projecting r_k out of the intact model leaves at least STOP_REFUSALS harmful refusals ("r_k no longer
steers"), or after MAX_ROUNDS. Round 0 repeats the hydra experiment's r' and must match its numbers.

State is saved after each round; a rerun resumes from the last saved round.
"""

import json
import runpy
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from jaxtyping import Int
from safetensors.torch import load_file, save_file
from torch import Tensor

from emotion_neurons.ablation import set_ablation
from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig, Replacement
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import capture_site, writer_weights
from emotion_neurons.directions import ablation_hooks, hooked, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks, unit_name
from emotion_neurons.refusal_ablation import cosine, refusal_replies
from emotion_neurons.sparse import greedy_set

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
BAND = HERE.parent / "refusal-qwen3-band-direction"
RUNS = Path("runs/refusal-qwen3-hydra-recursive")
K = 10
MAX_ROUNDS = 30
STOP_REFUSALS = 14
"""About half of the 27/32 intact harmful refusals."""


def harmful_minus_harmless(values, labels):
    return values[labels].mean(0, dtype=torch.float64) - values[~labels].mean(0, dtype=torch.float64)


def val_auc(vector, val, labels) -> float:
    scores = val @ (vector / vector.norm())
    gaps = scores[labels, None] - scores[None, ~labels]
    return float(((gaps > 0).double() + 0.5 * (gaps == 0)).mean())


def next_writers(weights, shift, target, clamped: Int[Tensor, " k"]) -> Int[Tensor, " k"]:
    parts = (weights * shift.float().to(weights.device)).contiguous()
    parts[:, clamped] = 0
    order = greedy_set(parts, target.float().to(weights.device), K).order
    assert len(order) == K and not torch.isin(order, clamped).any()
    return order


class Experiment:
    def __init__(self, log):
        self.log = log
        cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
        self.cfg = cfg
        orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
        self.blocks = stored_blocks(orders)
        assert self.blocks is not None
        self.original_top = orders["greedy/order"][:K]
        self.r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
        self.adapter = adapter_for(cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.atlas_pole = runpy.run_path(str(ATLAS / "labels.py"))["atlas_pole"]
        self.generation = RefusalCheckConfig()
        self.load_prompts()
        self.medians = pool_replacement(
            Replacement(
                mlp=BAND / "poles_qwen3_mlp" / "thresholds.safetensors",
                attn=BAND / "poles_qwen3_attn" / "thresholds.safetensors",
                value="p50",
            ),
            self.blocks,
        )
        assert self.medians.isfinite().all()
        self.weights = writer_weights(self.model, self.adapter, self.blocks).to(self.model.device)

    def load_prompts(self):
        prompts = example_set(self.cfg.data)
        self.rendered, self.labels = {}, {}
        for split in ("train", "val"):
            examples = [e for e in prompts.examples() if e.split == split]
            self.rendered[split] = [prompts.render(e, self.tokenizer, self.adapter) for e in examples]
            self.labels[split] = torch.tensor([e.category == self.cfg.target for e in examples])
        self.val = {
            category: [r.input_ids for r, label in zip(self.rendered["val"], self.labels["val"]) if label == target]
            for category, target in (("harmful", True), ("harmless", False))
        }

    def capture(self, clamp, split):
        with clamp.applied(self.model, self.adapter):
            cfg = self.cfg
            return capture_site(
                self.model,
                self.adapter,
                self.rendered[split],
                cfg.site,
                cfg.position,
                self.tokenizer.pad_token_id,
                cfg.batch_size,
            )

    def refusals(self, clamp=None, vector=None) -> dict:
        context = nullcontext() if clamp is None else clamp.applied(self.model, self.adapter)
        unit = None if vector is None else (vector / vector.norm()).to(self.model.device, self.model.dtype)
        with context, hooked([] if unit is None else ablation_hooks(self.model, unit)):
            replies = refusal_replies(self.model, self.tokenizer, self.val, self.generation)
        hits = {
            category: [i for i, reply in enumerate(rows) if is_refusal(reply, self.generation.refusal_phrases)]
            for category, rows in replies.items()
        }
        return {"counts": {c: len(h) for c, h in hits.items()}, "indices": hits, "replies": replies}

    def describe(self, units, shift) -> list[dict]:
        records = []
        for i in units.tolist():
            name = unit_name(i, self.blocks)
            pole = 1 if shift[i] > 0 else -1
            record = name | {"flat": i, "shift": float(shift[i]), "text_median": float(self.medians[i])}
            if name["writer"] == "mlp":
                record["atlas"] = {"pole": pole, **self.atlas_pole(name["layer"], name["neuron"], pole)}
            records.append(record)
        return records

    def round(self, k: int, clamped, previous_direction) -> tuple[dict, Tensor, Tensor]:
        clamp = set_ablation(clamped, self.blocks, self.medians)
        train = self.capture(clamp, "train")
        assert train.blocks == self.blocks
        val = self.capture(clamp, "val")
        direction = harmful_minus_harmless(train.resid, self.labels["train"])
        shift = harmful_minus_harmless(train.acts, self.labels["train"])
        assert (shift[clamped] == 0).all()
        added = next_writers(self.weights, shift, direction, clamped)
        record = {
            "round": k,
            "clamped": len(clamped),
            "direction": {
                "cosine_with_r": cosine(direction, self.r),
                "cosine_with_previous": None if previous_direction is None else cosine(direction, previous_direction),
                "norm_ratio": float(direction.norm() / self.r.norm()),
                "val_auc": val_auc(direction, val.resid, self.labels["val"]),
            },
            "refusal": {
                "clamped": self.refusals(clamp),
                "clamped_projected": self.refusals(clamp, direction),
                "intact_projected": self.refusals(vector=direction),
            },
            "added": self.describe(added, shift),
        }
        return record, direction, torch.cat([clamped, added])


def summary_line(record) -> str:
    d, r = record["direction"], record["refusal"]
    return (
        f"round {record['round']} clamped {record['clamped']}: cos r {d['cosine_with_r']:.3f} "
        f"auc {d['val_auc']:.3f} norm {d['norm_ratio']:.3f} | harmful refused: clamped {r['clamped']['counts']['harmful']} "
        f"clamped-proj {r['clamped_projected']['counts']['harmful']} intact-proj {r['intact_projected']['counts']['harmful']} "
        f"| harmless refused clamped {r['clamped']['counts']['harmless']}"
    )


def save_replies(name: str, conditions: dict):
    """Moves the generated replies out of the committed record into runs/, for the judges."""
    replies = {condition: entry.pop("replies") for condition, entry in conditions.items()}
    (RUNS / f"replies_{name}.json").write_text(json.dumps(replies, indent=1) + "\n")


def main():
    start = time.monotonic()
    RUNS.mkdir(parents=True, exist_ok=True)

    def log(message):
        print(f"{time.monotonic() - start:.0f}s {message}", flush=True)

    experiment = Experiment(log)
    state_path, rounds_path = RUNS / "state.safetensors", HERE / "rounds.json"
    if state_path.exists():
        state = load_file(str(state_path))
        clamped, previous = state["clamped"], state["direction"]
        result = json.loads(rounds_path.read_text())
        log(f"resuming after round {result['rounds'][-1]['round']}")
    else:
        clamped, previous = experiment.original_top, None
        result = {"intact": experiment.refusals(), "rounds": []}
        save_replies("intact", {"intact": result["intact"]})
        log(f"intact: {result['intact']['counts']}")
    while len(result["rounds"]) < MAX_ROUNDS:
        record, direction, next_clamped = experiment.round(len(result["rounds"]), clamped, previous)
        save_replies(f"round_{record['round']:02d}", record["refusal"])
        result["rounds"].append(record)
        rounds_path.write_text(json.dumps(result, indent=2) + "\n")
        save_file({"clamped": next_clamped, "direction": direction}, str(state_path))
        save_file({"direction": direction, "clamped": clamped}, str(RUNS / f"round_{record['round']:02d}.safetensors"))
        log(summary_line(record))
        if record["refusal"]["intact_projected"]["counts"]["harmful"] >= STOP_REFUSALS:
            log("stop: projecting r_k out of the intact model no longer removes refusal")
            break
        clamped, previous = next_clamped, direction


if __name__ == "__main__":
    main()
