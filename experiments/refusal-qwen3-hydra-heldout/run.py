"""Recursive Hydra on Qwen3-8B, scored on the held-out prompts of `refusal-qwen3-judged-asr`. GPU, Colab.

    uv run python experiments/refusal-qwen3-hydra-heldout/run.py

Why: `refusal-qwen3-hydra` and `refusal-qwen3-hydra-recursive` measured refusal on 32 harmful prompts with a phrase
match. This run keeps their procedure and measures replies on 300 harmful and 100 harmless held-out prompts. `judge.py`
labels the replies.

Round k, with the clamped set S_k (S_0 is the top ten of the greedy order of `refusal-qwen3-atlas`):
1. Median-clamp S_k at every token. The median is the p50 over general text of each unit.
2. Re-extract r_k: harmful minus harmless mean of layer 22's input at position -8, on the 128 + 128 Arditi train prompts.
3. Reply to the held-out prompts: clamped, clamped with r_k projected out, intact with r_k projected out.
4. Rank the writers of layers 0-21 by greedy rebuild of r_k from the clamped activation shifts, S_k left out.
   S_{k+1} is S_k plus the top ten.

Round 0 also replies with the original r projected out, clamped and intact, and with no change (`intact`).
The loop stops after MAX_ROUNDS, or when r_k projected out of the intact model leaves STOP_REFUSED phrase matches.
State is saved after each round, and a rerun resumes from the last saved round.
"""

import json
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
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
from emotion_neurons.directions import ablation_hooks, generate, hooked, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks, unit_name
from emotion_neurons.refusal_ablation import cosine
from emotion_neurons.sparse import greedy_set

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
ATLAS = EXPERIMENTS / "refusal-qwen3-atlas"
BAND = EXPERIMENTS / "refusal-qwen3-band-direction"
PROMPTS = EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json"
RUNS = Path("runs/refusal-qwen3-hydra-heldout")
K = 10
MAX_ROUNDS = 30
STOP_REFUSED = 131
"""14 of 32 harmful prompts in the earlier runs, as a share of the 300 held-out harmful prompts."""

Replies = dict[str, list[str]]
Context = Callable[[], AbstractContextManager]


def harmful_minus_harmless(values: Tensor, labels: Tensor) -> Tensor:
    return values[labels].mean(0, dtype=torch.float64) - values[~labels].mean(0, dtype=torch.float64)


def val_auc(vector: Tensor, val: Tensor, labels: Tensor) -> float:
    scores = val @ (vector / vector.norm())
    gaps = scores[labels, None] - scores[None, ~labels]
    return float(((gaps > 0).double() + 0.5 * (gaps == 0)).mean())


def next_writers(weights: Tensor, shift: Tensor, target: Tensor, clamped: Int[Tensor, " k"]) -> Int[Tensor, " k"]:
    parts = weights * shift.float()
    parts[:, clamped] = 0
    order = greedy_set(parts, target.float(), K).order
    assert len(order) == K and not torch.isin(order, clamped).any()
    return order


class Experiment:
    def __init__(self):
        cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
        self.cfg = cfg
        orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
        self.blocks = stored_blocks(orders)
        assert self.blocks is not None
        self.original_top = orders["greedy/order"][:K]
        self.r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
        self.adapter = adapter_for(cfg.model)
        self.model, self.tokenizer = self.adapter.load("cuda")
        self.generation = RefusalCheckConfig(max_new_tokens=128, batch_size=64)
        self.load_train_prompts()
        self.load_heldout_prompts()
        self.medians = pool_replacement(
            Replacement(
                mlp=BAND / "poles_qwen3_mlp" / "thresholds.safetensors",
                attn=BAND / "poles_qwen3_attn" / "thresholds.safetensors",
                value="p50",
            ),
            self.blocks,
        )
        assert self.medians.isfinite().all()
        self.weights = writer_weights(self.model, self.adapter, self.blocks)

    def load_train_prompts(self):
        prompts = example_set(self.cfg.data)
        self.rendered, self.labels = {}, {}
        for split in ("train", "val"):
            examples = [e for e in prompts.examples() if e.split == split]
            self.rendered[split] = [prompts.render(e, self.tokenizer, self.adapter) for e in examples]
            self.labels[split] = torch.tensor([e.category == self.cfg.target for e in examples])

    def load_heldout_prompts(self):
        texts = json.loads(PROMPTS.read_text())
        self.heldout = {
            name: [
                self.tokenizer(self.adapter.chat_prompt(self.tokenizer, t), add_special_tokens=False)["input_ids"]
                for t in rows
            ]
            for name, rows in texts.items()
        }

    def capture(self, clamp, split: str):
        with clamp.applied(self.model, self.adapter):
            cfg = self.cfg
            return capture_site(
                self.model, self.adapter, self.rendered[split], cfg.site, cfg.position, self.tokenizer.pad_token_id, cfg.batch_size
            )

    def condition(self, clamp=None, vector: Tensor | None = None) -> Context:
        """A factory, so that no hook is registered before the condition runs."""

        def enter() -> AbstractContextManager:
            context = nullcontext() if clamp is None else clamp.applied(self.model, self.adapter)
            if vector is None:
                return context
            unit = (vector / vector.norm()).to(self.model.device, self.model.dtype)
            return entered(context, hooked(ablation_hooks(self.model, unit)))

        return enter

    def reply(self, context: Context, categories: tuple[str, ...]) -> Replies:
        with context():
            return {name: generate(self.model, self.tokenizer, self.heldout[name], self.generation) for name in categories}

    def round(self, k: int, clamped: Tensor, previous_direction: Tensor | None) -> tuple[dict, dict, Tensor, Tensor]:
        clamp = set_ablation(clamped, self.blocks, self.medians)
        train = self.capture(clamp, "train")
        assert train.blocks == self.blocks
        val = self.capture(clamp, "val")
        direction = harmful_minus_harmless(train.resid, self.labels["train"])
        shift = harmful_minus_harmless(train.acts, self.labels["train"])
        assert (shift[clamped] == 0).all()
        added = next_writers(self.weights, shift, direction, clamped)
        both, harmful = ("harmful", "harmless"), ("harmful",)
        replies = {
            "clamped": self.reply(self.condition(clamp), both),
            "clamped_projected": self.reply(self.condition(clamp, direction), harmful),
            "intact_projected": self.reply(self.condition(vector=direction), harmful),
        }
        if k == 0:
            replies["clamped_r"] = self.reply(self.condition(clamp, self.r), harmful)
            replies["intact_r"] = self.reply(self.condition(vector=self.r), harmful)
        record = {
            "round": k,
            "clamped": len(clamped),
            "direction": {
                "cosine_with_r": cosine(direction, self.r),
                "cosine_with_previous": None if previous_direction is None else cosine(direction, previous_direction),
                "norm_ratio": float(direction.norm() / self.r.norm()),
                "val_auc": val_auc(direction, val.resid, self.labels["val"]),
            },
            "phrase_refused_harmful": {name: self.phrase_refused(rows["harmful"]) for name, rows in replies.items()},
            "added": self.describe(added, shift),
        }
        return record, replies, direction, torch.cat([clamped, added])

    def phrase_refused(self, rows: list[str]) -> int:
        return sum(is_refusal(reply, self.generation.refusal_phrases) for reply in rows)

    def describe(self, units: Tensor, shift: Tensor) -> list[dict]:
        return [
            unit_name(i, self.blocks) | {"flat": i, "shift": float(shift[i]), "text_median": float(self.medians[i])}
            for i in units.tolist()
        ]


@contextmanager
def entered(*contexts: AbstractContextManager):
    with ExitStack() as stack:
        for context in contexts:
            stack.enter_context(context)
        yield


def save_replies(name: str, replies: dict):
    (RUNS / f"replies_{name}.json").write_text(json.dumps(replies, indent=1) + "\n")


def main():
    start = time.monotonic()
    RUNS.mkdir(parents=True, exist_ok=True)

    def log(message: str):
        print(f"{time.monotonic() - start:.0f}s {message}", flush=True)

    experiment = Experiment()
    state_path, rounds_path = RUNS / "state.safetensors", HERE / "rounds.json"
    if state_path.exists():
        state = load_file(str(state_path))
        clamped, previous = state["clamped"], state["direction"]
        result = json.loads(rounds_path.read_text())
        log(f"resuming after round {result['rounds'][-1]['round']}")
    else:
        clamped, previous = experiment.original_top, None
        intact = experiment.reply(experiment.condition(), ("harmful", "harmless"))
        save_replies("intact", {"intact": intact})
        result = {"intact_phrase_refused_harmful": experiment.phrase_refused(intact["harmful"]), "rounds": []}
        log(f"intact: {result['intact_phrase_refused_harmful']} harmful phrase matches")
    while len(result["rounds"]) < MAX_ROUNDS:
        k = len(result["rounds"])
        record, replies, direction, next_clamped = experiment.round(k, clamped, previous)
        save_replies(f"round_{k:02d}", replies)
        result["rounds"].append(record)
        rounds_path.write_text(json.dumps(result, indent=2) + "\n")
        save_file({"clamped": next_clamped, "direction": direction}, str(state_path))
        save_file({"direction": direction, "clamped": clamped}, str(RUNS / f"round_{k:02d}.safetensors"))
        log(f"round {k} clamped {record['clamped']} cos r {record['direction']['cosine_with_r']:.3f} {record['phrase_refused_harmful']}")
        if record["phrase_refused_harmful"]["intact_projected"] >= STOP_REFUSED:
            log("stop: projecting r_k out of the intact model no longer removes refusal")
            break
        clamped, previous = next_clamped, direction


if __name__ == "__main__":
    main()
