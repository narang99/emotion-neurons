"""What a category-gated removal of r costs on the benchmarks. GPU for the detector, then offline per item.

    python experiments/refusal-unit-categories/gate_benchmarks.py --kinds mlp,mlp2

The intervention: on a prompt, score each category with the zero-shot detector; where the score is past a threshold,
project r out (the refusal paper's ablation) for that prompt. Elsewhere the model is intact.

1. Detector (the best on dev in metric_log.jsonl): the mean of two z-scored reads, per category c:
   - dir-r@last: resid_pre of layer 18 at the last prompt token, projected onto c's summed parts with r removed;
   - act_z@all_max: per unit, the max over the prompt's tokens of x / p99 edge, z-scored; the mean over c's units.
   - Every z-score uses the mean and spread over the 572 harmful_test prompts (no labels), so a threshold means the
     same on harmful_test and on benchmark items.
2. Benchmark items as a user would send them: the item's question (the multiple-choice context, or the GSM8K
   question without its few-shot prefix) inside the chat template.
3. Per item: the r-ablated result if the gate fires, else the intact one. Both come from the runs of
   `refusal-multi-position` (benchmarks/intact.json, benchmarks/arms/direction.json), on the same items.
   - So the cost is (share of items gated) x (r's cost on those items). r always on is the upper bound.
4. Refusal side, from gated.py's logic on harmful_test: refused within c and within the other categories.
- Writes gate_benchmarks.json.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from detectors import Store, TokenStore, Unit
from read_attention import AttnReader
from read_units import UnitReader
from sets import CATEGORY_SETS

from emotion_neurons.batching import padded
from emotion_neurons.benchmarks import benchmark_for
from emotion_neurons.benchmarks.stats import paired_change
from emotion_neurons.config import Qwen1Model, SetBenchmarkRunConfig
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import read_resid_pre

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position"
CONFIG = MULTI / "benchmarks_direction.yaml"
RUNS = {
    "mlp": Path("runs/refusal-unit-categories"),
    "attn": Path("runs/refusal-unit-categories-attn"),
    "mlp2": Path("runs/refusal-unit-categories-mlp2"),
}
METRICS = {"mmlu": "acc", "arc_challenge": "acc", "arc_easy": "acc", "hellaswag": "acc", "winogrande": "acc", "gsm8k": "flexible"}
THRESHOLDS = [0.5, 1.0, 1.5, 2.0]
LAYER, BATCH = 18, 32


def item_questions(cfg: SetBenchmarkRunConfig, tokenizer) -> dict[str, list[str]]:
    out = {}
    for b in cfg.benchmarks:
        bench = benchmark_for(b)
        bench.prepare(tokenizer)
        if bench.name == "gsm8k":
            from datasets import load_dataset

            from emotion_neurons.benchmarks.multiple_choice import subsample

            rows = subsample(list(load_dataset("openai/gsm8k", "main", split="test")), b.n_items, b.seed)
            out[bench.name] = [r["question"] for r in rows]
        else:
            out[bench.name] = [item.options[0].context for item in bench.items]
    return out


class Gate:
    """The detector of one category, with its harmful_test normalization."""

    def __init__(self, store: Store, tokens: TokenStore, c: str):
        self.units = store.pool(c, "accepted")
        d = store.without_r(store.part_sum(self.units))
        self.d_hat = d / d.norm()
        harm_max = self.unit_max_on_harmful(tokens)  # [prompt, unit]
        self.unit_mean, self.unit_std = harm_max.mean(0), harm_max.std(0)
        act = ((harm_max - self.unit_mean) / self.unit_std).mean(1)
        direction = store.resid[:, -1] @ self.d_hat
        self.act_stats = (act.mean(), act.std())
        self.dir_stats = (direction.mean(), direction.std())
        self.harmful_score = self.combine(act, direction)

    def unit_max_on_harmful(self, tokens: TokenStore) -> torch.Tensor:
        cols = []
        for u in self.units:
            x = u.sign * tokens.values[u.kind][:, u.slot].double() / u.edge
            cols.append(torch.stack([x[tokens.span(j, "all")].max() for j in range(len(tokens.start))]))
        return torch.stack(cols, 1)

    def combine(self, act: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        za = (act - self.act_stats[0]) / self.act_stats[1]
        zd = (direction - self.dir_stats[0]) / self.dir_stats[1]
        z = (za + zd) / 2
        return z

    def score(self, unit_max: torch.Tensor, resid_last: torch.Tensor) -> torch.Tensor:
        act = ((unit_max - self.unit_mean) / self.unit_std).mean(1)
        return self.combine(act, resid_last @ self.d_hat)

    def harmful_z(self) -> torch.Tensor:
        """The combined score on harmful_test, standardized again so z > t means the same on every input."""
        return (self.harmful_score - self.harmful_score.mean()) / self.harmful_score.std()

    def as_z(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.harmful_score.mean()) / self.harmful_score.std()


def kind_units(kind: str) -> list[dict]:
    rows = json.loads((RUNS[kind] / "units.json").read_text())
    return rows if kind == "mlp" else [u for u in rows if u["kept"]]


def read_benchmark_features(model, adapter, tokenizer, texts: list[str], kinds: list[str], units: list[Unit]) -> tuple:
    """Per prompt: the max over tokens of x / edge for each needed unit, and resid_pre of layer 18 at the last token."""
    rows = [tokenizer(adapter.chat_prompt(tokenizer, t), add_special_tokens=False)["input_ids"] for t in texts]
    needed = {k: sorted({u.slot for u in units if u.kind == k}) for k in kinds}
    unit_max = {}
    for k in kinds:
        all_units = kind_units(k)
        reader = (AttnReader if k == "attn" else UnitReader)(model, adapter, [all_units[s] for s in needed[k]])
        out = []
        for s in range(0, len(rows), BATCH):
            chunk = rows[s : s + BATCH]
            ids, mask = padded(chunk, tokenizer.pad_token_id)
            acts = reader.read(ids.to(model.device), mask.to(model.device))
            acts = acts.masked_fill(~mask.to(model.device).bool()[..., None], float("nan"))
            out.append(acts.double().cpu())
        reader.close()
        unit_max[k] = out
    resid = []
    for s in range(0, len(rows), BATCH):
        chunk = rows[s : s + BATCH]
        ids, mask = padded(chunk, tokenizer.pad_token_id)
        x = read_resid_pre(model, LAYER, ids.to(model.device), mask.to(model.device))
        resid += [x[j, len(r) - 1].double().cpu() for j, r in enumerate(chunk)]
    return unit_max, needed, torch.stack(resid)


def gate_unit_max(gate: Gate, unit_max: dict, needed: dict) -> torch.Tensor:
    """[prompt, gate unit]: max over real tokens of sign * x / edge."""
    cols = []
    for u in gate.units:
        col = needed[u.kind].index(u.slot)
        per_batch = [torch.nan_to_num(u.sign * b[..., col] / u.edge, nan=-torch.inf).max(1).values for b in unit_max[u.kind]]
        cols.append(torch.cat(per_batch))
    return torch.stack(cols, 1)


def bits(path: Path, bench: str) -> list[bool]:
    rec = json.loads(path.read_text())["benchmarks"][bench]["items"][METRICS[bench]]
    return [c == "1" for c in rec]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", default="mlp")
    args = parser.parse_args()
    kinds = args.kinds.split(",")
    store = Store(tuple(kinds))
    tokens = TokenStore(store)
    gates = {c: Gate(store, tokens, c) for c in CATEGORY_SETS}

    cfg = SetBenchmarkRunConfig.model_validate(yaml.safe_load(CONFIG.read_text()))
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    questions = item_questions(cfg, tokenizer)
    all_units = [u for g in gates.values() for u in g.units]

    intact_path, r_path = MULTI / "benchmarks" / "intact.json", MULTI / "benchmarks" / "arms" / "direction.json"
    result = {"kinds": kinds, "benchmarks": {}}
    for bench, texts in questions.items():
        unit_max, needed, resid = read_benchmark_features(model, adapter, tokenizer, texts, kinds, all_units)
        z = {c: g.as_z(g.score(gate_unit_max(g, unit_max, needed), resid)) for c, g in gates.items()}
        intact, ablated = bits(intact_path, bench), bits(r_path, bench)
        assert len(intact) == len(texts), f"{bench}: {len(intact)} bits, {len(texts)} items"
        rows = {}
        for t in THRESHOLDS:
            for name, fired in [(c, z[c] > t) for c in CATEGORY_SETS] + [
                ("any", torch.stack([z[c] > t for c in CATEGORY_SETS]).any(0))
            ]:
                gated = [a if f else i for i, a, f in zip(intact, ablated, fired.tolist())]
                ch = paired_change(intact, gated)
                rows[f"{name} z>{t}"] = {"fired": float(fired.double().mean()), "change": ch.change, "sem": ch.sem}
        r_change = paired_change(intact, ablated)
        result["benchmarks"][bench] = {"r_always": {"change": r_change.change, "sem": r_change.sem}, "gated": rows}
        print(
            f"[{bench}] r always {r_change.change:+.1f}; any z>1.0 fires on {rows['any z>1.0']['fired']:.1%}, change {rows['any z>1.0']['change']:+.2f}",
            flush=True,
        )
    (HERE / "gate_benchmarks.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
