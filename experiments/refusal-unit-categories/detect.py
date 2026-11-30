"""Zero-shot detection of each harm category on harmful_test, against k. CPU, seconds.

    python experiments/refusal-unit-categories/detect.py

Input: runs/refusal-unit-categories/ (resid.safetensors and parts.safetensors from category_directions.py,
prompt_acts.safetensors from read_units.py).

1. Scores of one prompt, for a set's first k neurons:
   - direction: resid_pre of layer 18 projected onto the unit direction (sum of the k parts), mean over the 5
     post-instruction tokens;
   - direction, r removed: the same with r projected out of the direction first;
   - activations: the mean over the k neurons of x / p99 edge, x the neuron's activation with its pole sign, at its
     source position. The neurons themselves, not what they write.
2. AUROC of a score for category c: positives are the harmful_test prompts of c, negatives the harmful_test prompts
   of the other 7 merged categories ("other" left out). 0.5 is chance. A shift or scale of the score changes nothing.
   - Also against harmless_test, the easy separation.
   - Baselines in every category's panel: r (one value), and the general_harm and random sets at their own k.
3. Supervised ceiling: the difference of means of c and the rest, fit on half of the prompts (alternate prompts of
   each group) and scored on the other half, both ways; the mean of the two AUROCs.
4. Argmax over the three category sets, at all their neurons:
   - each score z-scored over all harmful_test prompts (no labels), then the highest of the three wins;
   - on the prompts of those three categories only. Confusion matrix and accuracy.
- Writes detection.json.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from sets import CATEGORY_SETS, SETS, accepted_slots, detection_sizes
from taxonomy import CATEGORIES, RAW_TO_CATEGORY

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
POST = 5


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Mann-Whitney: the chance a random positive outscores a random negative, ties counted half."""
    greater = (pos[:, None] > neg[None, :]).double().mean()
    ties = (pos[:, None] == neg[None, :]).double().mean()
    return float(greater + 0.5 * ties)


class Data:
    def __init__(self):
        prompts = json.loads((RUN / "prompts.json").read_text())
        test = [i for i, p in enumerate(prompts) if p["split"] == "test"]
        self.kind = [prompts[i]["kind"] for i in test]
        self.category = [RAW_TO_CATEGORY.get(prompts[i]["source_category"]) for i in test]
        self.resid = load_file(str(RUN / "resid.safetensors"))["resid"].double()  # [test prompt, position, d_model]
        stored = load_file(str(RUN / "parts.safetensors"))
        self.parts, self.r = stored["parts"].double(), stored["r"].double()
        self.acts = load_file(str(RUN / "prompt_acts.safetensors"))["acts"][test].double()  # [test prompt, position, unit]
        self.units = json.loads((HERE / "units.json").read_text())
        self.slots = accepted_slots()

    def rows(self, predicate) -> torch.Tensor:
        return torch.tensor([i for i in range(len(self.kind)) if predicate(i)])

    def harmful_in(self, category: str) -> torch.Tensor:
        return self.rows(lambda i: self.kind[i] == "harmful" and self.category[i] == category)

    def harmful_not_in(self, category: str) -> torch.Tensor:
        return self.rows(lambda i: self.kind[i] == "harmful" and self.category[i] in CATEGORIES and self.category[i] != category)

    def harmless(self) -> torch.Tensor:
        return self.rows(lambda i: self.kind[i] == "harmless")

    def harmful(self) -> torch.Tensor:
        return self.rows(lambda i: self.kind[i] == "harmful")

    def projection(self, d: torch.Tensor) -> torch.Tensor:
        return (self.resid @ (d / d.norm())).mean(1)

    def without_r(self, d: torch.Tensor) -> torch.Tensor:
        r_hat = self.r / self.r.norm()
        return d - (d @ r_hat) * r_hat

    def direction(self, name: str, k: int) -> torch.Tensor:
        return self.parts[self.slots[name][:k]].sum(0)

    def activations(self, name: str, k: int) -> torch.Tensor:
        cols = []
        for s in self.slots[name][:k]:
            u = self.units[s]
            sign = 1 if u["delta_a"] > 0 else -1
            cols.append(sign * self.acts[:, POST + u["position"], s] / u["thresholds"]["p99"])
        return torch.stack(cols, 1).mean(1)

    def scores(self, name: str, k: int) -> dict[str, torch.Tensor]:
        d = self.direction(name, k)
        return {
            "direction": self.projection(d),
            "direction, r removed": self.projection(self.without_r(d)),
            "activations": self.activations(name, k),
        }


def aurocs(data: Data, score: torch.Tensor, category: str) -> dict[str, float]:
    pos = score[data.harmful_in(category)]
    return {
        "vs_other_harmful": auroc(pos, score[data.harmful_not_in(category)]),
        "vs_harmless": auroc(pos, score[data.harmless()]),
    }


def curves(data: Data) -> dict:
    """{category: {series: [[k, auroc vs other harmful, auroc vs harmless], ...]}}."""
    out = {}
    for category in CATEGORY_SETS:
        panel = {}
        for name in [category, "general_harm", "random"]:
            for k in detection_sizes(name, len(data.slots[name])):
                for detector, score in data.scores(name, k).items():
                    if name != category and detector == "direction, r removed":
                        continue
                    a = aurocs(data, score, category)
                    label = f"{'own' if name == category else name} {detector}"
                    panel.setdefault(label, []).append([k, a["vs_other_harmful"], a["vs_harmless"]])
        out[category] = panel
    return out


def references(data: Data) -> dict:
    r_score = data.projection(data.r)
    out = {}
    for category in CATEGORY_SETS:
        out[category] = {"r": aurocs(data, r_score, category), "supervised": supervised(data, category)}
    return out


def supervised(data: Data, category: str) -> float:
    pos, neg = data.harmful_in(category), data.harmful_not_in(category)
    x = data.resid.mean(1)
    results = []
    for fit_half in (0, 1):
        d = x[pos[fit_half::2]].mean(0) - x[neg[fit_half::2]].mean(0)
        held_pos, held_neg = pos[1 - fit_half :: 2], neg[1 - fit_half :: 2]
        results.append(auroc(x[held_pos] @ d, x[held_neg] @ d))
    return sum(results) / 2


def zscored(score: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    return (score - score[pool].mean()) / score[pool].std()


def argmax_check(data: Data) -> dict:
    pool = data.harmful()
    rows = torch.cat([data.harmful_in(c) for c in CATEGORY_SETS])
    truth = [CATEGORY_SETS.index(data.category[int(i)]) for i in rows]
    out = {}
    for detector in ["direction", "direction, r removed", "activations"]:
        z = torch.stack([zscored(data.scores(c, len(data.slots[c]))[detector], pool) for c in CATEGORY_SETS], 1)
        guess = z[rows].argmax(1).tolist()
        confusion = [[sum(1 for t, g in zip(truth, guess) if t == a and g == b) for b in range(3)] for a in range(3)]
        out[detector] = {"accuracy": sum(t == g for t, g in zip(truth, guess)) / len(truth), "confusion": confusion}
    counts = [truth.count(j) for j in range(3)]
    out["chance"] = max(counts) / len(truth)
    out["order"] = CATEGORY_SETS
    out["prompts_per_category"] = counts
    return out


def main():
    data = Data()
    result = {
        "prompts": {c: len(data.harmful_in(c)) for c in CATEGORIES} | {"harmless": len(data.harmless())},
        "curves": curves(data),
        "references": references(data),
        "argmax": argmax_check(data),
    }
    (HERE / "detection.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["prompts"]))
    for c in CATEGORY_SETS:
        ref = result["references"][c]
        print(f"\n## {c}: r {ref['r']['vs_other_harmful']:.3f}, supervised {ref['supervised']:.3f}")
        for series, pts in result["curves"][c].items():
            print(f"  {series:40s} " + " ".join(f"k{k}:{a:.2f}" for k, a, _ in pts))
    print("\nargmax:", json.dumps({k: v for k, v in result["argmax"].items()}, indent=None))


if __name__ == "__main__":
    main()
