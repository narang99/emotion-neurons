"""The ablation experiments of the paper (`docs/paper.md`) for one refusal study.

- Depth: where each unit's mean value on the target prompts sits in its own distribution over general text.
  - The distribution is given by the unit's quantiles in the poles files (p1, p3, p5, p10, p50, p90, p95, p97, p99).
  - A unit pushed up by the target prompts (Δ > 0) is read at its high side, one pushed down at its low side.
  - Bins: past p99 (or p1), p97-p99, p95-p97, p90-p95, inside p10-p90. Counted per greedy rank bin, and for random units.
- Band: every unit of layers 0 to L - 1 with a value strictly inside a band (e.g. p3/p97) is set to its median, at
  every token (`ablation.MeanAblation`). Random control: as many units per token, at random.
  - r' is the direction recomputed in the ablated model. Then r' is projected out of the intact model: the ASR says
    whether the tails alone carry the part of r that matters.
- Set median: the k units of an arm (top, from_offset, random) set to their median at every token
  (`ablation.SetAblation`). The ASR is measured on that ablated model, with nothing projected out.
- Refusal is the phrase score of the study's val prompts (`behaviours.refusal.PhraseScore`).
"""

import torch
from pydantic import BaseModel

from .ablation import MeanAblation, StackedAblation, load_poles, set_ablation
from .behaviours.refusal import PhraseScore, no_hooks
from .config import Writer
from .pool import poles_path, pool_replacement, pool_values
from .site_direction import cosine, site_activations, site_vectors
from .study import SavedOrder, Study

DEPTH_BINS = ["past p99", "p97-p99", "p95-p97", "p90-p95", "inside p10-p90"]
HIGH_SIDE = ["p99", "p97", "p95", "p90"]
LOW_SIDE = ["p1", "p3", "p5", "p10"]


def depth_bin(value: float, quantiles: dict[str, float], pole: int) -> str:
    """The bin of a unit's mean, read on the side of its pole."""
    sides = HIGH_SIDE if pole > 0 else LOW_SIDE
    for name, q in zip(DEPTH_BINS, sides):
        if (value >= quantiles[q]) if pole > 0 else (value <= quantiles[q]):
            return name
    return DEPTH_BINS[-1]


def rank_bins(n: int) -> list[tuple[int, int]]:
    edges = [0, 10, 100, 1000, 3000]
    return [(a, min(b, n)) for a, b in zip(edges, edges[1:]) if a < n]


class Depth:
    def __init__(self, study: Study, order: SavedOrder):
        self.order = order
        names = HIGH_SIDE + LOW_SIDE
        self.quantiles = {q: pool_values(study.cfg.poles, order.blocks, q) for q in names}
        self.target_mean = order.tensors["target_mean"]

    def bins_of(self, units: list[int]) -> list[str]:
        return [
            depth_bin(
                float(self.target_mean[u]),
                {q: float(v[u]) for q, v in self.quantiles.items()},
                1 if float(self.order.shift[u]) > 0 else -1,
            )
            for u in units
        ]

    def table(self, n_random: int = 1000) -> dict:
        greedy = self.order.greedy.tolist()
        rows = {f"ranks {a}-{b - 1}": self.bins_of(greedy[a:b]) for a, b in rank_bins(len(greedy))}
        rows[f"random {n_random}"] = self.bins_of(self.order.random[:n_random].tolist())
        return {name: {b: bins.count(b) for b in DEPTH_BINS} | {"units": len(bins)} for name, bins in rows.items()}


class AblationRecord(BaseModel):
    name: str
    cosine_with_r: float
    norm: float
    ablated_model: dict[str, float]
    r_prime_projected_out: dict[str, float] | None = None
    ablated_fraction: dict[str, float] | None = None


class PaperAblations:
    def __init__(self, study: Study):
        self.study, self.cfg = study, study.cfg
        self.order = study.saved_order()
        b = study.behaviour
        self.score = PhraseScore(study.model, study.tokenizer, study.val_ids(b.target), study.val_ids(b.other), b.check)
        self.r = self.direction()

    def direction(self, ablation=None) -> torch.Tensor:
        site, tok = self.cfg.site, self.study.tokenizer
        acts = {
            c: site_activations(
                self.study.model, rows, site.layer, site.position, tok.pad_token_id, self.cfg.batch_size, ablation
            )
            for c, rows in self.study.train.items()
        }
        return site_vectors(acts, self.study.target)["direction"]

    def intact(self) -> dict:
        rates, _ = self.score(no_hooks)
        projected, _ = self.score(self.study.remove(self.r, self.order))
        return {"norm": float(self.r.norm()), "intact_model": rates, "r_projected_out": projected}

    def band_ablation(self, low: str, high: str, kind: str, writers: list[Writer]) -> StackedAblation:
        device = self.study.model.device
        parts = [
            MeanAblation(
                load_poles(poles_path(self.cfg.poles, w.kind), low, high, device, self.cfg.poles.replacement),
                kind,
                self.cfg.pool_layers,
                writer=w,
            )
            for w in writers
        ]
        return StackedAblation(parts)

    def band_record(self, low: str, high: str, kind: str, writers: list[Writer]) -> AblationRecord:
        torch.manual_seed(self.cfg.band.mask_seed)
        ablation = self.band_ablation(low, high, kind, writers)
        with ablation.applied(self.study.model, self.study.adapter):
            r_prime = self.direction(ablation)
            fraction = {w.kind: sum(p.ablated_fraction().values()) / len(p.layers) for w, p in zip(writers, ablation.parts)}
            own, _ = self.score(no_hooks)
        projected, _ = self.score(self.study.remove(r_prime, self.order))
        name = f"{low}_{high}/{'+'.join(w.kind for w in writers)}/{kind}"
        return AblationRecord(
            name=name,
            cosine_with_r=cosine(r_prime, self.r),
            norm=float(r_prime.norm()),
            ablated_model=own,
            r_prime_projected_out=projected,
            ablated_fraction=fraction,
        )

    def band_records(self) -> list[AblationRecord]:
        records = []
        for low, high in self.cfg.band.bands:
            for writers in self.cfg.band.writer_sets:
                for kind in ("band", "random"):
                    record = self.band_record(low, high, kind, writers)
                    print(
                        f"[band {record.name}] cosine {record.cosine_with_r:.3f}, r' out {record.r_prime_projected_out}",
                        flush=True,
                    )
                    records.append(record)
        return records

    def set_median_record(self, arm: str, k: int, replacement) -> AblationRecord:
        units = self.order.arm(arm, k, self.cfg.set_median.offset)
        ablation = set_ablation(units, self.order.blocks, replacement)
        with ablation.applied(self.study.model, self.study.adapter):
            r_prime = self.direction(ablation)
            own, _ = self.score(no_hooks)
        return AblationRecord(
            name=f"{arm}_k{k}", cosine_with_r=cosine(r_prime, self.r), norm=float(r_prime.norm()), ablated_model=own
        )

    def set_median_records(self) -> list[AblationRecord]:
        s = self.cfg.set_median
        replacement = pool_replacement(self.cfg.poles, self.order.blocks)
        records = []
        for arm in s.arms:
            for k in s.sizes:
                if not self.order.arm_fits(arm, k, s.offset):
                    continue
                record = self.set_median_record(arm, k, replacement)
                print(f"[set median {record.name}] cosine {record.cosine_with_r:.3f}, {record.ablated_model}", flush=True)
                records.append(record)
        return records
