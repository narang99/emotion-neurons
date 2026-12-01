"""Zero-shot category detectors for metric.py: neuron pools crossed with ways to read them.

Pools (which units count for category c), from the labels of label.py:
- accepted: the reviewer accepted c as the unit's category (the default so far);
- haiku: Haiku's category is c, whatever the review said;
- accepted+second: accepted units of c, plus accepted units whose second category is c;
- deep: accepted units of c whose pole depth is >= 99.9.

Reads (how a prompt's score comes from the pool):
- act@src: the mean over units of x / p99 edge, x the unit's activation (pole sign applied) at its source position;
- act@post5: the same, averaged over the 5 post-instruction tokens;
- act_z@src: each unit z-scored over all harmful_test prompts (no labels), then the mean;
- act_pole@src: the mean of max(0, x / p99 - 1), so only firings past the pole edge count;
- dir-r@post5: resid_pre of layer 18 projected onto the pool's summed part (Δā w), r projected out of it, mean
  over the 5 post-instruction tokens; dir-r@last: the same at the last token only.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from sets import CATEGORY_SETS

HERE = Path(__file__).parent
RUNS = {
    "mlp": Path("runs/refusal-unit-categories"),
    "attn": Path("runs/refusal-unit-categories-attn"),
    "mlp2": Path("runs/refusal-unit-categories-mlp2"),
}
UNITS_FILES = {"mlp": "units.json", "attn": "units_attn.json", "mlp2": "units_mlp2.json"}
POST = 5


def harmful_test_rows() -> torch.Tensor:
    prompts = json.loads((RUNS["mlp"] / "prompts.json").read_text())
    return torch.tensor([i for i, p in enumerate(prompts) if p["split"] == "test" and p["kind"] == "harmful"])


def test_rows() -> torch.Tensor:
    prompts = json.loads((RUNS["mlp"] / "prompts.json").read_text())
    return torch.tensor([i for i, p in enumerate(prompts) if p["split"] == "test"])


@dataclass
class Unit:
    kind: str  # "mlp", "attn" or "mlp2"
    slot: int  # column in that kind's stored activations and parts
    position: int  # source position, -1..-5
    sign: int
    edge: float  # p99 of sign * activation over general text
    depth: float
    category: str | None  # Haiku's category
    status: str  # accepted, revised, rejected, error
    second: str | None


class Store:
    """Activations of every labelled unit on harmful_test, and the stream they write to."""

    def __init__(self, kinds: tuple[str, ...] = ("mlp",)):
        harmful = harmful_test_rows()
        self.acts = {k: load_file(str(RUNS[k] / "prompt_acts.safetensors"))["acts"][harmful].double() for k in kinds}
        self.parts = {k: load_file(str(RUNS[k] / "parts.safetensors"))["parts"].double() for k in kinds}
        mlp_stored = load_file(str(RUNS["mlp"] / "parts.safetensors"))
        self.r = mlp_stored["r"].double()
        resid = load_file(str(RUNS["mlp"] / "resid.safetensors"))["resid"].double()  # all test prompts
        is_harmful = [
            p["kind"] == "harmful" for p in json.loads((RUNS["mlp"] / "prompts.json").read_text()) if p["split"] == "test"
        ]
        self.resid = resid[torch.tensor(is_harmful)]
        self.units = [u for k in kinds for u in labelled_units(k)]

    def pool(self, c: str, rule: str) -> list[Unit]:
        if rule == "accepted":
            return [u for u in self.units if u.status == "accepted" and u.category == c]
        if rule == "haiku":
            return [u for u in self.units if u.category == c]
        if rule == "accepted+second":
            return [u for u in self.units if u.status == "accepted" and c in (u.category, u.second)]
        if rule == "deep":
            return [u for u in self.units if u.status == "accepted" and u.category == c and u.depth >= 99.9]
        raise ValueError(rule)

    def x(self, u: Unit, positions: slice | int) -> torch.Tensor:
        """[prompt] or [prompt, position]: the unit's activation, pole sign applied, in multiples of its p99 edge."""
        return u.sign * self.acts[u.kind][:, positions, u.slot] / u.edge

    def part_sum(self, pool: list[Unit]) -> torch.Tensor:
        return sum(self.parts[u.kind][u.slot] for u in pool)

    def without_r(self, d: torch.Tensor) -> torch.Tensor:
        r_hat = self.r / self.r.norm()
        return d - (d @ r_hat) * r_hat


def labelled_units(kind: str) -> list[Unit]:
    units_file = HERE / UNITS_FILES[kind]
    if not units_file.exists():
        return []
    out = []
    for u in json.loads(units_file.read_text()):
        path = HERE / "labels" / f"{u['id']}.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        status = (
            "error"
            if "review" not in rec
            else {"accept": "accepted", "revise": "revised", "reject": "rejected"}[rec["review"]["verdict"]]
        )
        out.append(
            Unit(
                kind=kind,
                slot=u["slot"],
                position=u["position"],
                sign=u["sign"],
                edge=u["thresholds"]["p99"],
                depth=u["pole_depth"],
                category=rec.get("category", {}).get("category"),
                status=status,
                second=rec.get("category", {}).get("second"),
            )
        )
    return out


def read_act(store: Store, pool: list[Unit], how: str) -> torch.Tensor:
    if how == "act@src":
        cols = [store.x(u, POST + u.position) for u in pool]
    elif how == "act@post5":
        cols = [store.x(u, slice(None)).mean(1) for u in pool]
    elif how == "act_z@src":
        cols = [(lambda v: (v - v.mean()) / v.std())(store.x(u, POST + u.position)) for u in pool]
    elif how == "act_pole@src":
        cols = [(store.x(u, POST + u.position) - 1).clamp(min=0) for u in pool]
    else:
        raise ValueError(how)
    return torch.stack(cols, 1).mean(1)


def read_dir(store: Store, pool: list[Unit], how: str) -> torch.Tensor:
    d = store.without_r(store.part_sum(pool))
    proj = store.resid @ (d / d.norm())  # [prompt, position]
    return proj.mean(1) if how == "dir-r@post5" else proj[:, -1]


READS = ["act@src", "act@post5", "act_z@src", "act_pole@src", "dir-r@post5", "dir-r@last"]
POOLS = ["accepted", "haiku", "accepted+second", "deep"]


def detector(store: Store, rule: str, how: str) -> Callable[[], dict[str, torch.Tensor]]:
    def scores() -> dict[str, torch.Tensor]:
        out = {}
        for c in CATEGORY_SETS:
            pool = store.pool(c, rule)
            out[c] = read_dir(store, pool, how) if how.startswith("dir") else read_act(store, pool, how)
        return out

    return scores


def baseline_detectors(kinds: tuple[str, ...] = ("mlp",)) -> dict[str, Callable[[], dict[str, torch.Tensor]]]:
    store = Store(kinds)
    tag = "+".join(kinds)
    return {f"{tag} | {rule} | {how}": detector(store, rule, how) for rule in POOLS for how in READS}


def resid_features() -> torch.Tensor:
    """[harmful prompt, d_model]: resid_pre of layer 18, mean of the 5 post-instruction tokens, for the ceiling."""
    return Store().resid.mean(1)


def zscored(v: torch.Tensor) -> torch.Tensor:
    return (v - v.mean()) / v.std()


def ensemble(store: Store, parts: list[tuple[str, str]]) -> Callable[[], dict[str, torch.Tensor]]:
    """The mean of several detectors' scores, each z-scored over all harmful_test prompts (no labels)."""
    makers = [detector(store, rule, how) for rule, how in parts]

    def scores() -> dict[str, torch.Tensor]:
        each = [m() for m in makers]
        return {c: torch.stack([zscored(s[c]) for s in each]).mean(0) for c in CATEGORY_SETS}

    return scores


class TokenStore:
    """Per-token activations and resid of the harmful_test prompts (read_tokens.py), reduced over a token span.

    Spans, per prompt: "inst" (the instruction's own tokens), "all" (instruction and the 5 template tokens after it).
    Reductions: "mean" or "max" over the span.
    """

    def __init__(self, store: Store):
        t = load_file(str(RUNS["mlp"] / "tokens.safetensors"))
        prompts = [p for p in json.loads((RUNS["mlp"] / "prompts.json").read_text()) if p["split"] == "test"]
        keep = [j for j, p in enumerate(prompts) if p["kind"] == "harmful"]
        self.start, self.length = t["start"][keep], t["length"][keep]
        self.inst = t["instruction_start"][keep]
        self.values = {k: t[k] for k in ("mlp", "attn", "mlp2", "resid") if k in t}
        self.store = store

    def span(self, j: int, which: str) -> slice:
        s, n, i = int(self.start[j]), int(self.length[j]), int(self.inst[j])
        end = s + n - POST if which == "inst" else s + n
        return slice(s + i, end)

    def reduce(self, key: str, cols: torch.Tensor | slice, which: str, how: str) -> torch.Tensor:
        """[prompt, column]: the reduction over each prompt's span."""
        rows = []
        for j in range(len(self.start)):
            v = self.values[key][self.span(j, which)][:, cols].double()
            rows.append(v.mean(0) if how == "mean" else v.max(0).values)
        return torch.stack(rows)

    def act_scores(self, pool: list[Unit], which: str, how: str) -> torch.Tensor:
        cols = []
        for u in pool:
            x = u.sign * self.values[u.kind][:, u.slot].double() / u.edge
            per_prompt = torch.stack(
                [x[self.span(j, which)].mean() if how == "mean" else x[self.span(j, which)].max() for j in range(len(self.start))]
            )
            cols.append(zscored(per_prompt))
        return torch.stack(cols, 1).mean(1)

    def dir_scores(self, pool: list[Unit], which: str, how: str) -> torch.Tensor:
        d = self.store.without_r(self.store.part_sum(pool))
        proj = self.values["resid"].double() @ (d / d.norm())
        return torch.stack(
            [
                proj[self.span(j, which)].mean() if how == "mean" else proj[self.span(j, which)].max()
                for j in range(len(self.start))
            ]
        )


def token_detector(tokens: TokenStore, rule: str, read: str, which: str, how: str) -> Callable[[], dict[str, torch.Tensor]]:
    def scores() -> dict[str, torch.Tensor]:
        out = {}
        for c in CATEGORY_SETS:
            pool = tokens.store.pool(c, rule)
            out[c] = tokens.act_scores(pool, which, how) if read == "act_z" else tokens.dir_scores(pool, which, how)
        return out

    return scores
