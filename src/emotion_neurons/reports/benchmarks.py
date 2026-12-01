"""Report of a benchmark run under band ablation: the change in accuracy against the first ablated layer k.

- Reads a run folder of `benchmarks.records`: `intact.json` and `arms/*.json`.
- One chart per benchmark and band, with one line per part (MLP neurons, attention writers, both).
  - Hollow markers at k = 0: the random control of each part.
- Metrics: `acc` for multiple choice (as Goodfire's Table 1), `flexible` for GSM8K (Qwen-1 Chat often omits `####`).
- Rendered by `templates/benchmarks.html`, with every value and its ±1.96 SEM in a table.
"""

from pathlib import Path

from pydantic import BaseModel

from ..benchmarks.records import ArmRecord, from_bits
from ..benchmarks.stats import Change
from ..sweep import SweepPart
from . import line_chart as lc

FRAME = lc.Frame(width=420, height=240, left=48, right=16, top=14, bottom=36, y_label_gap=6, x_label_drop=16)
PARTS: list[SweepPart] = ["mlp", "attn", "both"]
PART_LABEL = {"mlp": "MLP neurons", "attn": "attention writers", "both": "both"}
METRIC = {"gsm8k": "flexible"}
STEPS = (1, 2, 5, 10, 20, 25, 50)

Band = tuple[str, str]


class BandSection(BaseModel):
    title: str
    charts: list[lc.LineChart]


class TableRow(BaseModel):
    name: str
    changes: list[Change]


class BenchmarksReport(BaseModel):
    title: str
    run: str
    last_layer: int
    part_labels: list[str]
    sections: list[BandSection]
    columns: list[str]
    intact: list[float]
    rows: list[TableRow]


def load_run(run: Path) -> tuple[ArmRecord, list[ArmRecord]]:
    """The intact record, and the arms in file name order."""
    intact = ArmRecord.model_validate_json((run / "intact.json").read_text())
    arms = [ArmRecord.model_validate_json(p.read_text()) for p in sorted((run / "arms").glob("*.json"))]
    return intact, arms


def metric(bench: str) -> str:
    return METRIC.get(bench, "acc")


def intact_accuracy(intact: ArmRecord, bench: str) -> float:
    """Percent of items correct."""
    bits = from_bits(intact.benchmarks[bench].items[metric(bench)])
    return 100 * sum(bits) / len(bits)


def change(arm: ArmRecord, bench: str) -> Change:
    return arm.benchmarks[bench].changes[metric(bench)]


def select(arms: list[ArmRecord], part: str, band: Band, kind: str) -> list[ArmRecord]:
    """The arms of one part, band and kind, in increasing k."""
    rows = [a for a in arms if a.arm.part == part and a.arm.band == band and a.arm.kind == kind]
    return sorted(rows, key=lambda a: a.arm.start)


def nice_range(values: list[float]) -> lc.YAxis:
    """A range that covers the values and zero, rounded out to a step with at most six steps, split in four gridlines.

    Example: changes from -7.3 to +1.2 take the step 2 and the range -8 to +2, with gridlines every 2.5.
    """
    low, high = min(values + [0.0]), max(values + [0.0])
    step = next(s for s in STEPS if (high - low) / s <= 6)
    bottom, top = step * (low // step), step * -(-high // step)
    return lc.YAxis(bottom=bottom, top=top, step=(top - bottom) / 4)


def bench_chart(title: str, last_layer: int, series: dict[str, lc.Points], random: dict[str, float]) -> lc.LineChart:
    """`series` and `random` are keyed by part. Each part keeps its colour across charts."""
    values = [v for points in series.values() for _, v in points] + list(random.values())
    scale = lc.Scale(frame=FRAME, last_layer=last_layer, axis=nice_range(values))
    colour = {p: PARTS.index(p) + 1 for p in PARTS}
    return lc.LineChart(
        title=title,
        frame=FRAME,
        axis_title="first ablated layer k",
        y_ticks=lc.y_ticks(scale, fmt="+g", mark_zero=True),
        x_ticks=lc.x_ticks(scale, sorted({k for points in series.values() for k, _ in points})),
        lines=[lc.line(scale, f"line s{colour[p]}", pts, dot_css=f"dot f{colour[p]}", dot_radius=3) for p, pts in series.items()],
        markers=[lc.Marker(css=f"marker s{colour[p]}", at=lc.point(scale, 0, v), radius=5) for p, v in random.items()],
    )


def band_chart(intact: ArmRecord, arms: list[ArmRecord], band: Band, bench: str, last_layer: int) -> lc.LineChart:
    series = {
        p: [(a.arm.start, change(a, bench).change) for a in select(arms, p, band, "band")]
        for p in PARTS
        if select(arms, p, band, "band")
    }
    random = {p: change(r[0], bench).change for p in PARTS if (r := select(arms, p, band, "random"))}
    title = f"{bench} ({metric(bench)}), intact {intact_accuracy(intact, bench):.1f}"
    return bench_chart(title, last_layer, series, random)


def build_benchmarks_report(run: Path) -> BenchmarksReport:
    intact, arms = load_run(run)
    benches = list(intact.benchmarks)
    last = max(a.arm.layers[-1] for a in arms)
    bands = sorted({a.arm.band for a in arms}, key=lambda b: b[0], reverse=True)
    sections = [
        BandSection(title=f"Band {low} / {high}", charts=[band_chart(intact, arms, (low, high), b, last) for b in benches])
        for low, high in bands
    ]
    return BenchmarksReport(
        title="Benchmarks under band ablation",
        run=run.name,
        last_layer=last,
        part_labels=[PART_LABEL[p] for p in PARTS],
        sections=sections,
        columns=[f"{b} ({metric(b)})" for b in benches],
        intact=[intact_accuracy(intact, b) for b in benches],
        rows=[TableRow(name=a.name, changes=[change(a, b) for b in benches]) for a in arms],
    )
