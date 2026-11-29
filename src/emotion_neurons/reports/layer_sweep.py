"""Report of a layer sweep: loss change and KL on held-out text, against the first ablated layer k.

- A sweep ablates layers k to the last for several k. Its rows come from one or more `ablation.json` files.
  - e.g. `goodfire-sparsity`: k = 0 and the random control in `ablation_full`, k = 1 to 31 in `ablation_sweep`.
- Series come in two groups, at most two series each:
  - `series`: solid lines, one colour each;
  - `compared`: dashed lines in the same colours, in the same order (e.g. the MLP sweep next to attention writers).
- The KL chart also marks the random control, which exists only for all layers ablated (k = 0).
- A sweep of every layer draws bare lines with an x tick every 4 layers. A sparser sweep adds a dot and a tick per k.
- Rendered by `templates/layer_sweep.html`: hover a chart for the values at a layer, and a table lists every number.
"""

import json
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

from ..ablation import AblationResult
from . import line_chart as lc

FRAME = lc.Frame(width=720, height=280, left=56, right=72, top=16, bottom=40)
TICK_STEPS = (0.025, 0.05, 0.1, 0.125, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 10)
RANDOM_LABEL = "random control, all layers"


class Metric(NamedTuple):
    title: str
    field: str
    with_random: bool
    """Whether the chart marks the random control at k = 0."""

    def of(self, ablation: AblationResult) -> float:
        return getattr(ablation, self.field)


METRICS = [
    Metric("Loss change (nats)", "loss_change", with_random=False),
    Metric("KL per position, held-out text", "kl_per_position", with_random=True),
]


class AblationFile(BaseModel):
    model: str
    ablations: list[AblationResult]


class Sweep(NamedTuple):
    """One series: the band ablation of layers k to the last, in increasing k, and its random control."""

    bands: list[AblationResult]
    random: AblationResult

    @property
    def ks(self) -> list[int]:
        return [a.layers[0] for a in self.bands]

    @property
    def last_layer(self) -> int:
        return self.bands[0].layers[-1]


class LegendEntry(BaseModel):
    name: str
    dashed: bool


class SweepChart(BaseModel):
    chart: lc.LineChart
    hover: str
    """JSON for the hover script: series names, values per k, random controls, the swept k and the last layer."""


class TableRow(BaseModel):
    label: str
    values: list[float]


class LayerSweepReport(BaseModel):
    title: str
    legend: list[LegendEntry]
    charts: list[SweepChart]
    columns: list[str]
    rows: list[TableRow]


def load_ablation_file(run: Path) -> AblationFile:
    return AblationFile.model_validate_json((run / "ablation.json").read_text())


def load_sweep(runs: list[Path]) -> Sweep:
    """The band rows of all `runs` sorted by k, which must start at 0 with no k twice, and the first random control."""
    ablations = [a for run in runs for a in load_ablation_file(run).ablations]
    bands = sorted((a for a in ablations if a.name.startswith("band")), key=lambda a: a.layers[0])
    random = next(a for a in ablations if a.name.startswith("random"))
    sweep = Sweep(bands, random)
    assert sweep.ks[0] == 0, "the sweep has no k = 0"
    assert sweep.ks == sorted(set(sweep.ks)), "a k appears twice"
    assert all(a.layers[-1] == sweep.last_layer for a in bands), "the rows end at different layers"
    return sweep


def axis_top(value: float) -> float:
    """Four gridline steps that cover `value`, with the smallest step that does. e.g. 1.3 gives 4 x 0.5 = 2."""
    return 4 * next(s for s in TICK_STEPS if 4 * s >= value)


def every_layer(ks: list[int], last_layer: int) -> bool:
    return ks == list(range(last_layer + 1))


def metric_chart(metric: Metric, sweeps: dict[str, Sweep]) -> SweepChart:
    first = next(iter(sweeps.values()))
    ks, last = first.ks, first.last_layer
    values = {name: [metric.of(a) for a in s.bands] for name, s in sweeps.items()}
    randoms = {name: metric.of(s.random) for name, s in sweeps.items()} if metric.with_random else {}
    top = axis_top(max([max(v) for v in values.values()] + list(randoms.values())))
    scale = lc.Scale(frame=FRAME, last_layer=last, axis=lc.YAxis(bottom=0, top=top, step=top / 4))
    dense = every_layer(ks, last)
    lines = [
        lc.line(scale, f"line s{i}", list(zip(ks, v)), dot_css=None if dense else f"dot s{i}", dot_radius=2.5)
        for i, v in enumerate(values.values(), start=1)
    ]
    markers = [
        lc.Marker(css=f"marker s{i}", at=lc.point(scale, 0, v), radius=4.5) for i, v in enumerate(randoms.values(), start=1)
    ]
    marker_label = lc.Label(x=scale.x(0) + 10, y=scale.y(max(randoms.values())) + 4, text=RANDOM_LABEL) if randoms else None
    chart = lc.LineChart(
        title=metric.title,
        frame=FRAME,
        axis_title=f"first ablated layer (layers k to {last} ablated)",
        y_ticks=lc.y_ticks(scale),
        x_ticks=lc.x_ticks(scale, list(range(0, last + 1, 4)) if dense else ks),
        lines=lines,
        labels=lc.end_labels(scale, list(values), [(ks[-1], v[-1]) for v in values.values()]),
        markers=markers,
        marker_label=marker_label,
    )
    hover = {"names": list(values), "values": list(values.values()), "random": list(randoms.values()), "ks": ks, "last": last}
    return SweepChart(chart=chart, hover=json.dumps(hover))


def table_cells(by_series: dict[str, AblationResult]) -> list[float]:
    """One cell per metric and series, metrics first."""
    return [metric.of(a) for metric in METRICS for a in by_series.values()]


def table_rows(sweeps: dict[str, Sweep]) -> list[TableRow]:
    first = next(iter(sweeps.values()))
    rows = [
        TableRow(label=str(k), values=table_cells({n: s.bands[i] for n, s in sweeps.items()})) for i, k in enumerate(first.ks)
    ]
    return rows + [TableRow(label=RANDOM_LABEL, values=table_cells({n: s.random for n, s in sweeps.items()}))]


def build_layer_sweep_report(
    title: str, series: dict[str, list[Path]], compared: dict[str, list[Path]] | None = None
) -> LayerSweepReport:
    """`series` and `compared` map a series name to the run folders that hold its rows."""
    compared = compared or {}
    assert len(series) <= 2, "the stylesheet colours two series"
    assert len(compared) in (0, len(series)), "compared series pair up with the solid ones"
    sweeps = {name: load_sweep(runs) for name, runs in (series | compared).items()}
    first = next(iter(sweeps.values()))
    assert all(s.ks == first.ks for s in sweeps.values()), "the series have different k"
    return LayerSweepReport(
        title=title,
        legend=[LegendEntry(name=name, dashed=name in compared) for name in sweeps],
        charts=[metric_chart(metric, sweeps) for metric in METRICS],
        columns=[f"{name}: {metric.title}" for metric in METRICS for name in sweeps],
        rows=table_rows(sweeps),
    )
