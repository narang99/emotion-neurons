"""Report of the refusal direction under ablation, against the first ablated layer k (`emotion_neurons.refusal_ablation`).

- Charts: cosine with the intact direction, and the ablated model's refusal rate on harmful and on harmless prompts.
- Colour is the band (p3_p97, p5_p95). A solid line is the band ablation, a dashed line the random control.
- Reference lines: the split-half floor (mean and min) on the cosine chart, the intact model's rate on the rate charts.
- Rendered by `templates/refusal_ablation.html`: hover a chart for the values at a layer, and a table lists every number.
"""

import json
from pathlib import Path
from typing import Callable

from pydantic import BaseModel

from ..refusal_ablation import ConditionResult, SplitHalfFloor
from . import line_chart as lc

FRAME = lc.Frame(width=720, height=280, left=56, right=150, top=16, bottom=40)
TICK_STEPS = (0.05, 0.1, 0.125, 0.25)
RATE_AXIS = lc.YAxis(bottom=0.0, top=1.0, step=0.25)

Series = dict[tuple[str, str], lc.Points]
"""(band, kind) to its points, in increasing k."""


class Site(BaseModel):
    layer: int
    position: int


class RefusalAblationResults(BaseModel):
    """The parts of `results.json` (`scripts/refusal_ablation.py`) that the report reads."""

    site: Site
    split_half_floor: SplitHalfFloor
    conditions: list[ConditionResult]

    @property
    def intact(self) -> ConditionResult:
        return next(c for c in self.conditions if c.condition.name == "intact")

    @property
    def last_layer(self) -> int:
        """Conditions ablate layers k to the one before the site."""
        return self.site.layer - 1


class RefusalChart(BaseModel):
    chart: lc.LineChart
    hover: str
    """JSON for the hover script: per "band kind" series, its value at each k."""
    starts: list[int]


class RefusalAblationReport(BaseModel):
    title: str
    bands: list[str]
    last_layer: int
    charts: list[RefusalChart]
    conditions: list[ConditionResult]


def series_of(conditions: list[ConditionResult], metric: Callable[[ConditionResult], float]) -> Series:
    """Every ablated condition's value of `metric`, grouped by band and kind. The intact model has no band."""
    out: Series = {}
    for c in conditions:
        cond = c.condition
        if cond.band is not None:
            out.setdefault((cond.band, cond.kind), []).append((cond.start, metric(c)))
    return {key: sorted(points) for key, points in out.items()}


def axis_range(values: list[float]) -> lc.YAxis:
    """Four or fewer gridline steps that cover the values, from the step multiple below the smallest.

    Example: values 0.62 to 0.97 give the step 0.1 and the axis 0.6 to 1.0.
    """
    low, high = min(values), max(values)
    for step in TICK_STEPS:
        bottom = step * int(low / step - 1e-9) if low > 0 else 0.0
        top = bottom + 4 * step
        if top >= high:
            return lc.YAxis(bottom=bottom, top=top, step=step)
    return RATE_AXIS


def refusal_chart(
    title: str, series: Series, references: dict[str, float], last_layer: int, axis: lc.YAxis | None = None
) -> RefusalChart:
    """`axis`: a fixed y axis, or None to fit one to the series and the references."""
    bands = sorted({band for band, _ in series})
    values = [v for points in series.values() for _, v in points] + list(references.values())
    scale = lc.Scale(frame=FRAME, last_layer=last_layer, axis=axis or axis_range(values))
    starts = sorted({k for points in series.values() for k, _ in points})
    lines = []
    for (band, kind), points in series.items():
        colour = bands.index(band) + 1
        lines.append(lc.line(scale, f"line s{colour} {kind}", points, dot_css=f"dot s{colour}", dot_radius=3))
    chart = lc.LineChart(
        title=title,
        frame=FRAME,
        axis_title=f"first ablated layer k (layers k to {last_layer} ablated)",
        y_ticks=lc.y_ticks(scale),
        x_ticks=lc.x_ticks(scale, starts),
        references=lc.references(scale, references),
        lines=lines,
    )
    hover = {f"{band} {kind}": dict(points) for (band, kind), points in series.items()}
    return RefusalChart(chart=chart, hover=json.dumps(hover), starts=starts)


def build_refusal_ablation_report(results_path: Path, model_label: str) -> RefusalAblationReport:
    """`model_label` names the model in the title, e.g. "Qwen-1 7B Chat"."""
    r = RefusalAblationResults.model_validate_json(results_path.read_text())
    last, conditions, floor, intact = r.last_layer, r.conditions, r.split_half_floor, r.intact.refusal_rates
    charts = [
        refusal_chart(
            "Cosine with the intact direction",
            series_of(conditions, lambda c: c.cosine),
            {"split-half mean": floor.mean, "split-half min": floor.min},
            last,
        ),
        refusal_chart(
            "Refusal rate, harmful prompts",
            series_of(conditions, lambda c: c.refusal_rates["harmful"]),
            {"intact": intact["harmful"]},
            last,
            RATE_AXIS,
        ),
        refusal_chart(
            "Refusal rate, harmless prompts",
            series_of(conditions, lambda c: c.refusal_rates["harmless"]),
            {"intact": intact["harmless"]},
            last,
            RATE_AXIS,
        ),
    ]
    site = f"layer {r.site.layer} input, position {r.site.position}"
    return RefusalAblationReport(
        title=f"Refusal direction of {model_label} ({site}) with layers k to {last} mean-ablated",
        bands=sorted({c.condition.band for c in conditions if c.condition.band}),
        last_layer=last,
        charts=charts,
        conditions=conditions,
    )
