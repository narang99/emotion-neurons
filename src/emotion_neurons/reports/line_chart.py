"""Pixel geometry of a line chart against the first ablated layer k, for a template to draw.

- A report builder decides what to plot: series of (k, value), markers, reference lines.
- This module only turns those values into pixel positions and tick labels.
- `templates/line_chart.html` draws the result, so no markup is built in Python.

Example: a 720 x 280 chart with margins left 56, right 72, top 16, bottom 40.
- The plot area is 592 px wide and 224 px high.
- With layers 0 to 31, layer k sits at x = 56 + k * 592 / 31, so k = 31 is at x = 648.
- With a y axis from 0 to 2, the value 0.5 sits at y = 16 + (1 - 0.5 / 2) * 224 = 184.
"""

from pydantic import BaseModel

Points = list[tuple[int, float]]
"""(first ablated layer k, value), in increasing k."""


class Frame(BaseModel):
    """The SVG size, the margins around the plot area, and where tick labels sit."""

    width: int
    height: int
    left: int
    right: int
    top: int
    bottom: int
    y_label_gap: int = 8
    """Space between a y tick label's right end and the plot area."""
    x_label_drop: int = 18
    """Distance from the plot area's bottom to an x tick label's baseline."""

    @property
    def plot_right(self) -> int:
        return self.width - self.right

    @property
    def plot_bottom(self) -> int:
        return self.height - self.bottom

    @property
    def plot_width(self) -> int:
        return self.width - self.left - self.right

    @property
    def plot_height(self) -> int:
        return self.height - self.top - self.bottom


class YAxis(BaseModel):
    """A value range with evenly spaced gridlines from `bottom` to `top`."""

    bottom: float
    top: float
    step: float

    @property
    def ticks(self) -> list[float]:
        steps = round((self.top - self.bottom) / self.step)
        return [self.bottom + i * self.step for i in range(steps + 1)]


class Scale(BaseModel):
    """Maps a layer k to x and a value to y, inside the plot area."""

    frame: Frame
    last_layer: int
    axis: YAxis

    def x(self, k: float) -> float:
        return self.frame.left + k * self.frame.plot_width / self.last_layer

    def y(self, value: float) -> float:
        span = self.axis.top - self.axis.bottom
        return self.frame.top + (self.axis.top - value) / span * self.frame.plot_height


class Point(BaseModel):
    x: float
    y: float


class YTick(BaseModel):
    y: float
    label: str
    zero: bool


class XTick(BaseModel):
    x: float
    label: str


class Line(BaseModel):
    """A polyline, with an optional dot at each point. `css` holds the classes that set colour and dashing."""

    css: str
    points: list[Point]
    dot_css: str | None
    dot_radius: float


class Marker(BaseModel):
    """A hollow circle, such as the random control at k = 0."""

    css: str
    at: Point
    radius: float


class Label(BaseModel):
    """Text that names a line or a marker. `y` is the baseline."""

    x: float
    y: float
    text: str


class Reference(BaseModel):
    """A horizontal line across the plot area, labelled in the right margin."""

    y: float
    label_y: float
    text: str


class LineChart(BaseModel):
    title: str
    frame: Frame
    axis_title: str
    y_ticks: list[YTick]
    x_ticks: list[XTick]
    references: list[Reference] = []
    lines: list[Line]
    labels: list[Label] = []
    markers: list[Marker] = []
    marker_label: Label | None = None

    @property
    def axis_title_x(self) -> float:
        return (self.frame.left + self.frame.plot_right) / 2


def dodged(ys: list[float], gap: float = 12) -> list[float]:
    """Label baselines pushed apart to at least `gap`, so labels of close lines do not overlap.

    Example: [100, 105, 300] becomes [100, 112, 300]. Only the lower label (larger y) moves.
    """
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for before, after in zip(order, order[1:]):
        out[after] = max(out[after], out[before] + gap)
    return out


def y_ticks(scale: Scale, fmt: str = "g", mark_zero: bool = False) -> list[YTick]:
    """One gridline per axis tick. `fmt` formats the label: "g" gives 0.5, "+g" gives +0.5.

    `mark_zero` flags the gridline at zero, for an axis that spans negative and positive values.
    """
    return [YTick(y=scale.y(v), label=format(v, fmt), zero=mark_zero and abs(v) < 1e-9) for v in scale.axis.ticks]


def x_ticks(scale: Scale, ks: list[int]) -> list[XTick]:
    return [XTick(x=scale.x(k), label=str(k)) for k in ks]


def point(scale: Scale, k: int, value: float) -> Point:
    return Point(x=scale.x(k), y=scale.y(value))


def line(scale: Scale, css: str, points: Points, dot_css: str | None = None, dot_radius: float = 0) -> Line:
    return Line(css=css, points=[point(scale, k, v) for k, v in points], dot_css=dot_css, dot_radius=dot_radius)


def end_labels(scale: Scale, names: list[str], ends: Points) -> list[Label]:
    """A name right of each line's last point, dodged so close lines stay readable."""
    baselines = dodged([scale.y(v) + 4 for _, v in ends])
    return [Label(x=scale.x(k) + 8, y=y, text=name) for name, (k, _), y in zip(names, ends, baselines)]


def references(scale: Scale, lines: dict[str, float]) -> list[Reference]:
    """Each value as a horizontal line, labelled "name value" with three decimals."""
    ys = [scale.y(v) for v in lines.values()]
    label_ys = dodged([y + 4 for y in ys])
    return [Reference(y=y, label_y=ly, text=f"{name} {v:.3f}") for (name, v), y, ly in zip(lines.items(), ys, label_ys)]
