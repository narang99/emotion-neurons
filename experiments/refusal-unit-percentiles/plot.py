"""Two charts for the choice of a pole-depth threshold. CPU, seconds.

    python experiments/refusal-unit-percentiles/plot.py

Reads neurons.json (analyze.py). Writes report.html; `thresholds.png` and `depth_bands.png` are screenshots of it.

1. Neurons that pass a threshold on pole depth, of the merged top 1000 and of 1000 random neurons.
   - The random pass rate is a false-positive rate: how often a neuron that has nothing to do with refusal
     reaches the threshold on the harmful prompts.
   - "harmless < p95" also asks the harmless median to stay out of the pole, so the neuron separates
     harmful from harmless, not just chat prompts from text.
2. Median share of r per neuron, by depth band of the harmful median (merged top 1000).
   - It shows where depth starts to go with importance.

Style and colors as in `refusal-unit-direction/plot.py`. Hover uses SVG <title> on every mark.
"""

import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
WIDTH, HEIGHT = 720, 280
LEFT, RIGHT, TOP, BOTTOM = 56, 190, 16, 44
THRESHOLDS = [80, 90, 95, 97, 99, 99.9]
HARMLESS_MAX = 95
BANDS = [(0, 50), (50, 90), (90, 97), (97, 99), (99, 99.9), (99.9, 100.1)]


def neurons() -> tuple[list[dict], list[dict]]:
    rows = json.loads((HERE / "neurons.json").read_text())
    return [n for n in rows if n["is_merged"]], [n for n in rows if not n["is_merged"]]


def passing(rows: list[dict], threshold: float, harmless_max: float | None = None) -> int:
    return sum(n["pole_depth"] >= threshold and (harmless_max is None or n["harmless_depth"] < harmless_max) for n in rows)


def threshold_series(top: list[dict], rand: list[dict]) -> dict[str, list[int]]:
    return {
        "merged top 1000": [passing(top, t) for t in THRESHOLDS],
        f"merged top 1000, harmless < p{HARMLESS_MAX}": [passing(top, t, HARMLESS_MAX) for t in THRESHOLDS],
        "random 1000": [passing(rand, t) for t in THRESHOLDS],
    }


def band_label(lo: float, hi: float) -> str:
    return f"p{lo:g}-p{min(hi, 100):g}"


def in_band(n: dict, lo: float, hi: float) -> bool:
    return lo <= n["pole_depth"] < hi


def band_rows(top: list[dict]) -> list[tuple[str, int, float, float]]:
    """(band, n, median share of r, summed share of r) per depth band."""
    out = []
    for lo, hi in BANDS:
        shares = [n["share_of_r"] for n in top if in_band(n, lo, hi)]
        out.append((band_label(lo, hi), len(shares), statistics.median(shares), sum(shares)))
    return out


class Slots:
    """An ordinal x axis: one evenly spaced slot per category."""

    def __init__(self, n: int):
        self.n = n

    def x(self, i: int) -> float:
        return LEFT + (i + 0.5) / self.n * (WIDTH - LEFT - RIGHT)


def y_of(v: float, y_max: float) -> float:
    return TOP + (y_max - v) / y_max * (HEIGHT - TOP - BOTTOM)


def y_grid(ticks: list[float], y_max: float, fmt) -> str:
    return "".join(
        f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y_of(v, y_max):.1f}" y2="{y_of(v, y_max):.1f}"/>'
        f'<text class="tick" x="{LEFT - 8}" y="{y_of(v, y_max) + 4:.1f}" text-anchor="end">{fmt(v)}</text>'
        for v in ticks
    )


def x_labels(slots: Slots, labels: list[str]) -> str:
    return "".join(
        f'<text class="tick" x="{slots.x(i):.1f}" y="{HEIGHT - BOTTOM + 18}" text-anchor="middle">{lab}</text>'
        for i, lab in enumerate(labels)
    )


VALUE_DY = {1: -9, 2: 17, 3: -9}  # series 2 labels its points from below, so the two top lines do not collide
NAME_DY = {1: -6, 2: 12, 3: 4}


def value_label(x: float, y: float, i: int, value: int, last: bool) -> str:
    """At the last slot the lower two lines bunch up, so their values go to the left of the point."""
    if last and i > 1:
        return f'<text class="value" x="{x - 9:.1f}" y="{y + 4:.1f}" text-anchor="end">{value}</text>'
    return f'<text class="value" x="{x:.1f}" y="{y + VALUE_DY[i]:.1f}" text-anchor="middle">{value}</text>'


def line_series(slots: Slots, i: int, name: str, values: list[int], y_max: float) -> str:
    pts = [(slots.x(j), y_of(v, y_max)) for j, v in enumerate(values)]
    line = f'<polyline class="line s{i}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'
    dots = "".join(
        f'<circle class="dot d{i}" cx="{x:.1f}" cy="{y:.1f}" r="4"><title>{name}, p{THRESHOLDS[j]:g}: {values[j]}</title></circle>'
        + value_label(x, y, i, values[j], last=j == len(pts) - 1)
        for j, (x, y) in enumerate(pts)
    )
    end_x, end_y = pts[-1]
    return line + dots + f'<text class="direct" x="{end_x + 12:.1f}" y="{end_y + NAME_DY[i]:.1f}">{name}</text>'


def svg(title: str, body: str, x_axis: str) -> str:
    return f"""<figure class="chart">
  <figcaption>{title}</figcaption>
  <svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title}">
    {body}
    <text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 6}" text-anchor="middle">{x_axis}</text>
  </svg>
</figure>"""


def threshold_chart(series: dict[str, list[int]]) -> str:
    slots, y_max = Slots(len(THRESHOLDS)), 800
    body = y_grid([0, 200, 400, 600, 800], y_max, lambda v: f"{v:.0f}")
    body += x_labels(slots, [f"p{t:g}" for t in THRESHOLDS])
    body += "".join(line_series(slots, i, name, vals, y_max) for i, (name, vals) in enumerate(series.items(), 1))
    return svg(
        "Neurons (of 1000) whose median harmful activation is at or beyond the threshold, in their own pole",
        body,
        "threshold on pole depth (percentile of the neuron's own general-text distribution)",
    )


def band_chart(rows: list[tuple[str, int, float, float]]) -> str:
    slots, y_max = Slots(len(rows)), 0.002
    bar = (WIDTH - LEFT - RIGHT) / len(rows) * 0.6
    body = y_grid([0, 0.0005, 0.001, 0.0015, 0.002], y_max, lambda v: f"{v:.4f}")
    body += x_labels(slots, [r[0] for r in rows])
    for i, (band, n, median, total) in enumerate(rows):
        x, y = slots.x(i) - bar / 2, y_of(median, y_max)
        h = HEIGHT - BOTTOM - y
        body += (
            f'<path class="bar" d="M{x:.1f},{HEIGHT - BOTTOM} v{-(h - 4):.1f} q0,-4 4,-4 h{bar - 8:.1f} q4,0 4,4 v{h - 4:.1f} z">'
            f"<title>{band}: {n} neurons, median share of r {median:.5f}, summed {total:.3f}</title></path>"
            f'<text class="value" x="{slots.x(i):.1f}" y="{y - 6:.1f}" text-anchor="middle">n = {n}</text>'
        )
    return svg(
        "Median share of r per neuron, by depth band of the harmful median (merged top 1000)",
        body,
        "depth band of the median harmful prompt",
    )


def table(series: dict[str, list[int]], rows: list[tuple[str, int, float, float]]) -> str:
    head1 = "<tr><th>threshold</th>" + "".join(f"<th>{n}</th>" for n in series) + "</tr>"
    body1 = "".join(
        f"<tr><td>p{t:g}</td>" + "".join(f"<td>{v[j]}</td>" for v in series.values()) + "</tr>" for j, t in enumerate(THRESHOLDS)
    )
    head2 = "<tr><th>depth band</th><th>neurons</th><th>median share of r</th><th>summed share of r</th></tr>"
    body2 = "".join(f"<tr><td>{b}</td><td>{n}</td><td>{m:.5f}</td><td>{s:.3f}</td></tr>" for b, n, m, s in rows)
    return (
        f'<details><summary>Values as tables</summary><div class="scroll"><table>{head1}{body1}</table>'
        f"<br><table>{head2}{body2}</table></div></details>"
    )


STYLE = """
:root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #8a8984; --rule: #e3e2de; --series-1: #257de0; --series-2: #f47230; --series-3: #8a8984; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface-1: #191919;
  --text-primary: #efefef; --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced;
  --series-2: #e76624; --series-3: #9c9c9c; } }
:root[data-theme="dark"] { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #c3c2b7;
  --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced; --series-2: #e76624; --series-3: #9c9c9c; }
body { margin: 0; background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; }
main { padding: 24px 16px; max-width: 900px; }
h1 { font-size: 18px; margin: 0 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 16px; max-width: 760px; }
.chart { margin: 0 0 28px; }
.chart figcaption { font-weight: 600; margin-bottom: 4px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); stroke-width: 1; }
.tick, .axis { fill: var(--muted); font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.s1 { stroke: var(--series-1); } .s2 { stroke: var(--series-2); } .s3 { stroke: var(--series-3); }
.d1 { fill: var(--series-1); } .d2 { fill: var(--series-2); } .d3 { fill: var(--series-3); }
.dot { stroke: var(--surface-1); stroke-width: 2; }
.bar { fill: var(--series-1); }
.value { font-size: 10px; fill: var(--text-secondary); }
.direct { font-size: 11px; fill: var(--text-secondary); }
details { color: var(--text-secondary); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text-primary); }
th, td { padding: 3px 8px; border-bottom: 1px solid var(--rule); text-align: right; }
th { color: var(--text-secondary); font-weight: 600; }
"""


def main():
    top, rand = neurons()
    series = threshold_series(top, rand)
    rows = band_rows(top)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Refusal pole depth</title><style>{STYLE}</style></head>
<body><main>
<h1>How deep refusal neurons sit in their own pole on harmful prompts</h1>
<p class="sub">Pole depth: the percentile of the median harmful train prompt in the neuron's own distribution over 965k
tokens of general text, flipped to the side its Δā points to. Qwen-1 7B Chat, first 1000 MLP neurons of the merged
post5 refusal order, and 1000 random MLP neurons of layers 0-17.</p>
<div id="thresholds">{threshold_chart(series)}</div>
<div id="bands">{band_chart(rows)}</div>
{table(series, rows)}
</main></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
