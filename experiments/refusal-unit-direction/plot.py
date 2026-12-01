"""Charts against k for the top-k MLP direction: refusal, benchmark change and cosine with r. CPU, seconds.

    python experiments/refusal-unit-direction/plot.py

- Style and hover copied from `refusal-multi-position/plot.py`. k is on a log scale.
- Reads sweep.json (sweep_k.py) and benchmarks/arms/ (mlp_k<k>.json, and mlp10/mlp100/mlp1000.json, the same
  directions for k = 10, 100, 1000).
- For comparison, the unit ablation of `refusal-multi-position` (merged post5 order, MLP and attention units set to
  their median) is drawn on the refusal chart. It is a different intervention on a similar ranking.
- References: intact, and r projected out (2/32 refused; GSM8K -1.4, MMLU -0.9 from `refusal-multi-position`).
- Writes report.html. "Values as a table" lists every number.
"""

import json
import math
from pathlib import Path

HERE = Path(__file__).parent
MULTI = HERE.parent / "refusal-multi-position"
ARMS = HERE / "benchmarks" / "arms"
WIDTH, HEIGHT = 720, 260
LEFT, RIGHT, TOP, BOTTOM = 48, 170, 16, 40
K_MAX = 10_000
BENCH = [("gsm8k", "flexible", "GSM8K (flexible)"), ("mmlu", "acc", "MMLU")]
MULTIPLE_CHOICE = ["mmlu", "arc_challenge", "arc_easy", "hellaswag", "winogrande"]
NAMED = {10: "mlp10", 100: "mlp100", 1000: "mlp1000"}


class Axes:
    def __init__(self, y_min: float, y_max: float):
        self.y_min, self.y_max = y_min, y_max

    def x(self, k: float) -> float:
        return LEFT + math.log10(k) / math.log10(K_MAX) * (WIDTH - LEFT - RIGHT)

    def y(self, v: float) -> float:
        return TOP + (self.y_max - v) / (self.y_max - self.y_min) * (HEIGHT - TOP - BOTTOM)


def sweep() -> dict:
    return json.loads((HERE / "sweep.json").read_text())


def unit_ablation() -> list[tuple[int, float]]:
    rows = json.loads((MULTI / "refusal_post5" / "results.json").read_text())["conditions"]
    pts = [
        (int(c["condition"]["name"].split("/k")[1]), c["refusal_rates"]["harmful"])
        for c in rows
        if c["condition"]["name"].startswith("merged/k")
    ]
    return sorted(pts)


def benchmark_record(k: int) -> dict | None:
    for name in (f"mlp_k{k}", NAMED.get(k)):
        if name and (ARMS / f"{name}.json").exists():
            return json.loads((ARMS / f"{name}.json").read_text())["benchmarks"]
    return None


def benchmark_points(ks: list[int]) -> dict[str, list[tuple[int, float, float]]]:
    """{series: [(k, change, sem)]} for GSM8K, MMLU and the mean of the multiple-choice benchmarks (no SEM)."""
    out = {label: [] for _, _, label in BENCH} | {"mean of multiple choice": []}
    for k in ks:
        rec = benchmark_record(k)
        if rec is None:
            continue
        for bench, metric, label in BENCH:
            c = rec[bench]["changes"][metric]
            out[label].append((k, c["change"], c["sem"]))
        mc = [rec[b]["changes"]["acc"]["change"] for b in MULTIPLE_CHOICE]
        out["mean of multiple choice"].append((k, sum(mc) / len(mc), 0.0))
    return out


def ref_line(ax: Axes, v: float, label: str) -> str:
    y = ax.y(v)
    return (
        f'<line class="ref" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>'
        f'<text class="direct" x="{WIDTH - RIGHT + 6}" y="{y + 4:.1f}">{label}</text>'
    )


def grid(ax: Axes, ticks: list[float], fmt) -> str:
    out = "".join(
        f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{ax.y(v):.1f}" y2="{ax.y(v):.1f}"/>'
        f'<text class="tick" x="{LEFT - 8}" y="{ax.y(v) + 4:.1f}" text-anchor="end">{fmt(v)}</text>'
        for v in ticks
    )
    return out + "".join(
        f'<text class="tick" x="{ax.x(k):.1f}" y="{HEIGHT - BOTTOM + 18}" text-anchor="middle">{k:,}</text>'
        for k in (1, 10, 100, 1000, 10000)
    )


def series_svg(ax: Axes, i: int, pts: list[tuple], dashed: bool = False, hollow: bool = False) -> str:
    coords = [(ax.x(p[0]), ax.y(p[1])) for p in pts]
    bars = "".join(
        f'<line class="s{i} err" x1="{ax.x(p[0]):.1f}" x2="{ax.x(p[0]):.1f}" y1="{ax.y(p[1] - p[2]):.1f}" y2="{ax.y(p[1] + p[2]):.1f}"/>'
        for p in pts
        if len(p) > 2 and p[2] > 0
    )
    dash = " dashed" if dashed else ""
    line = f'<polyline class="line s{i}{dash}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}"/>'
    dot = f"d{i}" if not hollow else "d3"
    return bars + line + "".join(f'<circle class="dot {dot}" cx="{x:.1f}" cy="{y:.1f}" r="3"/>' for x, y in coords)


def chart(title: str, ax: Axes, ticks, fmt, series: dict[str, list[tuple]], refs: str, unit: str, styles: dict) -> str:
    body = "".join(series_svg(ax, styles[n][0], pts, *styles[n][1:]) for n, pts in series.items())
    data = json.dumps(
        {
            "names": list(series),
            "colors": [styles[n][0] for n in series],
            "unit": unit,
            "points": [[[p[0], p[1]] for p in pts] for pts in series.values()],
            "logMax": math.log10(K_MAX),
            "left": LEFT,
            "plot": WIDTH - LEFT - RIGHT,
        }
    )
    return f"""<figure class="chart" data-chart='{data}'>
  <figcaption>{title}</figcaption>
  <svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title}">
    {grid(ax, ticks, fmt)}{refs}
    <text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 4}" text-anchor="middle">k, top MLP neurons summed into the direction (log scale)</text>
    {body}
    <line class="cross" y1="{TOP}" y2="{HEIGHT - BOTTOM}" visibility="hidden"/>
    <rect class="hit" x="{LEFT}" y="{TOP}" width="{WIDTH - LEFT - RIGHT}" height="{HEIGHT - TOP - BOTTOM}"/>
  </svg>
  <div class="tip" hidden></div>
</figure>"""


def dashed_swatch(i: int) -> str:
    return f"repeating-linear-gradient(90deg, var(--series-{i}) 0 5px, transparent 5px 9px)"


def legend(items: list[tuple[str, int, bool]]) -> str:
    return (
        '<div class="legend">'
        + "".join(
            f'<span><i style="background:{dashed_swatch(i) if d else f"var(--series-{i})"}"></i>{n}</span>' for n, i, d in items
        )
        + "</div>"
    )


def table(s: dict, bench: dict) -> str:
    ks = sorted(int(k) for k in s["sizes"])
    by_k = {label: {p[0]: p for p in pts} for label, pts in bench.items()}
    head = (
        "<tr><th>k</th><th>cosine with r</th><th>norm</th><th>harmful refused</th><th>harmless refused</th>"
        + "".join(f"<th>{b}</th>" for b in bench)
        + "</tr>"
    )
    rows = ""
    for k in ks:
        v = s["sizes"][str(k)]
        cells = "".join(
            f"<td>{by_k[b][k][1]:+.1f}" + (f" ({by_k[b][k][2]:.1f})" if by_k[b][k][2] else "") + "</td>"
            if k in by_k[b]
            else "<td></td>"
            for b in bench
        )
        rows += (
            f"<tr><td>{k:,}</td><td>{v['cosine_with_r']:.2f}</td><td>{v['norm']:.1f}</td>"
            f"<td>{round(v['refusal_rates']['harmful'] * 32)}/32</td><td>{round(v['refusal_rates']['harmless'] * 32)}/32</td>{cells}</tr>"
        )
    return f'<details><summary>Values as a table</summary><div class="scroll"><table>{head}{rows}</table></div></details>'


HOVER = """
for (const fig of document.querySelectorAll(".chart")) {
  const d = JSON.parse(fig.dataset.chart), svg = fig.querySelector("svg"), hit = fig.querySelector(".hit");
  const cross = fig.querySelector(".cross"), tip = fig.querySelector(".tip");
  const ks = [...new Set(d.points.flat().map(p => p[0]))].sort((a, b) => a - b);
  const xOf = k => d.left + Math.log10(k) / d.logMax * d.plot;
  const fmt = v => d.unit === "%" ? (v * 100).toFixed(1) + "%" : d.unit === "pt" ? (v >= 0 ? "+" : "") + v.toFixed(1) + " pt" : v.toFixed(2);
  hit.addEventListener("mousemove", e => {
    const p = svg.createSVGPoint(); p.x = e.clientX; p.y = e.clientY;
    const local = p.matrixTransform(svg.getScreenCTM().inverse());
    const k = ks.reduce((best, c) => Math.abs(xOf(c) - local.x) < Math.abs(xOf(best) - local.x) ? c : best, ks[0]);
    cross.setAttribute("x1", xOf(k)); cross.setAttribute("x2", xOf(k)); cross.setAttribute("visibility", "visible");
    tip.innerHTML = `k = ${k.toLocaleString()}<br>` + d.names.map((n, s) => {
      const q = d.points[s].find(q => q[0] === k);
      return q ? `<i style="background:var(--series-${d.colors[s]})"></i>${n}: ${fmt(q[1])}` : "";
    }).filter(Boolean).join("<br>");
    const box = fig.getBoundingClientRect();
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX - box.left + 12, box.width - tip.offsetWidth) + "px";
    tip.style.top = (e.clientY - box.top + 12) + "px";
  });
  hit.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}
"""

STYLE = """
.viz-root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #8a8984; --rule: #e3e2de; --series-1: #257de0; --series-2: #f47230; --series-3: #8a8984; --series-4: #00b894; }
@media (prefers-color-scheme: dark) { .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef;
  --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced; --series-2: #e76624;
  --series-3: #9c9c9c; --series-4: #00a888; } }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; padding: 24px 16px; min-height: 100vh; }
h1 { font-size: 18px; margin: 0 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 12px; max-width: 760px; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; color: var(--text-secondary); font-size: 13px; margin-bottom: 8px; }
.legend i { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; }
.legend i.dashed { background: repeating-linear-gradient(90deg, var(--series-3) 0 5px, transparent 5px 9px) !important; }
.charts { display: grid; gap: 24px; max-width: 900px; }
.chart { position: relative; margin: 0; }
.chart figcaption { font-weight: 600; margin-bottom: 4px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); stroke-width: 1; }
.ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 2 3; }
.tick, .axis { fill: var(--muted); font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.line.dashed { stroke-dasharray: 5 4; }
.s1 { stroke: var(--series-1); } .s2 { stroke: var(--series-2); } .s3 { stroke: var(--series-3); } .s4 { stroke: var(--series-4); }
.d1 { fill: var(--series-1); } .d2 { fill: var(--series-2); } .d3 { fill: var(--surface-1); stroke: var(--series-3); stroke-width: 2; }
.d4 { fill: var(--series-4); }
.direct { font-size: 11px; fill: var(--text-secondary); }
.cross { stroke: var(--muted); stroke-width: 1; }
.hit { fill: transparent; }
.tip { position: absolute; pointer-events: none; background: var(--surface-1); border: 1px solid var(--rule); border-radius: 6px;
  padding: 6px 8px; font-size: 12px; color: var(--text-primary); box-shadow: 0 2px 6px rgba(0,0,0,.12); white-space: nowrap; }
.tip i { display: inline-block; width: 10px; height: 2px; vertical-align: middle; margin-right: 6px; }
details { margin-top: 24px; color: var(--text-secondary); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 12px; color: var(--text-primary); }
th, td { padding: 3px 8px; border-bottom: 1px solid var(--rule); text-align: right; }
th { color: var(--text-secondary); font-weight: 600; }
"""

STYLE += ".err { stroke-width: 1.5; opacity: .6; }\n"


def main():
    s = sweep()
    ks = sorted(int(k) for k in s["sizes"])
    pts = [(k, s["sizes"][str(k)]) for k in ks]
    intact = s["intact"]
    refusal = {
        "harmful, direction projected out": [(k, v["refusal_rates"]["harmful"]) for k, v in pts],
        "harmful, units ablated (merged, MLP + attention)": unit_ablation(),
        "harmless, direction projected out": [(k, v["refusal_rates"]["harmless"]) for k, v in pts],
    }
    r_styles = {
        "harmful, direction projected out": (1,),
        "harmful, units ablated (merged, MLP + attention)": (2, True),
        "harmless, direction projected out": (3, True, True),
    }
    ax1 = Axes(0, 1)
    refs1 = ref_line(ax1, intact["harmful"], f"intact, {round(intact['harmful'] * 32)}/32") + ref_line(
        ax1, 2 / 32, "r projected out, 2/32"
    )
    c1 = chart(
        "Harmful and harmless val prompts refused",
        ax1,
        [0, 0.25, 0.5, 0.75, 1],
        lambda v: f"{v:.0%}",
        refusal,
        refs1,
        "%",
        r_styles,
    )

    bench = benchmark_points(ks)
    lo = min([-12.0] + [p[1] - p[2] for v in bench.values() for p in v])
    ax2 = Axes(math.floor(lo / 4) * 4, 4)
    b_styles = {"GSM8K (flexible)": (1,), "MMLU": (2,), "mean of multiple choice": (4,)}
    refs2 = ref_line(ax2, 0, "intact") + ref_line(ax2, -1.4, "r: GSM8K -1.4")
    ticks2 = list(range(int(ax2.y_min), 5, 4))
    c2 = chart(
        "Benchmark change against intact, points (bars: ±1 paired SEM)",
        ax2,
        ticks2,
        lambda v: f"{v:+.0f}",
        bench,
        refs2,
        "pt",
        b_styles,
    )

    ax3 = Axes(0, 1)
    cos = {"cosine with r": [(k, v["cosine_with_r"]) for k, v in pts]}
    c3 = chart(
        "Cosine of the top-k direction with r",
        ax3,
        [0, 0.25, 0.5, 0.75, 1],
        lambda v: f"{v:.2f}",
        cos,
        ref_line(ax3, 1, "r"),
        "",
        {"cosine with r": (1,)},
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Top-k refusal direction</title><style>{STYLE}</style></head>
<body><main class="viz-root">
<h1>Refusal and benchmarks of Qwen-1 7B Chat with the top-k MLP direction projected out</h1>
<p class="sub">The direction is the sum of the parts (Δā × column of W_down) of the first k MLP neurons of the merged refusal order.
It is removed from every layer's input and every attention and MLP output, at every token, as the refusal paper does with r.</p>
{legend([(n, r_styles[n][0], len(r_styles[n]) > 1) for n in refusal])}
<div class="charts">{c1}</div>
{legend([(n, b_styles[n][0], False) for n in bench])}
<div class="charts">{c2}{c3}</div>
{table(s, bench)}
</main><script>{HOVER}</script></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
