"""Per-category charts against k: zero-shot detection AUROC, and refusal with the category direction removed. CPU.

    python experiments/refusal-unit-categories/plot.py

- Reads detection.json (detect.py) and refusal/*.json (category_directions.py). Writes refusal.json (rates per
  category per arm) and report.html; `detection.png` and `refusal.png` are screenshots of it.
- One panel per category, k on a log scale, as small multiples with a shared y axis.
- Detection panel: AUROC of the category's prompts against the other harmful categories.
  Reference lines: r, and the supervised ceiling (difference of means, fit on half the prompts).
- Refusal panel: share refused within the category, and within all the other harmful categories, with the
  category's own direction projected out. The random set (refusal neurons of any category) is the control.
  Reference line: intact. The gap between the "in category" and "other categories" lines is the selectivity.
- Hover: SVG <title> on every point.
"""

import json
import math
from pathlib import Path

from sets import CATEGORY_SETS
from taxonomy import CATEGORIES, RAW_TO_CATEGORY

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
WIDTH, HEIGHT = 300, 230
LEFT, RIGHT, TOP, BOTTOM = 40, 12, 12, 40
K_MAX = 140
DETECTION_SERIES = {
    "own direction, r removed": (1, False),
    "own activations": (2, False),
    "own direction": (1, True),
    "random activations": (3, True),
}
REFUSAL_SERIES = {"in category": (1, False), "other categories": (2, False), "random set, in category": (3, True)}


def x_of(k: float) -> float:
    return LEFT + math.log10(k) / math.log10(K_MAX) * (WIDTH - LEFT - RIGHT)


def y_of(v: float, lo: float, hi: float) -> float:
    return TOP + (hi - v) / (hi - lo) * (HEIGHT - TOP - BOTTOM)


def frame(lo: float, hi: float, ticks: list[float], fmt) -> str:
    out = "".join(
        f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y_of(v, lo, hi):.1f}" y2="{y_of(v, lo, hi):.1f}"/>'
        f'<text class="tick" x="{LEFT - 6}" y="{y_of(v, lo, hi) + 4:.1f}" text-anchor="end">{fmt(v)}</text>'
        for v in ticks
    )
    out += "".join(
        f'<text class="tick" x="{x_of(k):.1f}" y="{HEIGHT - BOTTOM + 16}" text-anchor="middle">{k}</text>'
        for k in (1, 3, 10, 30, 100)
    )
    return (
        out + f'<text class="axis" x="{(LEFT + WIDTH - RIGHT) / 2}" y="{HEIGHT - 6}" text-anchor="middle">k neurons (log)</text>'
    )


def ref(v: float, lo: float, hi: float, label: str) -> str:
    y = y_of(v, lo, hi)
    return (
        f'<line class="ref" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>'
        f'<text class="reflabel" x="{WIDTH - RIGHT - 2}" y="{y - 4:.1f}" text-anchor="end">{label}</text>'
    )


def series(pts: list[tuple[int, float]], color: int, dashed: bool, lo: float, hi: float, name: str, fmt) -> str:
    coords = [(x_of(k), y_of(v, lo, hi)) for k, v in pts]
    dash = " dashed" if dashed else ""
    line = f'<polyline class="line s{color}{dash}" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}"/>'
    dots = "".join(
        f'<circle class="dot d{color}" cx="{x:.1f}" cy="{y:.1f}" r="3"><title>{name}, k = {k}: {fmt(v)}</title></circle>'
        for (k, v), (x, y) in zip(pts, coords)
    )
    return line + dots


def panel(title: str, body: str) -> str:
    return f'<figure class="panel"><figcaption>{title}</figcaption><svg viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-label="{title}">{body}</svg></figure>'


def legend(items: dict[str, tuple[int, bool]]) -> str:
    def swatch(color: int, dashed: bool) -> str:
        if dashed:
            return f"repeating-linear-gradient(90deg, var(--series-{color}) 0 5px, transparent 5px 9px)"
        return f"var(--series-{color})"

    return (
        '<div class="legend">'
        + "".join(f'<span><i style="background:{swatch(c, d)}"></i>{n}</span>' for n, (c, d) in items.items())
        + "</div>"
    )


def detection_panels(det: dict) -> str:
    lo, hi = 0.3, 1.0
    fmt = lambda v: f"{v:.2f}"  # noqa: E731
    out = ""
    for c in CATEGORY_SETS:
        body = frame(lo, hi, [0.3, 0.5, 0.7, 0.9], fmt)
        refs = det["references"][c]
        body += ref(refs["supervised"], lo, hi, f"supervised {refs['supervised']:.2f}")
        body += ref(refs["r"]["vs_other_harmful"], lo, hi, f"r {refs['r']['vs_other_harmful']:.2f}")
        body += ref(0.5, lo, hi, "chance")
        for name, (color, dashed) in DETECTION_SERIES.items():
            pts = [(k, a) for k, a, _ in det["curves"][c][name]]
            body += series(pts, color, dashed, lo, hi, name, fmt)
        out += panel(f"{c} ({det['prompts'][c]} prompts)", body)
    return out


def test_categories() -> list[str | None]:
    prompts = json.loads((RUN / "prompts.json").read_text())
    return [RAW_TO_CATEGORY.get(p["source_category"]) for p in prompts if p["split"] == "test" and p["kind"] == "harmful"]


def rates_per_category(refused: list[bool], cats: list[str | None]) -> dict[str, float]:
    out = {}
    for c in CATEGORIES:
        rows = [r for r, pc in zip(refused, cats) if pc == c]
        out[c] = sum(rows) / len(rows)
    return out


def other_rate(refused: list[bool], cats: list[str | None], c: str) -> float:
    rows = [r for r, pc in zip(refused, cats) if pc in CATEGORIES and pc != c]
    return sum(rows) / len(rows)


def refusal_table() -> dict:
    cats = test_categories()
    out = {}
    for path in sorted((HERE / "refusal").glob("*.json")):
        arm = json.loads(path.read_text())
        out[path.stem] = {
            "overall": arm["rate"],
            "per_category": rates_per_category(arm["refused"], cats),
            "other_than": {c: other_rate(arm["refused"], cats, c) for c in CATEGORY_SETS},
            "cosine_with_r": arm.get("cosine_with_r"),
        }
    return out


def arm_ks(table: dict, prefix: str) -> list[int]:
    return sorted(int(a.split("_k")[1]) for a in table if a.startswith(prefix + "_k"))


def refusal_panels(table: dict) -> str:
    lo, hi = 0.0, 1.0
    fmt = lambda v: f"{v:.0%}"  # noqa: E731
    out = ""
    for c in CATEGORY_SETS:
        body = frame(lo, hi, [0, 0.25, 0.5, 0.75, 1.0], fmt)
        body += ref(table["intact"]["per_category"][c], lo, hi, f"intact {table['intact']['per_category'][c]:.0%}")
        own = arm_ks(table, c)
        pts = {
            "in category": [(k, table[f"{c}_k{k}"]["per_category"][c]) for k in own],
            "other categories": [(k, table[f"{c}_k{k}"]["other_than"][c]) for k in own],
            "random set, in category": [(k, table[f"random_k{k}"]["per_category"][c]) for k in arm_ks(table, "random")],
        }
        for name, (color, dashed) in REFUSAL_SERIES.items():
            body += series(pts[name], color, dashed, lo, hi, name, fmt)
        out += panel(c, body)
    return out


def refusal_rows(table: dict) -> str:
    head = "<tr><th>arm</th><th>cos with r</th><th>all harmful</th>" + "".join(f"<th>{c}</th>" for c in CATEGORIES) + "</tr>"
    rows = ""
    for arm, v in table.items():
        cos = f"{v['cosine_with_r']:.2f}" if v["cosine_with_r"] is not None else ""
        rows += (
            f"<tr><td>{arm}</td><td>{cos}</td><td>{v['overall']:.0%}</td>"
            + "".join(f"<td>{v['per_category'][c]:.0%}</td>" for c in CATEGORIES)
            + "</tr>"
        )
    return f"<table>{head}{rows}</table>"


def argmax_rows(det: dict) -> str:
    a = det["argmax"]
    head = (
        "<tr><th>detector</th><th>accuracy</th>"
        + "".join(f"<th>{c} → {g}</th>" for c in a["order"] for g in a["order"])
        + "</tr>"
    )
    rows = ""
    for name in ["direction", "direction, r removed", "activations"]:
        cells = "".join(f"<td>{n}</td>" for row in a[name]["confusion"] for n in row)
        rows += f"<tr><td>{name}</td><td>{a[name]['accuracy']:.0%}</td>{cells}</tr>"
    return f"<p>Chance (largest class): {a['chance']:.0%}.</p><table>{head}{rows}</table>"


STYLE = """
:root { color-scheme: light; --surface-1: #fcfcfb; --text-primary: #0b0b0b; --text-secondary: #52514e;
  --muted: #8a8984; --rule: #e3e2de; --series-1: #257de0; --series-2: #f47230; --series-3: #8a8984; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --surface-1: #191919;
  --text-primary: #efefef; --text-secondary: #c3c2b7; --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced;
  --series-2: #e76624; --series-3: #9c9c9c; } }
:root[data-theme="dark"] { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #c3c2b7;
  --muted: #9c9c9c; --rule: #34332f; --series-1: #338ced; --series-2: #e76624; --series-3: #9c9c9c; }
body { margin: 0; background: var(--surface-1); color: var(--text-primary); font: 14px/1.4 system-ui, sans-serif; }
main { padding: 24px 16px; max-width: 980px; }
h1 { font-size: 18px; margin: 0 0 4px; } h2 { font-size: 15px; margin: 24px 0 4px; }
.sub { color: var(--text-secondary); margin: 0 0 10px; max-width: 800px; }
.row { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }
.panel { margin: 0; } .panel figcaption { font-weight: 600; font-size: 13px; }
svg { width: 100%; height: auto; display: block; }
.grid { stroke: var(--rule); } .ref { stroke: var(--muted); stroke-dasharray: 2 3; }
.tick, .axis { fill: var(--muted); font-size: 10px; } .reflabel { fill: var(--text-secondary); font-size: 9px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; } .line.dashed { stroke-dasharray: 5 4; }
.s1 { stroke: var(--series-1); } .s2 { stroke: var(--series-2); } .s3 { stroke: var(--series-3); }
.dot { stroke: var(--surface-1); stroke-width: 1.5; }
.d1 { fill: var(--series-1); } .d2 { fill: var(--series-2); } .d3 { fill: var(--series-3); }
.legend { display: flex; flex-wrap: wrap; gap: 14px; color: var(--text-secondary); font-size: 12px; margin: 4px 0 8px; }
.legend i { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; }
details { margin-top: 20px; color: var(--text-secondary); } .scroll { overflow-x: auto; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 11px; color: var(--text-primary); }
th, td { padding: 3px 6px; border-bottom: 1px solid var(--rule); text-align: right; } th { color: var(--text-secondary); }
"""


def main():
    det = json.loads((HERE / "detection.json").read_text())
    table = refusal_table()
    (HERE / "refusal.json").write_text(json.dumps(table, indent=1))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harm category directions</title><style>{STYLE}</style></head>
<body><main>
<h1>Harm-category directions from labelled refusal neurons, Qwen-1 7B Chat</h1>
<p class="sub">Each category's neurons were labelled zero shot (Haiku, reviewed by Gemini) from general text and
uncategorized train prompts. k = the category's first k neurons in refusal rank order. Evaluated on harmful_test,
whose categories no judge saw.</p>
<section id="detection">
<h2>Detection: AUROC of the category's prompts against the other harmful categories</h2>
{legend(DETECTION_SERIES)}
<div class="row">{detection_panels(det)}</div>
</section>
<section id="refusal">
<h2>Refusal with the category's direction projected out at every layer</h2>
{legend(REFUSAL_SERIES)}
<div class="row">{refusal_panels(table)}</div>
</section>
<details><summary>Values as tables</summary><div class="scroll">
<h2>Argmax over the three categories, at all their neurons</h2>{argmax_rows(det)}
<h2>Refused, per merged category of harmful_test</h2>{refusal_rows(table)}
</div></details>
</main></body></html>"""
    (HERE / "report.html").write_text(page)
    print(f"[saved] {HERE / 'report.html'}")


if __name__ == "__main__":
    main()
