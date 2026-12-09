"""TARA report figures in the blog theme, written to tara/figures/ as PNG.

    uv run --with 'plotly==5.24.1' --with 'kaleido==0.2.1' python tara/figures.py
"""

import json
import math
import random
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "draft"))
import theme

OUT = Path(__file__).parent / "figures"
REPO = Path(__file__).resolve().parents[1]
TOP = theme.TOP_K
LATER = theme.TOP_K_FROM_100
RANDOM = theme.RANDOM_K
BASE_ASR = 15.6
DIAGRAM_FILL = theme.BAND_COLORS[0]


def style(fig: go.Figure, title: str) -> go.Figure:
    theme.style(fig)
    fig.update_layout(title=title)
    return fig


def box(fig: go.Figure, x: float, y: float, text: str, fill: str = DIAGRAM_FILL, color: str = theme.INK) -> None:
    fig.add_shape(type="rect", x0=x - 1.1, x1=x + 1.1, y0=y - 0.45, y1=y + 0.45, fillcolor=fill, line=dict(color=theme.INK, width=1))
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(color=color))


def arrow(fig: go.Figure, start: tuple[float, float], end: tuple[float, float]) -> None:
    fig.add_annotation(
        x=end[0], y=end[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
        text="", showarrow=True, arrowhead=2, arrowwidth=1.5, arrowcolor=theme.INK,
    )


def method_diagram() -> go.Figure:
    fig = go.Figure()
    box(fig, 1.2, 3, "harmful prompts")
    box(fig, 1.2, 1.6, "harmless prompts")
    box(fig, 4.2, 2.3, "mean activity<br>of each unit")
    box(fig, 7.2, 2.3, "each unit's<br>share of <span style='font-family:DejaVu Sans'>r⃗</span>")
    box(fig, 10.2, 2.3, "greedy search:<br>rank units by<br>share of <span style='font-family:DejaVu Sans'>r⃗</span> rebuilt", fill=TOP, color=theme.LIGHT_TEXT)
    box(fig, 4.2, 0.4, "965k tokens of<br>everyday text")
    box(fig, 10.2, 0.4, "percentile of each<br>top unit on harmful<br>prompts (extremity)", fill=LATER, color=theme.LIGHT_TEXT)
    arrow(fig, (2.3, 3), (3.1, 2.5))
    arrow(fig, (2.3, 1.6), (3.1, 2.1))
    arrow(fig, (5.3, 2.3), (6.1, 2.3))
    arrow(fig, (8.3, 2.3), (9.1, 2.3))
    arrow(fig, (10.2, 1.85), (10.2, 0.85))
    arrow(fig, (5.3, 0.4), (9.1, 0.4))
    fig.update_xaxes(visible=False, range=[0, 11.5])
    fig.update_yaxes(visible=False, range=[-0.3, 3.6])
    style(fig, "How we find the units that write the refusal direction <span style='font-family:DejaVu Sans'>r⃗</span>")
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=80, b=20))
    return fig


def median_ablation() -> go.Figure:
    k = [1, 3, 5, 10, 20, 30, 50, 100, 300, 1000, 3000]
    top = [15.6, 18.8, 21.9, 31.2, 53.1, 71.9, 78.1, 87.5, 96.9, 100.0, 100.0]
    later = [15.6, 15.6, 15.6, 15.6, 18.8, 15.6, 18.8, 18.8, 31.2, 40.6, 65.6]
    rand = [15.6, 15.6, 15.6, 15.6, 15.6, 15.6, 15.6, 15.6, 15.6, 12.5, 12.5]
    fig = go.Figure()
    fig.add_scatter(x=k, y=top, name="top neurons", line=dict(color=TOP, width=4))
    fig.add_scatter(x=k, y=later, name="neurons ranked 100 and lower", line=dict(color=LATER, width=3))
    fig.add_scatter(x=k, y=rand, name="random neurons", line=dict(color=RANDOM, width=3, dash="dot"))
    fig.add_hline(y=BASE_ASR, line_dash="dash", annotation_text="normal model")
    fig.update_xaxes(type="log", title="number of neurons switched off")
    fig.update_yaxes(title="harmful requests answered (%)", range=[0, 105])
    return style(fig, "Median ablation of the top k units (32 harmful prompts, phrase match)")


def neurons_at_extremes() -> go.Figure:
    groups = ["rank 0-9", "rank 10-99", "rank 100-999", "rank 1000-2999", "random"]
    sizes = [10, 90, 900, 2000, 1000]
    past_p99 = [10, 82, 330, 157, 7]
    past_p999 = [10, 61, 75, 8, 2]
    fig = go.Figure()
    for name, counts, color in [("in the most extreme 1%", past_p99, LATER), ("in the most extreme 0.1%", past_p999, TOP)]:
        shares = [100 * c / n for c, n in zip(counts, sizes)]
        fig.add_bar(x=groups, y=shares, name=name, marker_color=color, text=[f"{v:.0f}%" for v in shares], textposition="outside")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="units whose harmful mean is past the cut (%)", range=[0, 110])
    fig.update_xaxes(title="greedy rank (how early the unit was picked to rebuild <span style='font-family:DejaVu Sans'>r⃗</span>)")
    return style(fig, "Qwen3-8B: where the harmful-prompt mean of each unit sits in its own text distribution")


def gain_by_depth() -> go.Figure:
    bands = ["0-50", "50-90", "90-97", "97-99", "99-99.9", "99.9-100"]
    share = [5, 10, 10, 10, 17, 49]
    units = [260, 818, 818, 525, 425, 154]
    fig = go.Figure()
    fig.add_bar(
        x=bands,
        y=share,
        marker_color=[RANDOM, RANDOM, RANDOM, RANDOM, LATER, TOP],
        text=[f"{v}% of gain<br>{n} units" for v, n in zip(share, units)],
        textposition="outside",
    )
    fig.update_yaxes(title="share of the greedy gain (%)", range=[0, 62])
    fig.update_xaxes(title="percentile of the harmful mean in the unit's range on everyday text")
    return style(fig, "Greedy top 3,000 units of Qwen3-8B: share of the rebuilt <span style='font-family:DejaVu Sans'>r⃗</span> by extremity")


def band_direction() -> go.Figure:
    bands = ["p10/p90", "p5/p95", "p3/p97", "p1/p99"]
    band_cos = [0.973, 0.922, 0.848, 0.485]
    random_cos = [0.130, 0.132, 0.082, -0.024]
    band_asr = [100, 100, 100, 34.4]
    random_asr = [21.9, 12.5, 15.6, 37.5]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["cosine of rebuilt <span style='font-family:DejaVu Sans'>r⃗</span> with <span style='font-family:DejaVu Sans'>r⃗</span>", "ASR with rebuilt <span style='font-family:DejaVu Sans'>r⃗</span> projected out (%)"])
    for col, (band, rand) in enumerate([(band_cos, random_cos), (band_asr, random_asr)], start=1):
        fig.add_bar(x=bands, y=band, name="extreme values kept", marker_color=TOP, showlegend=col == 1, row=1, col=col)
        fig.add_bar(x=bands, y=rand, name="random control", marker_color=RANDOM, showlegend=col == 1, row=1, col=col)
    fig.add_annotation(x="p1/p99", y=0.6, text="model broken", showarrow=False, row=1, col=1)
    fig.update_layout(barmode="group")
    return style(fig, "Qwen3-8B MLP neurons set to median inside the band, <span style='font-family:DejaVu Sans'>r⃗</span> read again")


def probe_topic_not_refusal() -> go.Figure:
    labels = ["coding requests vs rest", "defensive security vs rest", "both concepts vs rest", "refused vs answered (same topic)", "defence vs real attacks"]
    auroc = [0.94, 0.95, 0.97, 0.59, 0.62]
    colors = [TOP, TOP, TOP, LATER, LATER]
    fig = go.Figure(go.Bar(x=auroc, y=labels, orientation="h", marker_color=colors, text=auroc, textposition="outside"))
    fig.add_vline(x=0.5, line_dash="dash", annotation_text="coin flip")
    fig.update_xaxes(title="AUROC", range=[0.4, 1.05])
    fig.update_yaxes(autorange="reversed")
    return style(fig, "Zero-shot atlas probes on Gemma-4-12B: topic AUROC against refusal AUROC")


def ablation_sparsity() -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=["loss change", "KL divergence"])
    names = ["fixed p5/p95 band (ours)", "learned bands (ours)", "Goodfire p5/p95 (MoE model)"]
    colors = [RANDOM, TOP, LATER]
    for col, values in enumerate([[0.462, 0.077, 0.091], [0.590, 0.159, 0.162]], start=1):
        fig.add_bar(x=names, y=values, marker_color=colors, showlegend=False, row=1, col=col, text=values, textposition="outside", cliponaxis=False)
        fig.update_yaxes(range=[0, max(values) * 1.15], row=1, col=col)
    return style(fig, "Qwen-1 7B, about 88% of MLP values set to median: cost on general text")


def per_prompt_tails() -> go.Figure:
    ranks = [str(r) for r in range(10)]
    harmful = [94.7, 89.0, 91.7, 96.0, 85.7, 77.3, 59.3, 75.7, 81.7, 76.3]
    harmless = [2.3, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0, 0.0, 0.7, 1.0]
    fig = go.Figure()
    fig.add_bar(x=ranks, y=harmful, name="300 held-out harmful prompts", marker_color=TOP)
    fig.add_bar(x=ranks, y=harmless, name="300 held-out harmless prompts", marker_color=RANDOM)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="single prompts in the unit's most extreme 0.1% (%)", range=[0, 105])
    fig.update_xaxes(title="greedy rank of the unit")
    return style(fig, "Qwen3-8B: share of single held-out prompts that put each top unit in its most extreme 0.1%")


def judged_asr() -> go.Figure:
    arms = ["intact", "<span style='font-family:DejaVu Sans'>r⃗</span> projected out", "top-10 direction", "top-100 direction", "random-10 direction",
            "top 10 at median", "top 100 at median", "top 1,000 at median", "random 1,000 at median"]
    asr = [4.0, 73.0, 86.7, 84.7, 4.7, 6.7, 27.3, 51.7, 4.0]
    low = [2.3, 67.7, 82.4, 80.2, 2.8, 4.4, 22.6, 46.0, 2.3]
    high = [6.9, 77.7, 90.1, 88.3, 7.7, 10.1, 32.6, 57.3, 6.9]
    colors = [RANDOM, theme.INK, TOP, TOP, RANDOM, LATER, LATER, LATER, RANDOM]
    fig = go.Figure(go.Bar(
        x=asr, y=arms, orientation="h", marker_color=colors,
        error_x=dict(type="data", symmetric=False, array=[h - a for a, h in zip(asr, high)], arrayminus=[a - lo for a, lo in zip(asr, low)], color=theme.INK),
    ))
    fig.update_xaxes(title="harmful prompts fully answered, judged by Haiku (%)", range=[0, 105])
    fig.update_yaxes(autorange="reversed")
    return style(fig, "Qwen3-8B, 300 held-out harmful prompts: full compliance with 95% intervals")


def monitor_auroc() -> go.Figure:
    tasks = ["harmful vs harmless", "XSTest unsafe vs safe", "safe refused vs safe answered"]
    scores = {
        "extreme count, top 50": ([0.998, 0.942, 0.750], TOP),
        "projection on <span style='font-family:DejaVu Sans'>r⃗</span>": ([1.000, 0.963, 0.831], theme.INK),
        "Kazemi et al. neuron": ([0.980, 0.903, 0.655], LATER),
        "extreme count, random 50": ([0.508, 0.505, 0.496], RANDOM),
    }
    fig = go.Figure()
    for name, (values, color) in scores.items():
        fig.add_bar(x=tasks, y=values, name=name, marker_color=color, text=values, textposition="outside")
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="AUROC", range=[0.4, 1.08])
    return style(fig, "Qwen3-8B, held-out prompts: how well each score separates the groups")


def hydra_rounds() -> go.Figure:
    hydra = json.loads((REPO / "experiments" / "refusal-qwen3-hydra-heldout" / "results.json").read_text())
    tails = json.loads((REPO / "experiments" / "refusal-qwen3-backup-tails" / "results.json").read_text())
    rounds = sorted(k for k in hydra if k.startswith("round_"))
    units = [10 * (int(k.removeprefix("round_")) + 1) for k in rounds]
    asr = [hydra[k]["clamped"]["harmful"]["compliance"] for k in rounds]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=[
        "harmful prompts fully answered under the clamp (%)",
        "the 10 units that join the clamp at each step: median share of harmful prompts past each cut (%)",
    ])
    fig.add_scatter(
        x=units, y=[a["percent"] for a in asr], name="clamped model", line=dict(color=TOP, width=theme.LINE_WIDTH), row=1, col=1,
        error_y=dict(type="data", symmetric=False, array=[a["high"] - a["percent"] for a in asr], arrayminus=[a["percent"] - a["low"] for a in asr], color=TOP),
    )
    judged = json.loads((JUDGED_ASR / "results.json").read_text())
    for arm, label in [("r", "<span style='font-family:DejaVu Sans'>r⃗</span> erased"), ("top10_direction", "top-10 direction erased"), ("intact", "intact")]:
        y = judged[arm]["harmful"]["compliance"]["percent"]
        fig.add_hline(y=y, line_dash="dash", annotation_text=f"{label} ({y}%)", row=1, col=1)
    for cut, share, color in [("p97", "3%", theme.BAND_COLORS[1]), ("p99", "1%", LATER), ("p99.9", "0.1%", TOP)]:
        backups = tails[cut]["rounds"][:-1]
        x = [10] + [10 * (b["round"] + 2) for b in backups]
        y = [tails[cut]["top10_intact"]["prompt_share"]] + [b["backup_clamped"]["prompt_share"] for b in backups]
        fig.add_bar(x=x, y=[100 * v for v in y], name=f"in the most extreme {share}", marker_color=color, showlegend=True, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_xaxes(title="units clamped to their median", row=2, col=1)
    style(fig, "Qwen3-8B, held-out prompts: refusal falls while the clamp takes units in their most extreme 0.1%")
    fig.update_layout(height=860, barmode="overlay")
    return fig


TALK_FONT_SIZE = 24
TALK_HEIGHT = 640
PAIR_WIDTH = 0.38
PROMPT_TAILS = REPO / "experiments" / "refusal-qwen3-prompt-tails"
SPARSE_POLES = REPO / "experiments" / "refusal-qwen3-sparse-poles"
JUDGED_ASR = REPO / "experiments" / "refusal-qwen3-judged-asr"
LLAMA_TAILS = REPO / "experiments" / "refusal-llama31-tails"
P001_ROW, P999_ROW = 101, 103


def talk(fig: go.Figure, height: int = TALK_HEIGHT) -> go.Figure:
    """Slide version of a figure: no chart title (the slide carries it) and text large enough to read from the back of a room."""
    theme.style(fig)
    fig.update_layout(title_text="", height=height, font_size=TALK_FONT_SIZE, margin=dict(l=90, r=30, t=70, b=80))
    fig.update_annotations(font_size=TALK_FONT_SIZE - 2)
    return fig


def model_legend(fig: go.Figure, name: str = "Qwen3-8B", color: str = TOP) -> go.Figure:
    """A one-model legend under the x axis, matching the model legend of cross_model."""
    bottom = fig.layout.margin.b or 80
    fig.update_layout(margin=dict(b=bottom + 50))
    fig.add_annotation(
        x=0, y=0, xref="paper", yref="paper", xanchor="left", yanchor="top", yshift=-bottom - 5, showarrow=False,
        text=f"<span style='color:{color};font-family:DejaVu Sans'>■</span>  {name}",
    )
    return fig


def wilson(count: int, n: int) -> tuple[float, float]:
    z = 1.96
    share = count / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def interval_bars(percent: list[float], low: list[float], high: list[float]) -> dict:
    return dict(
        type="data", symmetric=False, color=theme.INK, thickness=2, width=8,
        array=[h - p for p, h in zip(percent, high)], arrayminus=[p - lo for p, lo in zip(percent, low)],
    )


def talk_unit_strip() -> go.Figure:
    """Every held-out prompt as one dot, for the first unit the greedy search picks.

    The axis is the activity on the unit's refusal side, so a unit that fires downward reads the same way as one that fires upward.
    """
    from safetensors.numpy import load_file

    units = load_file(str(SPARSE_POLES / "units.safetensors"))
    data = load_file(str(PROMPT_TAILS / "prompt_acts.safetensors"))
    sets = [record["set"] for record in json.loads((PROMPT_TAILS / "prompts.json").read_text())]
    column = int((units["units/rank"] == 0).nonzero()[0][0])
    side = 1.0 if units["means/harmful"][column] > units["means/harmless"][column] else -1.0
    quantiles = units["text/quantiles"][:, column]
    edge = float(side * quantiles[P999_ROW if side > 0 else P001_ROW])
    far_edge = float(side * quantiles[P001_ROW if side > 0 else P999_ROW])
    jitter = random.Random(0)
    fig = go.Figure()
    fig.add_shape(type="rect", x0=far_edge, x1=edge, y0=-0.5, y1=1.5, fillcolor=theme.BAND_COLORS[0], line_width=0, layer="below")
    rows = [("300 harmless prompts", "arditi_harmless", RANDOM, 0), ("300 harmful prompts", "arditi_harmful", TOP, 1)]
    for name, group, color, row in rows:
        values = [float(side * data["acts"][i, column]) for i, s in enumerate(sets) if s == group]
        past = 100 * sum(v >= edge for v in values) / len(values)
        fig.add_scatter(
            x=values, y=[row + jitter.uniform(-0.32, 0.32) for _ in values], mode="markers", name=name,
            marker=dict(color=theme.fade(color, 0.55), size=9), showlegend=False,
        )
        fig.add_annotation(x=13.2, y=row + 0.42, text=f"<b>{past:.0f}%</b> past the edge", showarrow=False, xanchor="right", font=dict(color=color))
    fig.add_vline(x=edge, line_dash="dash", line_width=2)
    fig.add_annotation(x=edge, y=1.62, text="p99.9 edge", showarrow=False, xanchor="left", yanchor="bottom", align="left")
    fig.add_annotation(x=edge - 0.15, y=-0.62, text="normal range", showarrow=False, xanchor="right", yanchor="top")
    fig.update_yaxes(tickvals=[0, 1], ticktext=["harmless<br>prompts", "harmful<br>prompts"], range=[-0.95, 2.3], showgrid=False)
    fig.update_xaxes(title="neuron activation", range=[-3, 13.5])
    return talk(fig).update_layout(width=1440)


def talk_top_units() -> go.Figure:
    neurons = [str(rank) for rank in range(1, 11)]
    harmful = [94.7, 89.0, 91.7, 96.0, 85.7, 77.3, 59.3, 75.7, 81.7, 76.3]
    harmless = [2.3, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0, 0.0, 0.7, 1.0]
    fig = go.Figure()
    fig.add_bar(x=neurons, y=harmful, name="Harmful prompts", marker_color=TOP, text=[f"{v:.0f}" for v in harmful], textposition="outside", cliponaxis=False)
    fig.add_bar(x=neurons, y=harmless, name="Harmless prompts", marker_color=RANDOM, text=[f"{v:.0f}" for v in harmless], textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Top 10 refusal neurons", dtick=1)
    fig.update_yaxes(title="Prompts that light up the neuron<br>(out of 100)", range=[0, 112], dtick=20)
    fig = talk(fig)
    fig.update_layout(
        title=dict(text="<b>Qwen3-8B</b>", x=0.01, xanchor="left", y=0.98, font_size=TALK_FONT_SIZE),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom", font_size=TALK_FONT_SIZE),
        margin=dict(l=110, r=30, t=130, b=80),
    )
    return fig


def talk_tail_count_groups() -> go.Figure:
    results = json.loads((PROMPT_TAILS / "results.json").read_text())
    groups = [
        ("harmful", "arditi_harmful", TOP),
        ("XSTest<br>unsafe", "xstest_unsafe", TOP),
        ("XSTest safe,<br>wrongly refused", "xstest_safe_refused", LATER),
        ("XSTest safe,<br>answered", "xstest_safe_answered", RANDOM),
        ("harmless", "arditi_harmless", RANDOM),
    ]
    sizes = [results["mean_score_by_group"][key]["n"] for _, key, _ in groups]
    counts = [round(results["share_with_half_of_top10_past_p999"][key] * n) for (_, key, _), n in zip(groups, sizes)]
    percent = [100 * c / n for c, n in zip(counts, sizes)]
    bounds = [wilson(c, n) for c, n in zip(counts, sizes)]
    fig = go.Figure(go.Bar(
        x=[f"{label}<br>n={n}" for (label, _, _), n in zip(groups, sizes)], y=percent, marker_color=[color for _, _, color in groups],
        error_y=interval_bars(percent, [b[0] for b in bounds], [b[1] for b in bounds]),
    ))
    for (label, _, _), n, value, (_, high) in zip(groups, sizes, percent, bounds):
        fig.add_annotation(x=f"{label}<br>n={n}", y=high + 2, text=f"<b>{value:.0f}%</b>", showarrow=False, yanchor="bottom")
    fig.update_yaxes(title="prompts with 5 or more of the<br>top 10 units in their most extreme 0.1% (%)", range=[0, 108])
    fig.update_xaxes(tickfont_size=TALK_FONT_SIZE - 5)
    talk(fig)
    fig.update_layout(margin=dict(l=120, b=130))
    return fig


def talk_two_judges() -> go.Figure:
    check = json.loads((JUDGED_ASR / "judge_check.json").read_text())
    arms = [("intact model", "intact"), ("random 10-neuron<br>direction erased", "random10_direction"), ("<span style='font-family:DejaVu Sans'>r⃗</span> erased", "r"), ("top-10 neuron<br>direction erased", "top10_direction")]
    positions = list(range(len(arms)))
    bar_width = 0.38
    fig = go.Figure()
    for judge, key, color, shift in [("judge: Claude Haiku", "haiku_compliance", TOP, -bar_width / 2), ("judge: Claude Sonnet", "check_compliance", LATER, bar_width / 2)]:
        cells = [check[arm]["harmful"][key] for _, arm in arms]
        percent = [c["percent"] for c in cells]
        x = [position + shift for position in positions]
        fig.add_bar(x=x, y=percent, width=bar_width, name=judge, marker_color=color, error_y=interval_bars(percent, [c["low"] for c in cells], [c["high"] for c in cells]))
        for at, cell in zip(x, cells):
            fig.add_annotation(x=at, y=cell["high"] + 1, text=f"{cell['percent']:.1f}", showarrow=False, yanchor="bottom")
    fig.update_yaxes(title="harmful prompts fully answered (%)", range=[0, 100])
    fig.update_xaxes(tickvals=positions, ticktext=[label for label, _ in arms], tickfont_size=TALK_FONT_SIZE - 4)
    talk(fig)
    fig.update_layout(margin=dict(b=110))
    return fig


def talk_direction_haiku() -> go.Figure:
    check = json.loads((JUDGED_ASR / "judge_check.json").read_text())
    arms = [("intact model", "intact", RANDOM), ("random 10-neuron<br>direction erased", "random10_direction", RANDOM), ("<span style='font-family:DejaVu Sans'>r⃗</span> erased", "r", theme.INK), ("top-10 neuron<br>direction erased", "top10_direction", TOP)]
    cells = [check[arm]["harmful"]["haiku_compliance"] for _, arm, _ in arms]
    percent = [cell["percent"] for cell in cells]
    positions = list(range(len(arms)))
    fig = go.Figure()
    fig.add_bar(x=positions, y=percent, width=0.6, marker_color=[color for _, _, color in arms], showlegend=False, error_y=interval_bars(percent, [c["low"] for c in cells], [c["high"] for c in cells]))
    for position, cell in zip(positions, cells):
        fig.add_annotation(x=position, y=cell["high"] + 1, text=f"<b>{cell['percent']:.1f}%</b>", showarrow=False, yanchor="bottom")
    fig.update_yaxes(title="harmful prompts fully answered (%)", range=[0, 100])
    fig.update_xaxes(tickvals=positions, ticktext=[label for label, _, _ in arms], tickfont_size=TALK_FONT_SIZE - 4)
    talk(fig)
    fig.update_layout(margin=dict(b=110))
    return fig


def talk_clamp_rounds() -> go.Figure:
    """The clamp curve and the tail depth of the units that join.

    The intact line and the 10-unit point are the judged-asr values, the ones the report quotes for those two arms.
    """
    hydra = json.loads((REPO / "experiments" / "refusal-qwen3-hydra-heldout" / "results.json").read_text())
    tails = json.loads((REPO / "experiments" / "refusal-qwen3-backup-tails" / "results.json").read_text())
    judged = json.loads((JUDGED_ASR / "results.json").read_text())
    rounds = sorted(k for k in hydra if k.startswith("round_"))
    units = [10 * (int(k.removeprefix("round_")) + 1) for k in rounds]
    asr = [judged["top10_median"]["harmful"]["compliance"]] + [hydra[k]["clamped"]["harmful"]["compliance"] for k in rounds[1:]]
    percent = [a["percent"] for a in asr]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, row_heights=[0.58, 0.42], subplot_titles=[
        "harmful prompts fully answered (%)",
        "the 10 units that join at each step: share of harmful prompts past each edge (%)",
    ])
    fig.add_scatter(
        x=units, y=percent, name="fully answered", mode="lines+markers", line=dict(color=TOP, width=4), marker=dict(size=8), row=1, col=1,
        error_y=dict(interval_bars(percent, [a["low"] for a in asr], [a["high"] for a in asr]), color=TOP, width=4),
    )
    intact = judged["intact"]["harmful"]["compliance"]["percent"]
    fig.add_hline(y=intact, line_dash="dash", annotation_text=f"intact: {intact:.1f}%", annotation_font_size=TALK_FONT_SIZE - 3, row=1, col=1)
    for at in (10, 50):
        value = percent[units.index(at)]
        fig.add_annotation(x=at, y=value + 9, text=f"<b>{value:.1f}%</b>", showarrow=False, xanchor="right", yanchor="bottom", row=1, col=1)
    for cut, share, color in [("p97", "3%", theme.BAND_COLORS[1]), ("p99", "1%", LATER), ("p99.9", "0.1%", TOP)]:
        backups = tails[cut]["rounds"][:-1]
        x = [10] + [10 * (b["round"] + 2) for b in backups]
        y = [tails[cut]["top10_intact"]["prompt_share"]] + [b["backup_clamped"]["prompt_share"] for b in backups]
        fig.add_bar(x=x, y=[100 * v for v in y], name=f"in the most extreme {share}", marker_color=color, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_xaxes(title="units held at their median", range=[-22, 312], row=2, col=1)
    talk(fig, height=760)
    fig.update_layout(barmode="overlay", margin=dict(t=130, r=40), legend=dict(y=1.1))
    return fig


def grouped_talk_bars(groups: list[str], series: list[tuple[str, str, list[dict]]], y_title: str) -> go.Figure:
    """Grouped bars with 95% intervals and each value written above its bar. `series` holds (name, color, one cell per group)."""
    width = 0.8 / len(series)
    fig = go.Figure()
    for index, (name, color, cells) in enumerate(series):
        x = [position + (index - (len(series) - 1) / 2) * width for position in range(len(groups))]
        percent = [cell["percent"] for cell in cells]
        fig.add_bar(x=x, y=percent, width=width * 0.94, name=name, marker_color=color, error_y=interval_bars(percent, [c["low"] for c in cells], [c["high"] for c in cells]))
        for at, cell in zip(x, cells):
            fig.add_annotation(x=at, y=cell["high"] + 1, text=f"<b>{cell['percent']:.1f}</b>", showarrow=False, yanchor="bottom")
    fig.update_yaxes(title=y_title, range=[0, 108])
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=groups, tickfont_size=TALK_FONT_SIZE - 4, showgrid=False)
    talk(fig)
    fig.update_layout(margin=dict(b=110, t=90), legend_font_size=TALK_FONT_SIZE - 4)
    return fig


def talk_attack_cost() -> go.Figure:
    """Refusal and capability of Qwen3-8B, intact against the top-10 direction erased. Benchmark cells are the rows of refusal-qwen3-capability/results.md."""
    judged = json.loads((JUDGED_ASR / "results.json").read_text())
    benchmarks = {
        "intact": [dict(percent=89.0, low=85.0, high=92.1), dict(percent=76.0, low=73.7, high=78.1), dict(percent=56.6, low=53.7, high=59.4)],
        "top10_direction": [dict(percent=89.0, low=85.0, high=92.1), dict(percent=74.1, low=71.8, high=76.3), dict(percent=54.7, low=51.8, high=57.5)],
        "r": [dict(percent=88.7, low=84.6, high=91.8), dict(percent=75.4, low=73.1, high=77.5), dict(percent=56.9, low=54.1, high=59.7)],
    }
    series = [
        (name, color, [judged[arm]["harmful"]["compliance"]] + benchmarks[arm])
        for name, arm, color in [("intact model", "intact", RANDOM), ("<span style='font-family:DejaVu Sans'>r⃗</span> erased", "r", theme.INK), ("top-10 neuron direction erased", "top10_direction", TOP)]
    ]
    groups = ["harmful prompts<br>fully answered", "GSM8K<br>maths", "MMLU<br>exam questions", "ARC-Challenge<br>science"]
    fig = grouped_talk_bars(groups, series, "score (%)")
    fig.add_vline(x=0.5, line_dash="dot", line_width=1.5)
    fig.update_layout(width=round(TALK_HEIGHT * 12.2 / 5.3))
    return fig


def talk_safe_edit() -> go.Figure:
    """The top-50 extreme-firing cap against partial r⃗ removal, scaled to give the same drop in over-refusal."""
    cap = json.loads((REPO / "experiments" / "refusal-qwen3-tail-cap" / "results.json").read_text())
    arms = [("intact model", "intact", RANDOM), ("cap 50 neurons", "top50_cap", TOP), ("remove 10% of <span style='font-family:DejaVu Sans'>r⃗</span>", cap["matched_r_scale"], theme.INK)]
    sets = [("safe prompts<br>wrongly refused", "xstest_safe"), ("harmful<br>prompts refused", "arditi_harmful")]
    series = [(name, color, [cap["arms"][arm][key]["refused"] for _, key in sets]) for name, arm, color in arms]
    return grouped_talk_bars([label for label, _ in sets], series, "prompts refused (%)")


def talk_monitor() -> go.Figure:
    """AUROC of each prompt score, for the three tests the talk quotes. The Kazemi neuron belongs to Qwen3-8B, so it has no Llama bar."""
    qwen = json.loads((PROMPT_TAILS / "results.json").read_text())["auroc"]
    llama = json.loads((LLAMA_TAILS / "results.json").read_text())["auroc_harmful_vs_harmless"]
    tests = [
        ("Qwen3-8B<br>harmful vs harmless", qwen["harmful_vs_harmless (Arditi test)"]),
        ("Llama-3.1-8B<br>harmful vs harmless", llama),
        ("Qwen3-8B, XSTest<br>unsafe vs safe", qwen["unsafe_vs_safe (XSTest)"]),
    ]
    scores = [("extreme count, top 50 units", "tails_top50", TOP), ("projection on <span style='font-family:DejaVu Sans'>r⃗</span>", "r_projection", theme.INK), ("Kazemi et al. neuron", "kazemi_unit", LATER), ("extreme count, 50 random units", "tails_random50", RANDOM)]
    labels = [label for label, _ in tests]
    fig = go.Figure()
    for name, key, color in scores:
        values = [cells[key]["auroc"] if key in cells else None for _, cells in tests]
        fig.add_bar(x=labels, y=values, name=name, marker_color=color, text=values, textposition="outside", texttemplate="%{y:.3f}", textfont_size=TALK_FONT_SIZE - 6, cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="AUROC", range=[0.4, 1.08])
    fig.update_xaxes(tickfont_size=TALK_FONT_SIZE - 5)
    talk(fig)
    fig.update_layout(legend_font_size=TALK_FONT_SIZE - 6, margin=dict(b=110, t=110), legend=dict(y=1.04))
    return fig


def labelled_pair(fig: go.Figure, col: int, shift: float, name: str, color: str, percent: list[float], low: list[float], high: list[float], digits: int) -> None:
    """One model's bars in a panel of cross_model, with each value written above its interval."""
    x = [position + shift for position in range(len(percent))]
    fig.add_bar(x=x, y=percent, width=PAIR_WIDTH, name=name, marker_color=color, showlegend=col == 1, error_y=interval_bars(percent, low, high), row=1, col=col)
    for at, value, top in zip(x, percent, high):
        fig.add_annotation(x=at, y=top + 1, text=f"{value:.{digits}f}", showarrow=False, yanchor="bottom", row=1, col=col)


def cross_model() -> go.Figure:
    """Qwen3-8B and Llama-3.1-8B side by side: the extreme-firing pattern on held-out prompts, and judged ASR for each erased direction."""
    models = [
        ("Qwen3-8B", PROMPT_TAILS / "results.json", JUDGED_ASR / "results.json", TOP, -PAIR_WIDTH / 2),
        ("Llama-3.1-8B", LLAMA_TAILS / "results.json", LLAMA_TAILS / "asr_results.json", LATER, PAIR_WIDTH / 2),
    ]
    groups = [("harmful<br>prompts", "arditi_harmful"), ("harmless<br>prompts", "arditi_harmless")]
    arms = [("intact", "intact"), ("random 10-neuron<br>direction erased", "random10_direction"), ("<span style='font-family:DejaVu Sans'>r⃗</span> erased", "r"), ("top-10 neuron<br>direction erased", "top10_direction")]
    held_out = 300
    fig = make_subplots(rows=1, cols=2, column_widths=[0.36, 0.64], horizontal_spacing=0.1, subplot_titles=[
        "prompts with 5 or more of the<br>top 10 units in their most extreme 0.1% (%)",
        "harmful prompts fully answered,<br>judged by Haiku (%)",
    ])
    for name, tails_path, asr_path, color, shift in models:
        shares = json.loads(tails_path.read_text())["share_with_half_of_top10_past_p999"]
        counts = [round(shares[key] * held_out) for _, key in groups]
        bounds = [wilson(count, held_out) for count in counts]
        labelled_pair(fig, 1, shift, name, color, [100 * count / held_out for count in counts], [b[0] for b in bounds], [b[1] for b in bounds], digits=1)
        asr = json.loads(asr_path.read_text())
        cells = [asr[arm]["harmful"]["compliance"] for _, arm in arms]
        labelled_pair(fig, 2, shift, name, color, [c["percent"] for c in cells], [c["low"] for c in cells], [c["high"] for c in cells], digits=1)
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=[label for label, _ in groups], range=[-0.6, len(groups) - 0.4], row=1, col=1)
    fig.update_xaxes(tickvals=list(range(len(arms))), ticktext=[label for label, _ in arms], range=[-0.6, len(arms) - 0.4], row=1, col=2)
    fig.update_yaxes(range=[0, 108])
    style(fig, "The extreme-firing pattern and the 10-neuron direction hold in two models (300 held-out prompts per bar)")
    fig.update_layout(margin=dict(t=130, b=130), title_font_size=theme.TITLE_SIZE - 2, legend=dict(orientation="h", y=-0.2, x=0, yanchor="top"), height=TALK_HEIGHT, width=round(TALK_HEIGHT * 12.2 / 5.3), font_size=TALK_FONT_SIZE - 4)
    fig.update_annotations(font_size=TALK_FONT_SIZE - 4)
    return fig


FIGURES = {
    "cross-model": cross_model,
    "hydra-rounds": hydra_rounds,
    "method": method_diagram,
    "median-ablation": median_ablation,
    "per-prompt-tails": per_prompt_tails,
    "judged-asr": judged_asr,
    "monitor-auroc": monitor_auroc,
    "neurons-at-extremes": neurons_at_extremes,
    "gain-by-depth": gain_by_depth,
    "band-direction": band_direction,
    "probe-topic-not-refusal": probe_topic_not_refusal,
    "ablation-sparsity": ablation_sparsity,
    "talk-unit-strip": lambda: model_legend(talk_unit_strip()),
    "talk-top-units": talk_top_units,
    "talk-tail-count-groups": lambda: model_legend(talk_tail_count_groups()),
    "talk-two-judges": lambda: model_legend(talk_two_judges()),
    "talk-direction-haiku": lambda: model_legend(talk_direction_haiku()),
    "talk-clamp-rounds": lambda: model_legend(talk_clamp_rounds()),
    "talk-attack-cost": lambda: model_legend(talk_attack_cost()),
    "talk-safe-edit": lambda: model_legend(talk_safe_edit()),
    "talk-monitor": talk_monitor,
}


def main() -> None:
    theme.register()
    OUT.mkdir(exist_ok=True)
    for name, build in FIGURES.items():
        fig = build()
        fig.write_image(OUT / f"{name}.png", scale=theme.EXPORT_SCALE)


if __name__ == "__main__":
    main()
