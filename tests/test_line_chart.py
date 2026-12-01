from pathlib import Path

import pytest

from emotion_neurons.reports import (
    build_benchmarks_report,
    build_layer_sweep_report,
    build_refusal_ablation_report,
    render,
)
from emotion_neurons.reports import line_chart as lc

FRAME = lc.Frame(width=720, height=280, left=56, right=72, top=16, bottom=40)
EXPERIMENTS = Path(__file__).parent.parent / "experiments"


def scale(bottom: float = 0, top: float = 2, step: float = 0.5) -> lc.Scale:
    return lc.Scale(frame=FRAME, last_layer=31, axis=lc.YAxis(bottom=bottom, top=top, step=step))


def test_scale_puts_the_axis_ends_on_the_plot_area_edges():
    s = scale(bottom=-1, top=3, step=1)
    assert (s.x(0), s.x(31)) == (FRAME.left, FRAME.plot_right)
    assert (s.y(-1), s.y(3)) == (FRAME.plot_bottom, FRAME.top)


def test_scale_matches_the_module_example():
    assert scale().x(31) == 648
    assert scale().y(0.5) == 184


def test_ticks_run_from_bottom_to_top_in_steps():
    assert lc.YAxis(bottom=-0.5, top=1.0, step=0.5).ticks == [-0.5, 0.0, 0.5, 1.0]


def test_dodged_moves_only_the_lower_of_two_close_labels():
    assert lc.dodged([100, 105, 300]) == [100, 112, 300]
    assert lc.dodged([105, 100]) == [112, 100]


def test_zero_is_marked_only_when_asked():
    s = scale(bottom=-1, top=1, step=1)
    assert [t.zero for t in lc.y_ticks(s)] == [False, False, False]
    assert [t.zero for t in lc.y_ticks(s, fmt="+g", mark_zero=True)] == [False, True, False]
    assert [t.label for t in lc.y_ticks(s, fmt="+g")] == ["-1", "+0", "+1"]


SWEEP_FINAL = EXPERIMENTS / "goodfire-sweep-final"
REPORTS = {
    "goodfire-median": lambda: (
        "layer_sweep.html",
        build_layer_sweep_report(
            "Goodfire sparsity on Qwen-1 7B Chat: the median against the band mean, ablation of layers k to 31",
            {
                "median p3 / p97": [EXPERIMENTS / "goodfire-median/ablation_sweep"],
                "median p5 / p95": [EXPERIMENTS / "goodfire-median/ablation_sweep_p5"],
            },
            compared={
                "band mean p3 / p97": [SWEEP_FINAL / "ablation_sweep"],
                "band mean p5 / p95": [SWEEP_FINAL / "ablation_sweep_p5"],
            },
        ),
    ),
    "refusal-ablation": lambda: (
        "refusal_ablation.html",
        build_refusal_ablation_report(EXPERIMENTS / "refusal-ablation/refusal_ablation/results.json", "Qwen-1 7B Chat"),
    ),
    "goodfire-benchmarks/qwen1": lambda: (
        "benchmarks.html",
        build_benchmarks_report(EXPERIMENTS / "goodfire-benchmarks/qwen1"),
    ),
}


@pytest.mark.parametrize("experiment", REPORTS)
def test_a_committed_report_is_what_the_builder_renders(experiment: str):
    """One report per template, against the report.html committed in the experiment folder."""
    template, report = REPORTS[experiment]()
    assert render(template, report) == (EXPERIMENTS / experiment / "report.html").read_text()
