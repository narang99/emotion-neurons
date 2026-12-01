"""Line charts of the refusal direction under ablation, against the first ablated layer, as one HTML page. CPU, seconds.

    python experiments/refusal-ablation/plot.py

- Reads refusal_ablation/results.json next to this script; writes report.html next to this script.
- Charts: cosine with the intact direction, and the ablated model's refusal rate on harmful and on harmless prompts.
- Colour is the band (p3/p97, p5/p95); a solid line is the band ablation, a dashed line the random control.
- Reference lines: the split-half floor (mean and min) on the cosine chart, the intact model's rate on the refusal charts.
- The report itself is built by `reports.refusal_ablation`.
"""

from pathlib import Path

from emotion_neurons.reports import build_refusal_ablation_report, write_report

HERE = Path(__file__).parent
RESULTS = HERE / "refusal_ablation" / "results.json"
MODEL_LABEL = "Qwen-1 7B Chat"


def main():
    report = build_refusal_ablation_report(RESULTS, MODEL_LABEL)
    print(f"[saved] {write_report('refusal_ablation.html', report, HERE / 'report.html')}")


if __name__ == "__main__":
    main()
