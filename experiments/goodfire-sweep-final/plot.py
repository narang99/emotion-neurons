"""Line charts of the sweep metrics against the first ablated layer, as one self-contained HTML page. CPU, seconds.

    python experiments/goodfire-sweep-final/plot.py

- Reads the ablation.json of the sweep of both bands, next to this script. Each holds k = 0 and the random control.
- Writes report.html next to this script: loss change and KL on held-out text (`reports.layer_sweep`).
"""

from pathlib import Path

from emotion_neurons.reports import build_layer_sweep_report, write_report

HERE = Path(__file__).parent
TITLE = "Goodfire sparsity on Qwen-1 7B Chat, in-band mean: ablation of layers k to 31"
SERIES = {"p3 / p97": [HERE / "ablation_sweep"], "p5 / p95": [HERE / "ablation_sweep_p5"]}


def main():
    report = build_layer_sweep_report(TITLE, SERIES)
    print(f"[saved] {write_report('layer_sweep.html', report, HERE / 'report.html')}")


if __name__ == "__main__":
    main()
