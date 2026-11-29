"""Line charts of the sweep metrics against the first ablated layer, as one self-contained HTML page. CPU, seconds.

    python experiments/goodfire-sparsity-qwen3/plot.py

- Reads the ablation.json files of the full and sweep runs of both bands, next to this script.
  - The full run holds k = 0 and the random control. The sweep run holds k = 1 to the last layer.
- Writes report.html next to this script: loss change and KL on held-out text (`reports.layer_sweep`).
- The title names the model and its last layer, read from the runs.
"""

from pathlib import Path

from emotion_neurons.ablation import AblationFile
from emotion_neurons.reports import build_layer_sweep_report, write_report
from emotion_neurons.reports.layer_sweep import load_sweep

HERE = Path(__file__).parent
SERIES = {
    "p3 / p97": [HERE / "ablation_full", HERE / "ablation_sweep"],
    "p5 / p95": [HERE / "ablation_full_p5", HERE / "ablation_sweep_p5"],
}


def title() -> str:
    runs = SERIES["p3 / p97"]
    model = AblationFile.load(runs[0]).model
    return f"Goodfire sparsity on {model}: mean ablation of layers k to {load_sweep(runs).last_layer}"


def main():
    report = build_layer_sweep_report(title(), SERIES)
    print(f"[saved] {write_report('layer_sweep.html', report, HERE / 'report.html')}")


if __name__ == "__main__":
    main()
