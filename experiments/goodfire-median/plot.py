"""Line charts of the median sweep against the first ablated layer, next to the band-mean sweep. CPU, seconds.

    python experiments/goodfire-median/plot.py

- Reads the ablation.json of both bands with the median (next to this script) and with the band mean
  (`goodfire-sweep-final`). Each holds k = 0 and the random control.
- Median: solid lines. Band mean: dashed lines in the same colour per band.
- Writes report.html next to this script: loss change and KL on held-out text (`reports.layer_sweep`).
"""

from pathlib import Path

from emotion_neurons.reports import build_layer_sweep_report, write_report

HERE = Path(__file__).parent
BAND_MEAN = HERE.parent / "goodfire-sweep-final"
TITLE = "Goodfire sparsity on Qwen-1 7B Chat: the median against the band mean, ablation of layers k to 31"
MEDIAN = {"median p3 / p97": [HERE / "ablation_sweep"], "median p5 / p95": [HERE / "ablation_sweep_p5"]}
MEAN = {"band mean p3 / p97": [BAND_MEAN / "ablation_sweep"], "band mean p5 / p95": [BAND_MEAN / "ablation_sweep_p5"]}


def main():
    report = build_layer_sweep_report(TITLE, MEDIAN, compared=MEAN)
    print(f"[saved] {write_report('layer_sweep.html', report, HERE / 'report.html')}")


if __name__ == "__main__":
    main()
