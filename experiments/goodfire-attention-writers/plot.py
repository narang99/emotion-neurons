"""Line charts of the attention-writer sweep against the first ablated layer, next to the MLP sweep. CPU, seconds.

    python experiments/goodfire-attention-writers/plot.py

- Reads the ablation.json of both bands for attention writers (next to this script) and for MLP neurons
  (`goodfire-sweep-final`). Each holds k = 0 and the random control.
- Attention: solid lines. MLP: dashed lines in the same colour per band.
- Writes report.html next to this script: loss change and KL on held-out text (`reports.layer_sweep`).
"""

from pathlib import Path

from emotion_neurons.reports import build_layer_sweep_report, write_report

HERE = Path(__file__).parent
MLP_RUNS = HERE.parent / "goodfire-sweep-final"
TITLE = "Goodfire sparsity on Qwen-1 7B Chat: attention writers against MLP neurons, ablation of layers k to 31"
ATTENTION = {"attention p3 / p97": [HERE / "ablation_sweep_attn"], "attention p5 / p95": [HERE / "ablation_sweep_attn_p5"]}
MLP = {"MLP p3 / p97": [MLP_RUNS / "ablation_sweep"], "MLP p5 / p95": [MLP_RUNS / "ablation_sweep_p5"]}


def main():
    report = build_layer_sweep_report(TITLE, ATTENTION, compared=MLP)
    print(f"[saved] {write_report('layer_sweep.html', report, HERE / 'report.html')}")


if __name__ == "__main__":
    main()
