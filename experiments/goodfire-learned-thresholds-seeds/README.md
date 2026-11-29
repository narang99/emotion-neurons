# Learned band thresholds: stability across seeds

Design for review (issue #59). Nothing has run yet.

`goodfire-learned-thresholds` (#58) learned `lo` and `hi` per MLP neuron, one run per setting. This experiment asks how the thresholds change across random choices of the training run.

## Random choices

- Batch order: `BandTrainingRunConfig.seed`, the shuffle of the training windows.
- Training text: which windows the training reads.
  - Each corpus is streamed from the Hub, shuffled with `text.seed` (0), and cut into windows in order. The stream is split by position:
    - the first 70k tokens per corpus: the poles;
    - the next 35k (70k to 105k): the held-out text for scoring;
    - the next 200k (105k to 305k): the training text of the existing fit.
  - Other training text comes from later slices of the same stream: 305k to 505k, and 505k to 705k per corpus.
  - Not `text.seed: 1`: it reshuffles the whole stream, so its training windows could hold documents of the held-out slice.
- The start band (p5/p95) is fixed, so there is no initialisation seed.

## Runs

All with the poles, start band (p5/p95) and median of `goodfire-learned-thresholds/poles_qwen1`, `lambda` 2, eps 0.05, lr 0.01, one epoch.

| group | layers | runs | what varies |
|---|---|---|---|
| A: batch order | 24 to 31 | seeds 0, 1, 2, 3, 4 | batch order; seed 0 is the existing `train_k24_lambda2` |
| B: text | 24 to 31 | slices at 105k, 305k, 505k | the training windows; 105k is the existing `train_k24_lambda2` |
| C: batch order, all layers | 0 to 31 | seeds 0, 1, 2 | batch order; seed 0 is the existing `train_k0_lambda2` |
| D: text, all layers | 0 to 31 | slices at 105k, 305k, 505k | the training windows; 105k is the existing `train_k0_lambda2` |

- 10 new training runs (A 4, B 2, C 2, D 2), about 2 to 3 minutes each on the H200. Each is scored on the held-out text (`scripts/ablation.py`).

## Measures

### 1. Frontier spread

- Per group: the standard deviation and the min to max of active share, KL per position and loss change on held-out text.
- The unit is the gap to p3/p97: KL of p3/p97 minus KL of the learned band (seed 0), at the same layers.
  - k = 24: 0.225 - 0.046 = 0.179. k = 0: 1.249 - 0.159 = 1.090.
- The spread of KL is reported as a share of that gap. Comparable: the spread is a small share of the gap.

### 2. Thresholds per neuron

- Offsets in units of the neuron's start width `w = p95 - p5`: `d_lo = (lo - p5) / w`, `d_hi = (hi - p95) / w`.
- Per neuron, across the runs of a group: the standard deviation of `d_lo` and of `d_hi`.
- Per layer: the median and 90th percentile of those standard deviations, and the correlation of `d_lo` (and `d_hi`) between each pair of runs.
- Unstable neurons: a standard deviation of `d_lo` or `d_hi` above 0.1.
  - 0.1 is about a quarter of a typical learned move (median `|d_lo|` is 0.36 at `lambda` 2, k = 24).
  - Report their count per layer, and list them with their offsets in each run.

## Code

- `compare_seeds.py` (new, in this folder): reads the thresholds and `ablation.json` of every run, and writes `stability.json` and a short table per group.
- CPU only. No library change.
- Configs are copies of `goodfire-learned-thresholds/train_k24_lambda2.yaml` (or `train_k0_lambda2.yaml`) with another `seed` or `skip_tokens`.

## Parked for later

- Why a neuron is unstable: its spread against how many tokens fall in its kernel, how far it moved, and its layer.
- Per-cell agreement of active cells on held-out text.
- A consensus band: the per-neuron median of the thresholds across seeds.
