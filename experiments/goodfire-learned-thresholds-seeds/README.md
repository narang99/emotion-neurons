# Learned band thresholds: stability across seeds

Issue #59. `goodfire-learned-thresholds` (#58) learned `lo` and `hi` per MLP neuron, one run per setting. This experiment asks how the thresholds change across random choices of the training run.

- The frontier is stable. Across seeds and training text, KL varies by about 0.1% of the gap to p3/p97.
- Most single thresholds are not. At the settings of #58 (lr 0.01, one epoch), a typical offset varies by 0.13 to 0.15 of the start width between seeds.
  - A minority of neurons carries a consistent signal: their moves agree across seeds (Pearson 0.75 to 0.9).
  - The rest drift: the KL barely depends on where their thresholds sit.
- More KL pressure (a lower `lambda`) does not fix this. A smaller lr does: the drift is a random walk of Adam steps.
  - lr 0.003 for 3 epochs: offsets move as far, with half the spread, a better frontier point, and pairwise Pearson 0.67 instead of 0.37.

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

### Added after the first results: the KL pressure and the step size

The first runs showed a stable frontier with unstable single thresholds. So the same test ran across the hyperparameters, at layers 24 to 31, batch-order seeds 0 to 2.

| group | runs | what varies |
|---|---|---|
| `lambda` 0.5, 1, 4, 8 | seed 0 is the run of #58; seeds 1 and 2 new | the weight of sparsity against KL |
| `lambda` 2 | the first three runs of group A | the reference |
| `lambda` 2, lr 0.003 | seed 0 is the run of #58; seeds 1 and 2 new | the step size |
| `lambda` 2, lr 0.003, 3 epochs | seeds 0, 1, 2, all new | the step size, with as much total movement as lr 0.01 for one epoch |

- 13 more training runs. The 3-epoch runs take about 6 minutes each.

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

- Two more summaries per group, added after the first results:
  - offset move: the median `|mean offset|` across neurons, so the spread can be read against how far thresholds moved;
  - signal: the share of neurons whose mean offset is more than twice their spread away from the layer median,
    and the pairwise Pearson of the 5% of neurons per layer that deviate most from the layer median.

## Run

On the local H200. Training runs 2 to 3 minutes (one epoch) or about 6 minutes (3 epochs); each score about 90s.

```
python scripts/train_bands.py --config experiments/goodfire-learned-thresholds-seeds/train_<run>.yaml
python scripts/ablation.py --config experiments/goodfire-learned-thresholds-seeds/ablation_<run>.yaml
python experiments/goodfire-learned-thresholds-seeds/compare_seeds.py
```

- `stability.json`: per group, the score of every run, the frontier spread, per-layer offset spreads and correlations, the unstable neurons (with the 50 most unstable listed).
- `logs/`: the output of every run.

## Results

| group | active | KL | KL spread (gap units) | offset spread (median) | offset move (median) | pairwise Pearson | signal share | top 5% Pearson | unstable share |
|---|---|---|---|---|---|---|---|---|---|
| A: batch order, layers 24 to 31 | 0.0499 | 0.0457 | 0.0008 | 0.141 | 0.375 | 0.371 | 0.090 | 0.805 | 0.944 |
| B: text, layers 24 to 31 | 0.0502 | 0.0456 | 0.0009 | 0.134 | 0.372 | 0.328 | 0.151 | 0.828 | 0.891 |
| C: batch order, layers 0 to 31 | 0.1137 | 0.1599 | 0.0006 | 0.148 | 0.105 | 0.169 | 0.124 | 0.773 | 0.924 |
| D: text, layers 0 to 31 | 0.1148 | 0.1585 | 0.0008 | 0.154 | 0.103 | 0.130 | 0.110 | 0.752 | 0.936 |
| `lambda` 0.5 | 0.0847 | 0.0289 | 0.0003 | 0.128 | 0.159 | 0.319 | 0.164 | 0.831 | 0.870 |
| `lambda` 1 | 0.0652 | 0.0360 | 0.0005 | 0.125 | 0.251 | 0.354 | 0.168 | 0.833 | 0.865 |
| `lambda` 2 | 0.0500 | 0.0456 | 0.0006 | 0.126 | 0.372 | 0.374 | 0.169 | 0.850 | 0.866 |
| `lambda` 4 | 0.0375 | 0.0591 | 0.0022 | 0.130 | 0.527 | 0.397 | 0.174 | 0.877 | 0.878 |
| `lambda` 8 | 0.0276 | 0.0783 | 0.0011 | 0.134 | 0.717 | 0.445 | 0.190 | 0.903 | 0.888 |
| `lambda` 2, lr 0.003 | 0.0672 | 0.0399 | 0.0006 | 0.039 | 0.168 | 0.659 | 0.295 | 0.910 | 0.049 |
| `lambda` 2, lr 0.003, 3 epochs | 0.0512 | 0.0433 | 0.0006 | 0.062 | 0.333 | 0.672 | 0.301 | 0.924 | 0.367 |

- Spreads and moves are offsets in units of the start width. Signal share and top 5% Pearson are for `d_lo`; `d_hi` gives the same.

### The frontier is stable

- KL spread is under 0.3% of the gap to p3/p97 in every group, and under 0.1% in A to D.
  - Layers 24 to 31, batch order: KL 0.0455 to 0.0459. Training text: 0.0454 to 0.0457.
  - All 32 layers: 0.1594 to 0.1606 (batch order), 0.1576 to 0.1594 (text).
- Active share agrees to 0.001. So one run is enough for a frontier claim.

### Single thresholds are not, at lr 0.01

- A typical neuron's offset varies by 0.13 to 0.15 of its start width between seeds, in every layer.
  - Pairwise Pearson over all neurons: 0.13 to 0.37. Higher only in the last layers (0.65 at layer 31, k = 24).
  - At all 32 layers the median move (0.105) is smaller than the spread (0.148): most offsets there are noise.
- A minority carries a signal. 9% to 15% of neurons move consistently away from their layer's typical move.
  - The 5% that deviate most agree across seeds: Pearson 0.75 to 0.83.
  - Example: layer 28, neuron 841 (`neuron_plots.py` of #58). `d_hi` is -0.52 to -0.71 in all 5 seeds.
  - A typical neuron (layer 28, neuron 4044): `d_hi` from +0.30 to +0.70.
- So the KL depends on a minority of neurons. The others sit where the KL is flat, and their thresholds drift.
- The drift fits a random walk of Adam steps: each step moves a threshold by about lr whatever its gradient,
  and 707 steps at lr 0.01 give about 0.27 of the width.
- The training text (B, D) does not change the picture: its spread is the same as batch order (A, C).

### More KL pressure does not help; a smaller step does

- Across `lambda` 0.5 to 8, the offset spread stays at 0.125 to 0.134. The KL weight does not set the noise.
  - Agreement rises a little with more sparsity pressure (Pearson 0.32 at `lambda` 0.5, 0.45 at 8), as the moves grow (0.16 to 0.72).
- lr 0.003 cuts the spread to 0.039 and the unstable share from 87% to 5%. Pearson 0.66, signal share 30%.
  - One epoch at lr 0.003 moves the thresholds less (median move 0.17), so its point sits nearer `lambda` 1 on the frontier.
- lr 0.003 for 3 epochs moves them as far as lr 0.01 for one (0.33 against 0.37), with half the spread (0.062 against 0.126).
  - Pearson 0.67 against 0.37; top 5% Pearson 0.92 against 0.85; unstable share 37% against 87%.
  - And a slightly better frontier point: KL 0.0433 at active share 0.051, against 0.0457 at 0.050.

### What this means

- Frontier claims (#58) stand on one run.
- Per-neuron claims need lr 0.003 with 3 epochs (or more), or a check against the seed spread.
  - #60 (which neurons change with refusal data) should use lr 0.003, 3 epochs, and count a change only above the spread.

## Code

- `compare_seeds.py` (new, in this folder): reads the thresholds and `ablation.json` of every run, and writes `stability.json` and a short table per group.
- CPU only. No library change.
- Configs are copies of `goodfire-learned-thresholds/train_k24_lambda2.yaml` (or `train_k0_lambda2.yaml`) with another `seed` or `skip_tokens`.

## Parked for later

- Why a neuron is unstable: its spread against how many tokens fall in its kernel, how far it moved, and its layer.
- Per-cell agreement of active cells on held-out text.
- A consensus band: the per-neuron median of the thresholds across seeds.
