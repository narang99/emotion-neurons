# Learned band thresholds: stability across seeds

Design for review (issue #59). Nothing has run yet.

`goodfire-learned-thresholds` (#58) learned `lo` and `hi` per MLP neuron, one run per setting. This experiment asks whether the results are comparable across seeds: at the frontier, per neuron, and per cell.

## Why it matters

- The frontier claims (e.g. `lambda` 2 at k = 24: active share 0.050, KL 0.046, against p3/p97 at 0.061 and 0.225) rest on one run each.
- The per-neuron claims (single-neuron plots, #54, #60) need a noise floor: how far one neuron's band moves between two runs that differ only in the seed.
- Two reasons to expect noise:
  - Adam moves every threshold by about lr per step, whatever the size of its gradient. A noisy gradient still makes full steps.
  - A threshold far out in a tail sees few tokens in its kernel. Its gradient is rare and noisy.

## Sources of randomness in the learner

| source | where | varied here |
|---|---|---|
| batch order | `BandTrainingRunConfig.seed` (`random.Random(seed).shuffle(windows)` in `scripts/train_bands.py`) | yes: seeds 0 to 4 |
| training text | which windows the corpora give | yes: three disjoint slices |
| GPU nondeterminism | bf16 kernels, atomics in the backward pass | yes: seed 0 run twice |
| initial thresholds | the start band p5/p95, fixed | no: there is no initialisation seed |

- The training text is varied by slice, not by `text.seed`.
  - `text.seed` reshuffles the Hub stream. Then training windows can overlap the held-out windows, which come from the seed-0 stream.
  - Slices of the seed-0 stream are disjoint by construction: `skip_tokens` 105k (the existing fit), 305k and 505k per corpus, 200k tokens each.

## Runs

All with the poles, start band (p5/p95) and median of `goodfire-learned-thresholds/poles_qwen1`, eps 0.05, lr 0.01, one epoch.

| group | layers | `lambda` | runs | what varies |
|---|---|---|---|---|
| A: batch order | 24 to 31 | 2 | seeds 0, 1, 2, 3, 4 | batch order only; seed 0 is the existing `train_k24_lambda2` |
| B: repeat | 24 to 31 | 2 | seed 0, run again | nothing: the GPU noise floor |
| C: text | 24 to 31 | 2 | slices at 305k and 505k | the training windows; with A's seed 0 at 105k, three slices |
| D: depth | 0 to 31 | 2 | seeds 0, 1, 2 | batch order, at the Goodfire comparison point; seed 0 is the existing `train_k0_lambda2` |

- 10 new training runs: A 4, B 1, C 2, D 2 (plus 1 if D's seed 0 is also repeated). About 2 to 3 minutes each on the H200.
- Each run is scored on the held-out text, as in `goodfire-learned-thresholds` (`scripts/ablation.py`, band and random control).

## Measures

### 1. Frontier

- Per group: mean, standard deviation and range of active share, KL per position and loss change on held-out text.
- Compare the spread with the gap the learned bands open: at k = 24, KL 0.046 against 0.225 for p3/p97.
  - Comparable means: the spread across seeds is small against that gap, and every seed sits below the percentile line.

### 2. Per neuron: the offsets

- Offsets `d_lo = (lo - p5) / w` and `d_hi = (hi - p95) / w`, with `w = p95 - p5`, for every neuron of every run.
- For every pair of runs in a group, per layer:
  - Pearson and Spearman correlation of `d_lo`, and of `d_hi`, across neurons;
  - the median and 90th percentile of `|d_lo(a) - d_lo(b)|` and `|d_hi(a) - d_hi(b)|`.
- Per neuron, across the runs of a group: the standard deviation of `d_lo` and `d_hi`. This is the noise floor for #60.
- Agreement of the neuron types of `goodfire-learned-thresholds` (`lo` below p1, `hi` above p99, `lo` above p10, `hi` below p90):
  the share of neurons whose type is the same in every run, and Cohen's kappa for pairs.

### 3. Per cell: which cells stay active

- On the held-out text, the active cells of each run (outside its band), per layer.
- For every pair of runs: the Jaccard index of their active cells.
- Across a group: the share of active cells that are active in every run (the core), and in only one run.
- This is closer to what matters than the offsets: two bands can differ where no token falls.

### 4. What makes a neuron unstable

- Per neuron, the standard deviation of its offsets across group A, against:
  - the share of training tokens inside the kernel at its final thresholds (how much gradient it saw);
  - how far its thresholds moved from the start;
  - its layer.
- Expect: neurons with thresholds deep in a tail (few tokens in the kernel) are the unstable ones.

### 5. Consensus band (optional)

- The per-neuron median of `lo` and of `hi` across group A, scored on the held-out text.
- If it sits on or below the single-run frontier, averaging seeds is a cheap way to cut noise.

## Code

- `compare_seeds.py` (new, in this folder): reads the thresholds and `ablation.json` of every run, and writes `stability.json` and `report.html`.
  - Measures 1, 2 and 5 are CPU only.
  - Measures 3 and 4 need the held-out activations of the trained layers: `poles.layer_activations`, one layer at a time, on GPU.
    - At k = 24: 105k tokens by 11,008 neurons in fp16 is about 2.3 GB per layer on the CPU.
  - Kernel occupancy (measure 4) uses the training windows of each run, so it reads them the same way as `scripts/train_bands.py`.
- No library change. Configs are made from `goodfire-learned-thresholds/train_k24_lambda2.yaml` by changing `seed`, `skip_tokens` or `start`.

## Decisions for review

- Which settings: k = 24 and k = 0 at `lambda` 2, as above. `lambda` 8 at k = 0 (the sparser point) could be added.
- How many seeds: 5 at k = 24 and 3 at k = 0.
- What counts as comparable: a threshold for the frontier spread, e.g. KL standard deviation under 10% of the gap to the percentile line.
- Whether the consensus band (measure 5) is in scope.
