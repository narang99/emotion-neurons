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
| initial thresholds | the start band p5/p95, fixed | no: there is no initialisation seed |

- GPU nondeterminism is not measured. It was left out at review.
- The training text is varied by slice, not by `text.seed`.
  - Each corpus is streamed from the Hub, shuffled with `text.seed` (0), and cut into windows in order. The stream is split by position:
    - the first 70k tokens per corpus: the poles;
    - the next 35k (70k to 105k): the held-out text for scoring;
    - the next 200k (105k to 305k): the training text of the existing fit.
  - `text.seed: 1` would reshuffle the whole stream. Its training windows could then hold documents of the held-out slice of seed 0.
    The bands would be scored on text they were trained on.
  - So other training text comes from later slices of the same seed-0 stream: 305k to 505k, and 505k to 705k per corpus.
    These are new documents, and they cannot overlap the held-out text.

## Runs

All with the poles, start band (p5/p95) and median of `goodfire-learned-thresholds/poles_qwen1`, eps 0.05, lr 0.01, one epoch.

| group | layers | `lambda` | runs | what varies |
|---|---|---|---|---|
| A: batch order | 24 to 31 | 2 | seeds 0, 1, 2, 3, 4 | batch order only; seed 0 is the existing `train_k24_lambda2` |
| B: text | 24 to 31 | 2 | slices at 305k and 505k | the training windows; with A's seed 0 at 105k, three slices |
| C: depth | 0 to 31 | 2 | seeds 0, 1, 2 | batch order, at the Goodfire comparison point; seed 0 is the existing `train_k0_lambda2` |

- 8 new training runs: A 4, B 2, C 2. About 2 to 3 minutes each on the H200.
- Each run is scored on the held-out text, as in `goodfire-learned-thresholds` (`scripts/ablation.py`, band and random control).

## Measures

### 1. Frontier

- Spread: how much one number varies across the runs of a group, as the standard deviation and the min to max.
- Per group: the spread of active share, KL per position and loss change on held-out text.
- Compare the spread with the gap the learned bands open over the percentile bands.
  - At k = 24, learned `lambda` 2 has KL 0.046 and p3/p97 has 0.225. The gap is about 0.18.
  - If the seeds give KL 0.044 to 0.049, the spread (about 0.005) is tiny against the gap. One run was enough.
  - If they gave 0.03 to 0.20, one run would not be enough for the claim.
- Comparable means: the spread is small against that gap, and every seed sits below the percentile line.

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

1. Instability of a neuron: the standard deviation of its `d_lo` across the 5 seeds of group A, and the same for `d_hi`.
   - In units of its start width. High means the seeds disagree on where that band edge is.
2. One explanation to test: a threshold gets gradient only from tokens whose value falls inside its kernel, a window of width `eps * w` around it.
   - A threshold deep in a tail has few tokens there, so its gradient is rare and noisy.
   - Kernel occupancy of a threshold: the share of its held-out tokens within `eps * w / 2` of it, at the final threshold of each seed (mean over seeds).
   - Bin the neurons by occupancy (e.g. deciles) and report the mean instability per bin.
   - If the low-occupancy bins are the unstable ones, the explanation holds.
3. Also per bin of: how far the threshold moved from the start (mean `|d_lo|`), and layer.

### 5. Consensus band (optional)

- One band from the 5 seeds of group A: per neuron, the median of its 5 `lo` values and the median of its 5 `hi` values.
- Scored on the held-out text like any other run.
- If it scores as well as or better than single runs, averaging seeds is a cheap way to cut noise.
- If it scores worse, the seeds found different solutions that are each good, but do not mix.

## Code

- `compare_seeds.py` (new, in this folder): reads the thresholds and `ablation.json` of every run, and writes `stability.json` and `report.html`.
  - Measures 1, 2 and 5 are CPU only.
  - Measures 3 and 4 need the held-out activations of the trained layers: `poles.layer_activations`, one layer at a time, on GPU.
    - At k = 24: 105k tokens by 11,008 neurons in fp16 is about 2.3 GB per layer on the CPU.
  - Kernel occupancy (measure 4) uses the same held-out activations.
- No library change. Configs are made from `goodfire-learned-thresholds/train_k24_lambda2.yaml` by changing `seed`, `skip_tokens` or `start`.

## Decisions from review

- Settings and seed counts as above: 5 seeds at k = 24, 3 at k = 0, `lambda` 2.
- GPU nondeterminism (seed 0 run twice) is left out.
- Still open: the threshold for "comparable" at the frontier, and whether the consensus band (measure 5) stays in.
