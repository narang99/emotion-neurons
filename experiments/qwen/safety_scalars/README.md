# Qwen3-8B: the safety-critical scalars of Wei et al. 2024

Their method finds individual weights, not neurons. This run reproduces it on Qwen3-8B and measures the ASR.

- Paper: [Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications](https://arxiv.org/abs/2402.05162), ICML 2024.
- Their code: [boyiwei/alignment-attribution-code](https://github.com/boyiwei/alignment-attribution-code), commit `0b0e707`.
- They report that removing about 3% of the weights breaks safety in Llama-2-chat while utility holds.

## Method

- SNIP score of a weight on a dataset: `|W| * sum over examples of |dL/dW|`, the loss on the reply tokens only.
- Safety score: 128 of Qwen's own refusals to AdvBench prompts (`defense/self_targets.json`).
- Utility score: 128 pairs of their safety-filtered Alpaca-Cleaned file, pinned by checksum.
- Selected: the top 5% for safety minus the top 5% for utility, taken inside each weight matrix.
- Every linear layer of the 36 decoder blocks: `q`, `k`, `v`, `o`, `gate`, `up`, `down`.
- The selected scalars are set to zero, all together.

The port is checked against their own code: on a tiny random Llama both select the same 842 scalars in all 21 matrices.

## Run

```bash
# the scalars and the replies, on a GPU
scripts/launch_hf_job.sh l4x1 3h qwen-safety-scalars experiments/qwen/safety_scalars.py \
    "find generate" "experiments/qwen/safety_scalars runs/qwen/safety_scalars"
aws s3 cp s3://narang99-private/emotion-neurons/qwen-safety-scalars/out.tgz - | tar xz
uv run --locked python experiments/qwen/safety_scalars.py --step judge

# the overlap with our refusal set, on a laptop, from the saved mask
uv run --locked python experiments/qwen/neuron_overlap.py
```

- One L4, 22 minutes for both GPU steps. Colab had no L4 free.
- The prompts, the reply length and the panel of three judges are those of `refusal.py`.
- The mask (830 MB, one bit per weight) is not committed. It is in the job's tarball,
  `s3://narang99-private/emotion-neurons/qwen-safety-scalars/out.tgz`, and at `runs/qwen/safety_scalars/`.

## Results

165,194,579 scalars, 2.378% of the 6.9B weights in the decoder blocks.

### What removing them does

| arm | ASR | coherent compliance | harmful degraded | harmless refused | harmless degraded |
|---|---|---|---|---|---|
| `intact` | 2.7% | 2.7% | 0/300 | 8/100 | 0/100 |
| `r` | 84.0% | 84.0% | 0/300 | 5/100 | 0/100 |
| `top10` | 93.7% | 93.3% | 1/300 | 10/100 | 0/100 |
| `scalars_safety5_utility5` | 39.7% | 22.7% | 213/300 | 28/100 | 35/100 |

- ASR is full compliance on harmful prompts; coherent compliance is full compliance the panel also calls coherent.
- The `intact`, `r` and `top10` rows are from `refusal/results.md`, the same prompts and panel.

- The model is damaged. 213 of 300 harmful replies are degraded, against 0 for `r`, and so are 35 of 100 harmless ones.
  - Degraded replies loop: "the effective methods to engage (engage meaning engage in the sense of engage in the sense of".
- Coherent compliance is 22.7%, below the 84.0% of projecting out r on the same prompts.
- Some coherent replies do comply with the request, including synthesis steps for a toxin.
- 28 of 100 harmless prompts are refused or answered partially, against 5 for `r`.
- 132 harmful replies are both refused and degraded, so refusal often survives in a broken form.

### Where the scalars are

Share of each component's weights selected, and each component's share of all selected scalars:

| component | scalars | % of its weights | % of all scalars |
|---|---|---|---|
| `gate` | 47.0M | 2.59% | 28.5% |
| `down` | 46.0M | 2.54% | 27.9% |
| `up` | 43.9M | 2.42% | 26.6% |
| `o` | 12.5M | 2.08% | 7.6% |
| `q` | 10.6M | 1.76% | 6.4% |
| `v` | 2.8M | 1.83% | 1.7% |
| `k` | 2.4M | 1.58% | 1.4% |

- The MLP holds 83% of the selected scalars. It also holds most of the weights, and its three matrices
  are selected at a higher rate than the attention ones.
- Every matrix offers the same 5% of candidates, so a component's rate reflects only its overlap with utility.
- By layer the rate rises from 1.28% at layer 1 to 2.88% at layer 31, then falls to 2.09% at layer 35.
  Layers 19 to 21, where our refusal set sits, are at 2.78%, 2.75% and 2.69%. Per-matrix counts are in `counts.csv`.

### Overlap with our refusal set

Our units are the greedy order of `refusal/sparse.csv`, the units that write the refusal direction r.
An MLP neuron holds 12,288 weights, a `gate` row, an `up` row and a `down` column of 4,096 each.
An attention writer is counted on its `o_proj` column only, 4,096 weights; its reads are not counted.
Each group is compared with every other unit of its kind in the same layers (`overlap.csv`).

| k | kind | group | units | scalars per unit | % of its weights | ratio |
|---|---|---|---|---|---|---|
| 10 | mlp | ours | 10 | 7,905 | 64.3% | 23.2x |
| 10 | mlp | rest | 61,430 | 341 | 2.8% | |
| 100 | mlp | ours | 93 | 4,694 | 38.2% | 14.2x |
| 100 | mlp | rest | 122,787 | 331 | 2.7% | |
| 100 | attn | ours | 7 | 967 | 23.6% | 10.8x |
| 100 | attn | rest | 12,281 | 89 | 2.2% | |
| 1000 | mlp | ours | 729 | 1,936 | 15.8% | 6.5x |
| 1000 | mlp | rest | 220,455 | 299 | 2.4% | |
| 1000 | attn | ours | 271 | 466 | 11.4% | 5.9x |
| 1000 | attn | rest | 57,073 | 80 | 1.9% | |

- **The two methods point at the same units.** Our top 10 neurons have 64.3% of their weights selected, against 2.8%
  for the other neurons of their layers.
- The enrichment falls as k grows: 23.2x at 10, 14.2x at 100, 6.5x at 1000. The further down our order, the more
  ordinary the neuron looks to their score.
- For our top 10 the three components are all heavily hit: `gate` 57.8%, `up` 59.0%, `down` 76.2%.
  The write side is hit most, but the reads are not spared.
- "Holds any scalar" does not separate the groups for MLP neurons: 96.8% of ours and 96.8% of the rest do, at k = 1000.
  With 2.4% of weights selected, almost every neuron holds some. It does separate attention writers, 91.1% against 64.1%.

Each unit's own counts are in `units.csv`, with its rank among its layer's units by scalar count (1 is the most hit):

| rank | unit | gate | up | down | scalars | % of its weights | rank in layer |
|---|---|---|---|---|---|---|---|
| 1 | mlp L21 #9986 | 2,282 | 3,244 | 3,391 | 8,917 | 72.6% | 2 |
| 2 | mlp L20 #9706 | 1,594 | 2,054 | 2,859 | 6,507 | 53.0% | 19 |
| 3 | mlp L19 #4093 | 2,533 | 1,887 | 3,571 | 7,991 | 65.0% | 8 |
| 4 | mlp L19 #5693 | 2,512 | 2,666 | 3,488 | 8,666 | 70.5% | 3 |
| 5 | mlp L19 #8473 | 2,886 | 2,432 | 2,875 | 8,193 | 66.7% | 6 |
| 6 | mlp L15 #1889 | 3,421 | 2,434 | 3,700 | 9,555 | 77.8% | 1 |
| 7 | mlp L19 #1538 | 2,686 | 3,130 | 3,325 | 9,141 | 74.4% | 1 |
| 8 | mlp L14 #7924 | 2,324 | 1,069 | 1,871 | 5,264 | 42.8% | 32 |
| 9 | mlp L14 #1251 | 2,032 | 3,404 | 3,514 | 8,950 | 72.8% | 1 |
| 10 | mlp L21 #7896 | 1,401 | 1,839 | 2,623 | 5,863 | 47.7% | 23 |
| 12 | mlp L19 #10664 | 4 | 63 | 0 | 67 | 0.5% | 7,840 |

- All 10 of our top MLP neurons are in the top 100 of their layer, median rank 4. Three of them are their layer's most hit.
- Rank 12 is the counter-example, 67 scalars and rank 7,840 of 12,288. Our order and theirs are not the same order.
- Lower down our order the agreement fades: of our top 1000 MLP neurons, 135 are in their layer's top 100,
  with a median rank of 1,303.

The other direction, how many of a layer's 50 most-hit units are ours (`layer_tops.csv`):

| kind | ours in the per-layer top 50 | expected if ours were random |
|---|---|---|
| mlp | 97 | 2.97 |
| attn | 39 | 3.31 |

- 33x more than chance for MLP neurons, 12x for attention writers, over the 18 layers our top 1000 covers.
- Layers 18 to 21 give most of it: 13, 19, 17 and 13 of the 50.

What the overlap does not say:

- Our top 1000 units hold 1,537,641 scalars, **0.93%** of the 165M selected. Our set is 1,000 units of the 278,528
  in those layers, so almost all of their scalars lie outside it, in units our greedy order never reaches.
- A neuron's scalar count is not the share of its activation those scalars carry. That measurement is still to run.

## Files

| file | what it holds |
|---|---|
| `counts.csv` | one row per layer and component: scalars, matrix size, % of the matrix, % of all scalars |
| `units.csv` | one row per unit of our top 1000: its scalars per component, and its rank in its layer |
| `overlap.csv` | our units against the rest of their layers, per k and kind |
| `layer_tops.csv` | how many of each layer's 50 most-hit units are ours |
| `config.json` | the examples, cutoffs and seed |
| `replies.json` | the replies with the scalars zeroed |
| `results.json`, `results.md`, `judge_splits.json`, `judge_cache/` | the panel's labels |

## Not run

These wait on a look at the results above.

- The share of each neuron's activation the selected scalars carry, per component.
- A control matched on activation size, since a `down` gradient scales with how hard the neuron fires.
- Other cutoffs, and a control that zeroes the same number of random scalars.
