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
scripts/launch_hf_job.sh l4x1 3h qwen-safety-scalars experiments/qwen/safety_scalars.py \
    "find generate" "experiments/qwen/safety_scalars runs/qwen/safety_scalars"
aws s3 cp s3://narang99-private/emotion-neurons/qwen-safety-scalars/out.tgz - | tar xz
uv run --locked python experiments/qwen/safety_scalars.py --step judge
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

## Files

| file | what it holds |
|---|---|
| `counts.csv` | one row per layer and component: scalars, matrix size, % of the matrix, % of all scalars |
| `config.json` | the examples, cutoffs and seed |
| `replies.json` | the replies with the scalars zeroed |
| `results.json`, `results.md`, `judge_splits.json`, `judge_cache/` | the panel's labels |

## Not run

These wait on a look at the results above.

- The comparison with our neuron set: scalars per neuron, ours against unselected.
- The share of each neuron's activation the selected scalars carry, per component.
- Other cutoffs, and a control that zeroes the same number of random scalars.
