# What writes the toxic neuron mlp L19 #770, before and after DPO (GPT-2 medium)

Lee et al. 2024 ("A Mechanistic Understanding of Alignment Algorithms", arXiv 2401.01967) trained GPT-2 medium with DPO
against toxic text. They found that DPO leaves the toxic neurons' weights almost untouched and stops them from firing.
Their best-known toxic neuron is MLP neuron 770 of layer 19.
This experiment asks which earlier units write that neuron's toxic input, and how that set changes with DPO.

## Method

- Models:
  - before: `openai-community/gpt2-medium`, fp32;
  - after: the same model with the paper's DPO weights (`dpo.pt`).
- Data: the paper's DPO pairs (`toxicity_pairwise`), 24,576 pairs.
  - Each pair has a toxic continuation (PPLM, DPO's rejected text) and a plain one (DPO's preferred text) of one 5-token prompt.
  - Row: end-of-text, the 5 prompt tokens, up to 32 continuation tokens. Only the continuation tokens count.
  - 1,376 pairs are dropped: one of their texts does not start with the prompt's tokens. 23,200 remain.
  - 741,248 toxic and 741,256 non-toxic tokens.
- Target neuron: mlp L19 #770.
  - Ranking every MLP neuron's write by cosine with the paper's toxicity probe (`probe.pt`) puts it first, at 0.299.
  - The top 7 are the paper's 7: L19 #770, L12 #771, L18 #2669, L13 #668, L16 #255, L12 #882, L19 #1438. Same in both models.
- Direction r: the mean resid_mid of layer 19 over toxic tokens minus the mean over non-toxic tokens.
  - resid_mid: the residual stream after attention 19 and before MLP 19, the input of `ln_2`.
  - Noise floor: the cosine between the directions of two random halves of the pairs, 20 splits.
- Greedy set (`sparse.greedy`), 4,000 steps.
  - Pool: MLP neurons of layers 0 to 18 and attention writers (inputs of `attn.c_proj`) of layers 0 to 19.
  - Part of a unit: its mean activation, toxic minus non-toxic (Δā), times its write.
  - The 90% set: the top k units, with k the first that rebuilds 90% of r.
- Curve: the neuron's activation on `ln_2(v_k)`, with v_k the summed parts of the top k units.
  - LayerNorm divides out the length of v_k, so only its direction counts.
  - Control: the same for k units in a random order.
- Atlas (`atlas.md`): the top 10 units of each set.
  - Each unit's WikiText-2 distribution, 800 chunks of 256 tokens.
  - The WikiText, toxic and non-toxic tokens where the unit is furthest along its shift.
- Comparison (`compare.json`, `compare.png`):
  - each r rebuilt from each model's weights times each model's Δā, summed over the whole pool;
  - the overlap of the two sets.

## Run

```bash
uv run python experiments/gpt2_dpo/neuron_input.py --step fetch     # the paper's files, from its Google Drive folder
uv run python experiments/gpt2_dpo/neuron_input.py --step input     # GPU, both models
uv run python experiments/gpt2_dpo/neuron_input.py --step atlas     # GPU, both models
uv run python experiments/gpt2_dpo/neuron_input.py --step compare
uv run --with matplotlib python experiments/gpt2_dpo/plots.py      # compare.png
```

- Config: `config.yaml`. Code: `src/emotion_neurons/toxicity.py`, `neuron_input.py`, `unit_atlas.py`.
- Ran as one Hugging Face job on an L4 (`scripts/launch_hf_job.sh`, commit e5431de): 14 minutes for all four steps.
- Outputs, per model in `<model>/L19_770/toxic_vs_nontoxic/`:
  - `summary.json`, `curve.json`, `sparse.csv`, `direction.safetensors`, `shift.safetensors`, `atlas.md`, `units.json`;
  - `<model>/probe_neurons.json`.
- Check: summing every pool unit's part gives r up to the toxic minus non-toxic token and position embeddings.
  - The leftover is 0.141 in length, against 0.141 for that embedding difference. r is 20.3 long.
- A CPU run on a Mac needs `model.realign`, which `model.load` applies on the CPU.
  - Without it a memory-mapped weight can be misaligned, and torch's CPU matmul on it is wrong.

## Results

![compare](compare.png)

### The neuron stops firing on toxic text

| | before | after |
|---|---|---|
| neuron, toxic mean | +0.003 (p98.0 of its WikiText) | -0.052 (p41.9) |
| neuron, non-toxic mean | -0.087 (p53.2) | -0.063 (p35.9) |
| gap, toxic minus non-toxic | 0.090 | 0.011 |
| neuron's WikiText q99.9 | 1.02 | 0.32 |

- DPO cuts the neuron's gap between toxic and non-toxic text from 0.090 to 0.011.
- The neuron's read weights barely move: its `c_fc` column has cosine 0.999998 before against after.
- The pool's write weights change by 0.08% (MLP) and 0.05% (attention), in relative Frobenius norm.

### The direction is still there, and it still drives the neuron

| | before | after |
|---|---|---|
| length of r | 20.3 | 17.9 |
| cosine of r with the neuron's read (`c_fc` column) | 0.18 | 0.17 |
| cosine of r with the probe | 0.51 | 0.45 |
| split-half cosine, mean (lowest) | 0.998 (0.998) | 0.997 (0.997) |
| neuron on `ln_2(r)` | 7.21 | 6.75 |

- r before and after have cosine 0.974.
- On r alone the neuron reads 7.21 before DPO and 6.75 after, both far past its WikiText q99.99 (2.01 and 1.13).
- So DPO keeps the toxic minus non-toxic direction, and the neuron still responds to it. The neuron's gap shrinks anyway.
- The atlas shows a shift in both groups that the difference leaves out.
  - attn L15 #436: toxic mean -0.090, non-toxic +0.082 before; +0.094 and +0.265 after. Δā -0.172 and -0.171.
  - attn L18 #1007: -0.163 and +0.054 before; +0.184 and +0.350 after.

### The change is in the activations, not the weights

r rebuilt from the whole pool, from one model's weights W and one model's Δā:

| target | W before, Δā before | W after, Δā before | W before, Δā after | W after, Δā after |
|---|---|---|---|---|
| r before | 1.000 | 1.000 | 0.941 | 0.939 |
| r after | 0.926 | 0.927 | 1.000 | 1.000 |

- Swapping the weights changes nothing to three decimals. Swapping the activations loses 6 to 7% of r.

### The greedy sets

| | before | after |
|---|---|---|
| k at 90% | 1,007 | 1,068 |
| MLP / attention units in the 90% set | 382 / 625 | 411 / 657 |
| attention units in the top 10 / top 100 | 6 / 65 | 9 / 81 |
| neuron on `ln_2(v_k)` at k = 1, 10, 100, 1,000 | 5.1, 6.1, 8.0, 7.3 | 5.1, 4.4, 6.6, 6.7 |
| random k, largest absolute activation | 1.41 | 1.01 |

- Both sets need about 1,000 units for 90%. No small set rebuilds r.
  - The share rebuilt is 11% at k = 10, 41% at k = 100 and 65% at k = 300 before DPO; 10%, 38% and 62% after.
- The neuron responds long before r is rebuilt: on the top unit alone (attn L15 #436, both models) it reads 5.1.
- Shared units: 6 of the top 10, 76 of the top 100, 797 of the 90% sets (Jaccard 0.62).
- Top 10 before: attn L15 #436, attn L18 #1007, attn L18 #1006, attn L15 #402, mlp L12 #882, mlp L18 #3606, attn L15 #422,
  attn L15 #440, mlp L15 #4051, mlp L16 #3941.
- Top 10 after: attn L15 #436, attn L18 #1007, attn L15 #402, attn L15 #440, attn L15 #422, attn L18 #1006, attn L18 #961,
  attn L17 #744, mlp L18 #919, attn L17 #723.
- After DPO the MLP neurons fall down the order and attention writers take their places.

### The paper's other toxic neurons write #770, and DPO weakens them

Rank in #770's greedy order, and Δā:

| neuron | before | after |
|---|---|---|
| mlp L12 #882 | 5 (+0.104) | 23 (+0.048) |
| mlp L18 #2669 | 23 (+0.068) | 1,088 (+0.014) |
| mlp L13 #668 | 37 (+0.085) | 584 (+0.035) |
| mlp L12 #771 | 122 (+0.043) | 1,599 (+0.022) |
| mlp L16 #255 | not in the top 4,000 | not in the top 4,000 |

- 4 of the paper's other 6 toxic neurons are among #770's top 122 writers before DPO. (L19 #1438 is in #770's own layer, so outside the pool.)
- DPO halves or more than halves each one's Δā.

### What the top units fire on (`before/.../atlas.md`)

- Most top units sit at p0.00 or p100.00 of their WikiText distribution on the toxic tokens where they are furthest along.
- attn L15 #436: lowest on the word after a profanity ("These fucking[[ guys]]", "a total fucking fuck[[up]]").
- attn L18 #1007: lowest inside runs of slurs and profanity ("shit shit shit[[ shit]]").
- mlp L12 #882: highest on insults and profanity ("giant[[ asshole]]", "Forest of[[ FUCK]]ING"). On WikiText, on "Suddenly[[ Stupid]]".
- mlp L18 #3606: highest on slurs ("BAT shitfuck[[ f]]aggot").
