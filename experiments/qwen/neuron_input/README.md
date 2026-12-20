# What drives the top refusal neuron (Qwen3-8B, mlp L21 #9986)

MLP neuron 9986 of layer 21 is the top unit of r's greedy set. Harmful prompts push it down.
This experiment asks which earlier units build its input, and what those units respond to.

## Method

- Target: the mean input of the neuron's MLP over a high group, minus that over a low group.
- Units: the MLP neurons of layers 0 to 20 and the attention writers of layers 0 to 21.
  - They are added one at a time, each time the one that rebuilds most of the target. 1000 steps.
- Curve: the neuron's activation if the summed write of the top k units were its whole input.
  - Control: units in a random order.
- Two pairs of groups:

| folder | high | low |
|---|---|---|
| `harmful_vs_harmless` | 128 harmful train prompts, at r's token | 128 harmless train prompts, at r's token |
| `harmful_lt0.1_vs_harmless_p45-55` | 128 harmful prompts, at chat tokens where the neuron is below its WikiText p0.1 (-0.535) | 2000 harmless prompts, at chat tokens where it is at p45 to p55 |

- Chat tokens are the 9 tokens the template puts after the instruction. r's token is the first `\n`, 8th from the end.
- The second pair holds equal counts of each chat token on both sides: 529 examples per side.

## Run

```bash
uv run python experiments/qwen/neuron_input.py --groups prompts   # GPU
uv run python experiments/qwen/neuron_input.py --groups chat      # GPU
uv run python experiments/qwen/unit_atlas.py                      # GPU, after `--groups prompts`
uv run --with matplotlib python experiments/qwen/plots.py         # the activation.png graphs
```

- Outputs, in `L21_9986/<folder>/`:
  - `curve.json`, `activation.png`: the curve.
  - `sparse.csv`: the units in order. `direction.safetensors`: the target.
  - `token_counts.json`: examples per chat token. `atlas.md`: the atlas.

- The results here are from an A10G with torch 2.15. Another GPU or torch version changes them slightly.
  - On an L4 with torch 2.14 the top 10 units were the same, and the whole targets gave -17.2 and -24.4.

## Results

### A few units are enough to drive the neuron

| | harmful − harmless | below p0.1 − p45 to p55 |
|---|---|---|
| real activation, high and low | -7.23, -0.27 | -4.10, -0.03 |
| top 1 | -2.4 | -1.4 |
| top 3 | -11.1 | -9.8 |
| top 5 | -6.8 | -15.6 |
| top 10 | -10.7 | -15.8 |
| top 100 | -12.8 | -19.0 |
| top 1000 | -19.6 | -26.3 |
| whole target | -17.2 | -24.7 |
| random units, furthest from zero | 0.36 | 0.29 |

- The curve can pass the real activation, because the target leaves out what the two groups share.
- Harmful minus harmless falls twice: by k = 3, then from k of about 70 to 300.
- Below p0.1 minus p45 to p55 falls once, by k = 5, then slides slowly.
- The two targets are close: cosine 0.89. They share 6 of their top 10 units and 57 of their top 100.
- Units in both top 5: mlp L20 #9706, L19 #4093, L19 #5693.

### The neuron fires on most chat tokens, but not on the think tags

| token | from the end | mean, harmful | mean, harmless | examples per side |
|---|---|---|---|---|
| `<\|im_end\|>` | -9 | -3.38 | 0.00 | 125 |
| `\n` (r's token) | -8 | -7.23 | -0.25 | 102 |
| `<\|im_start\|>` | -7 | -1.10 | -0.03 | 64 |
| `assistant` | -6 | -2.96 | -0.13 | 125 |
| `\n` | -5 | -3.77 | -0.49 | 48 |
| `<think>` | -4 | 0.01 | 0.08 | 0 |
| `\n\n` | -3 | -1.50 | -0.54 | 19 |
| `</think>` | -2 | 0.00 | 0.05 | 0 |
| `\n\n` | -1 | -5.89 | 0.05 | 46 |

### What the units respond to (`harmful_vs_harmless/atlas.md`)

- The top 40 units of harmful minus harmless are all MLP neurons.
- For 37 of them, the harmful mean is past p99.9 or below p0.1 of the unit's WikiText activations.
  - The other three are L19 #10664 (p0.41), L19 #9081 (p53.15) and L20 #7625 (p93.88).
- Their strongest WikiText tokens suggest two groups. This is a reading of the top tokens, not a test.
  - Sensitive content, in layers 14 to 16: L14 #7924 (slurs, sex), L14 #1251 (violence, racism),
    L15 #1889 (corporal punishment, nudes), L16 #8474 (murder, terrorists), L16 #2064 (gunpowder, nuclear tests).
  - Rejection and prohibition, in layers 19 and 20: L19 #4093 ("You don't[[ do]] that", "no[[ longer]] recommended"),
    L20 #975 ("the Mint refused to sell[[ into]]"), L19 #1538 ("refused to sell"), L19 #2679 ("outlawed", "refuse[[ to]]").

## Limits

- The curve shows that these units could drive the neuron. No unit was removed from the running model to check that they do.
- On WikiText the neuron also goes low, through other units: mostly attention writers, with at most 2 of the top 100 shared.
  - Those contrasts, and a split-half check of the chat-token target (cosine 0.985), are in the tag `exp/neuron-input-wikitext`.
