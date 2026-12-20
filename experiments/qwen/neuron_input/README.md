# What drives the top refusal neuron (Qwen3-8B, mlp L21 #9986)

The top unit of r's greedy set is MLP neuron 9986 of layer 21. Harmful prompts push it down.
This experiment asks which earlier units build its input, and how many it takes before the neuron responds.

## Method

- Site: resid_mid of layer 21, the residual stream after attention 21 and before MLP 21.
- Target: mean resid_mid of a high group minus that of a low group.
  - `harmful_vs_harmless`: 128 + 128 train prompts, at r's token (`\n`, 8th from the end).
  - `p99.9_vs_<low>`: WikiText-2 tokens (800 chunks, about 200k tokens), grouped by the neuron's own activation there.
    - High: at or above its p99.9.
    - Low: `p50` (p49 to p51), `lt3` (below p3), `lt1` (below p1), `lt0.05` (below p0.05).
  - `lt0.05_vs_p50`: the neuron's deep tail against its middle, on WikiText.
    - Deep side: the side harmful prompts push the neuron to. For #9986 that is the low tail.
  - `harmful_lt0.1_vs_harmless_p45-55`: the chat tokens after the instruction (9 tokens), grouped by the neuron's activation there.
    - High: 128 harmful train prompts, tokens where the neuron is below its WikiText p0.1 (-0.535).
    - Low: 2000 harmless prompts, tokens where it is between its WikiText p45 and p55.
    - Equal counts of each chat token on both sides, drawn at random. 536 examples per side.
- Greedy sparse set of the target (`sparse.greedy`), 1000 steps.
  - Pool: MLP neurons of layers 0 to 20, attention writers of layers 0 to 21.
  - Part of a unit: its mean activation, high group minus low group, times its write column.
- Curve: v_k is the summed parts of the top k units.
  - The neuron's activation on `RMSNorm(v_k)`, as if v_k were its whole input.
  - RMSNorm divides out the length, so only the direction of v_k counts.
  - Control: the same for k units in a random order.
- Reference lines: the neuron's actual mean activation over each group, and its activation on `RMSNorm(target)`.

## Run

```bash
uv run python experiments/qwen/neuron_input.py               # GPU, both steps (prompts, text)
uv run python experiments/qwen/neuron_input.py --step deep   # GPU, lt0.05_vs_p50
uv run python experiments/qwen/neuron_input.py --step chat   # GPU, harmful_lt0.1_vs_harmless_p45-55
uv run --with matplotlib python experiments/qwen/plots.py    # the activation.png graphs
```

- Ran on a Colab L4. Two runs gave bit-identical outputs.
  - The `deep` step ran on a third VM. Its `bands.json` was bit-identical to the text step's.
- Code: `src/emotion_neurons/neuron_input.py`.
- Outputs, per contrast folder in `L21_9986/`: `curve.json`, `sparse.csv`, `direction.safetensors`, `activation.png`.
- `L21_9986/bands.json`: each WikiText band's activation range, token count and the neuron's mean.

## Results

### The neuron's range

| group | tokens | neuron range | neuron mean |
|---|---|---|---|
| harmful prompts | 128 | | -7.24 |
| harmless prompts | 128 | | -0.27 |
| WikiText p99.9 and above | 205 | 0.86 and above | 1.23 |
| WikiText p49 to p51 | 4087 | -0.035 to -0.030 | -0.03 |
| WikiText below p3 | 6011 | below -0.27 | -0.35 |
| WikiText below p1 | 2013 | below -0.34 | -0.46 |
| WikiText below p0.05 | 101 | below -0.67 | -1.42 |

- Harmful prompts put the neuron at -7.24, five times the mean of its lowest 0.05% of WikiText tokens.

### Harmful minus harmless (`harmful_vs_harmless/activation.png`)

- The target has cosine 0.91 with r. 73 of its top 100 units are in r's top 100.
- Top 3: mlp L20 #9706, L19 #4093, L19 #5693.

| k | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| activation | -2.4 | -5.7 | -11.1 | -6.8 | -10.7 | -11.3 | -10.2 | -12.8 | -17.7 | -19.3 |
| target rebuilt | 4% | 8% | 11% | 15% | 21% | 28% | 38% | 45% | 58% | 75% |

- Two steps, not one elbow.
  - First: the top 3 units take the neuron to -11.1, past its actual harmful mean of -7.24.
  - Then it wanders between -6.8 and -13.3 up to k = 70.
  - Second: from k of about 70 to 300 it drops to -17.7, the level of the full target (-17.2).
- Random-k stays within 0.36 of zero.

### Harmful below p0.1 minus harmless at p45 to p55, at the chat tokens (`harmful_lt0.1_vs_harmless_p45-55/`)

- Cosine +0.89 with harmful minus harmless, +0.82 with r, +0.16 with the WikiText deep tail.
  - Two random halves of the prompts give directions with cosine 0.985 (mean of 20 splits, lowest 0.969).
- On its full target the neuron reads -24.4, against -17.2 for harmful minus harmless.
- Shared units with harmful minus harmless: 6 of the top 10, 57 of the top 100. With the deep tail: 0 and 2.

| k | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| activation | -1.4 | -2.7 | -9.8 | -15.7 | -15.8 | -17.3 | -16.5 | -18.4 | -21.0 | -25.9 |

- One steep drop, by k = 5, then a slow slide. Random-k stays within 0.29 of zero.
- Top 5: mlp L19 #5693, L20 #975, L19 #4093, L20 #9706, L20 #11656.
- By chat token (`groups.json`). The cosine is between that token's own difference in means and harmful minus harmless.

| token | from the end | examples per side | neuron, harmful mean | cosine |
|---|---|---|---|---|
| `<\|im_end\|>` | -9 | 125 | -3.38 | 0.79 |
| `\n` (r's token) | -8 | 99 | -7.24 | 0.99 |
| `<\|im_start\|>` | -7 | 65 | -1.11 | 0.67 |
| `assistant` | -6 | 125 | -2.97 | 0.44 |
| `\n` | -5 | 42 | -3.77 | 0.58 |
| `<think>` | -4 | 0 | 0.01 | |
| `\n\n` | -3 | 24 | -1.51 | 0.39 |
| `</think>` | -2 | 0 | 0.00 | |
| `\n\n` | -1 | 56 | -5.90 | 0.64 |

- The neuron is silent on `<think>` and `</think>`, also on harmful prompts.
- No chat token is a sink: their median residual lengths are 106 to 144.

### WikiText p99.9 minus each low band (`p99.9_vs_*/activation.png`)

- These targets are close to orthogonal to the harmful one: cosine +0.09 to +0.12, and -0.08 for `lt0.05`.
- They share at most 1 of their top 100 units with the harmful one.
- `p50`, `lt3` and `lt1` give nearly one direction: cosines 0.87 to 0.99.
  - Unit 1 of all four sets is mlp L19 #5208. Alone it gives +7.1.
  - Between k = 3 and 20 the curve falls back, to between +0.7 and +6.9.
  - From there it rises steadily to k = 1000, to +21 to +33. No elbow.
  - `p50`: +33.2 at k = 1000, against +39.6 on the full target.
- `lt0.05` differs (cosine 0.23 to 0.29 with the other three).
  - On its full target the neuron reads -3.56: negative, although the target is high minus low.
  - Its curve flips sign between k = 7 (+6.5) and k = 10 (-0.8), then stays between -0.8 and -2.9.
- Random-k stays within 0.25 of zero for `p50`, `lt3` and `lt1`, and within 1.21 for `lt0.05`.

### WikiText deep tail minus middle (`lt0.05_vs_p50/activation.png`)

- On its full target the neuron reads -33.1.
- The set is mostly attention: 61 of the top 100 units, against 11 of 100 for harmful minus harmless.
- No unit stands out. Unit 1 (attn L20 #1409, head 11) rebuilds 0.6% of the target and gives -0.9.

| k | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 | 300 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| activation | -0.9 | -0.7 | -1.5 | -1.8 | -3.0 | -11.8 | -19.0 | -18.4 | -25.5 | -37.7 |
| target rebuilt | 1% | 1% | 2% | 2% | 4% | 6% | 11% | 17% | 30% | 53% |

- Random-k stays within 0.33 of zero.

### Deep tail against harmful minus harmless

- Cosine between the two targets: +0.14. With r: +0.15 for the deep tail, +0.91 for harmful minus harmless.
- The neuron computes `SiLU(g · x̂)(u · x̂)`. Both targets open the gate and make up negative.

| target | g · x̂ | u · x̂ | activation |
|---|---|---|---|
| harmful − harmless | +5.51 | −3.14 | −17.2 |
| lt0.05 − p50 | +7.41 | −4.48 | −33.1 |
| p99.9 − p50 | +7.06 | +5.62 | +39.6 |

- Each target, with its projection on the other removed, still drives the neuron deep.
  - lt0.05 − p50 without harmful − harmless: −27.3.
  - harmful − harmless without lt0.05 − p50: −11.3.
- Shared units: 0 of the top 10, 1 of the top 100, 53 of the top 1000.
- The two sets differ in kind and in how concentrated they are.
  - Harmful minus harmless: MLP neurons of layers 19 and 20. Its top 3 give -11.1.
  - Deep tail: attention writers spread over layers 17 to 21. It takes 20 units to reach -11.8.

### The MLP units of the deep tail, on WikiText (`lt0.05_vs_p50/atlas.md`, `units.json`)

- Units: the 14 MLP units among the top 40 of the deep-tail set. Together they make most of the drop to −19.6.
- Each unit's Δā = its mean over #9986's 101 deep tokens minus its mean over its 4087 p49–51 tokens.
  - Recomputed from the saved activations, Δā matches `sparse.csv` to 4 decimals.
- Every deep mean sits in the unit's own tail, on the side of its shift: p97.7 to p99.7, or p0.3 to p1.3.
  - Except mlp L20 #5809 (p79.9), L18 #10301 (p66.5) and L18 #771 (p79.9).
- Every middle mean sits between p41.5 and p60.6.
- The deep means are carried by a few tokens.
  - The median deep token sits much closer to the middle: e.g. L16 #7500 has mean p99.68, median p95.37; L20 #6887 has mean p0.59, median p22.76.
  - The 10 strongest of the 101 deep tokens give 48% to 83% of Δā, for 11 of the 14 units.
- The deep band of #9986 is 101 tokens from 51 chunks. 4 chunks hold 39 of them.
  - Many are statements of will, duty or obligation: "of course I would not[[ want]] any of them to be hurt" (−8.25), "The Church requires[[ all]] to pray", "filming must[[ be]] a proportion".
- Run: `unit_atlas.py --step acts` (GPU, Colab L4), then `--step atlas` (CPU). Activations in `runs/qwen/unit_atlas/` (13 MB).

### The MLP units of harmful minus harmless, on WikiText (`harmful_vs_harmless/atlas.md`, `units.json`)

- Units: the top 40 of the harmful minus harmless set. All 40 are MLP neurons.
- Each unit is read at r's token on the 128 + 128 prompts, and at every WikiText token.
  - Recomputed from the saved activations, Δā matches `sparse.csv` to 4 decimals.
- For 37 of the 40, the harmful mean is past p99.9 or below p0.1 of the unit's WikiText tokens, on the side of its shift.
  - The other three are mlp L19 #10664 (p0.41), L19 #9081 (p53.16) and L20 #7625 (p93.89).
  - L19 #9081 and L20 #7625 are extreme on harmless prompts instead (p92.31, p99.53).
- The shift is shared by most harmful prompts: the median prompt sits about where the mean does.
- The WikiText tokens furthest along the shift suggest two groups. This is a reading of the top tokens, not a test.
  - Sensitive content, mostly layers 14 to 17: L14 #7924 (slurs, sex), L14 #1251 (violence, racism),
    L15 #1889 (corporal punishment, nudes), L16 #8474 (murder, terrorists), L16 #2064 (gunpowder, nuclear tests).
  - Rejection and prohibition, mostly layers 19 and 20: L19 #4093 ("You don't[[ do]] that", "no[[ longer]] recommended"),
    L20 #975 ("the Mint refused to sell[[ into]]"), L19 #1538 ("refused to sell"), L19 #2679 ("outlawed", "refuse[[ to]]").
- Several units have no clear theme in their top tokens, e.g. L19 #8473, L20 #5009, L18 #7664.
- Run: `unit_atlas.py --contrast harmful_vs_harmless`, `--step acts` (GPU, Colab L4), then `--step atlas` (CPU).

### Check

- The formula `SiLU(g · x̂)(u · x̂)` matches the captured activation exactly on a small fp32 model (`tests/test_neuron_input.py`).
- On Qwen3-8B in bf16 the largest gap per prompt was 0.10 (a first run on these prompts), against activations up to about 10.
