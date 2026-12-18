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
uv run --with matplotlib python experiments/qwen/plots.py    # the activation.png graphs
```

- Ran on a Colab L4. Two runs gave bit-identical outputs.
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

### Check

- The formula `SiLU(g · x̂)(u · x̂)` matches the captured activation exactly on a small fp32 model (`tests/test_neuron_input.py`).
- On Qwen3-8B in bf16 the largest gap per prompt was 0.10 (a first run on these prompts), against activations up to about 10.
