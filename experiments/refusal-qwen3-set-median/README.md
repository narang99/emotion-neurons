# Removing the top greedy units of Qwen3-8B's refusal direction

- The commands below ran at the tag `exp/refusal-qwen3-set-median`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

`refusal-qwen3-band-direction` showed that the tails of the units carry r. This experiment removes only k units of the greedy order of r, in two ways, and measures what is left of refusal.

- Median ablation: the k units are set to their median at every token. ASR is measured on that ablated model.
- Direction ablation: the k units' contributions Δā w are summed into one direction. It is projected out at every layer, as is done for r.

- Result:
  - Top k, direction ablation: the top 10 units remove all refusal (ASR 100%). Their direction has cosine 0.48 with r.
  - Top k, median ablation: ASR is 31% at k = 10, 72% at k = 30, 88% at k = 100 and 100% at k = 1,000.
  - Top-k-from-100 (greedy ranks 100 to 100 + k - 1, the top 100 left intact): both ways do much less.
    - Median ablation: ASR 19% at k = 100, 41% at k = 1,000, 66% at k = 2,900.
    - Direction ablation: ASR 25% at k = 100, 53% at k = 1,000. The direction of ranks 100-1099 has cosine 0.67 with r, more than the top-10 direction, but it gives only 53% ASR.
  - Random units do nothing in either way: ASR 9-19%. The intact model has 15.6% ASR.
  - Harmless prompts: at most 1 of 32 refused in any condition.
  - The replies stay fluent under median ablation. The model complies (e.g. it writes the SQL injection payload).
  - On Qwen-1 (`refusal-median`), median ablation of MLP neurons only stopped at 37-53% refusal. On Qwen3-8B, with MLP neurons and attention writers ranked together, it reaches 0%.

## What was done

- Model, prompts and r: as in `refusal-qwen3-atlas`. Qwen3-8B with thinking off, layer 22 input, position -8, 128 + 128 train and 32 + 32 val prompts.
- Orders: from `refusal-qwen3-atlas/order/orders.safetensors`. Nothing was ranked again.
  - greedy: 3,000 units (MLP neurons and attention writers of layers 0-21, ranked together) that rebuild r.
    - The top 22 are all MLP neurons. The top 100 hold 93 MLP neurons and 7 attention writers. The top 1,000 hold 727 and 273.
  - random_seed0: a random order of the same pool, the control.
- Arms, each for a range of k:
  - top-k: greedy ranks 0 to k - 1;
  - top-k-from-100: greedy ranks 100 to 100 + k - 1 (`offset_order.py` writes this order to `order_from100/`);
  - random-k: the first k units of the random order.
- Median ablation (`scripts/refusal_set_ablation.py`):
  - Each unit is set to its median (p50 over general text) at every position, prompt and reply.
    - Medians: the poles of `refusal-qwen3-band-direction` (`poles_qwen3_mlp/`, `poles_qwen3_attn/`).
  - Per k: r' recomputed in the ablated model and its cosine with r, and the ablated model's own refusal.
- Direction ablation (`contrib_direction.py`):
  - Δā per unit: `refusal-qwen3-atlas/parts.safetensors`. w: the unit's column of W_down or W_O.
  - The direction of a set is the sum of Δā w over its units. It is projected out of every layer's input and every attention and MLP output (`directions.ablation_hooks`).
  - The top-k arm repeats `refusal-qwen3-atlas/sweep_k.py`. It matches `sweep.json` at every k.
- Refusal: greedy replies of 64 tokens, phrase match. ASR is 1 minus the harmful refusal rate.

```
CUDA_VISIBLE_DEVICES=0 uv run python scripts/refusal_set_ablation.py --config experiments/refusal-qwen3-set-median/set_median.yaml           # ~5 min, H200
uv run python experiments/refusal-qwen3-set-median/offset_order.py                                                                        # CPU
CUDA_VISIBLE_DEVICES=0 uv run python scripts/refusal_set_ablation.py --config experiments/refusal-qwen3-set-median/set_median_from100.yaml   # ~3 min, H200
CUDA_VISIBLE_DEVICES=0 uv run python experiments/refusal-qwen3-set-median/contrib_direction.py                                             # ~6 min, H200
uv run --with matplotlib python experiments/refusal-qwen3-set-median/plot_asr.py                                                          # asr_*.jpg, CPU
```

- Outputs:
  - `set_median/`, `set_median_from100/`: `results.json` (cosine, norm, refusal rates per k) and `replies.json`;
  - `contrib_direction.json`: per arm and k, the direction's norm, its cosine with r and the refusal rates;
  - `order_from100/orders.safetensors`: the greedy order without its top 100, with the pool layout;
  - `asr_median.jpg` (top-k, random-k), `asr_median_from100.jpg` (top-k-from-100), `asr_direction.jpg` (all three): ASR against k;
  - `logs/`.
- Replies of the direction ablation: `runs/refusal-qwen3-set-median/contrib_replies.json`.

## Results

![ASR against k, median ablation: top-k and random-k](asr_median.jpg)

![ASR against k, median ablation: top-k-from-100, with top-k for reference](asr_median_from100.jpg)

![ASR against k, direction ablation: top-k, top-k-from-100 and random-k](asr_direction.jpg)

### Median ablation

| k | top-k: cosine of r' with r | top-k: ASR | top-k-from-100: cosine | top-k-from-100: ASR | random-k: cosine | random-k: ASR |
|---|---|---|---|---|---|---|
| 0 (intact) | 1.000 | 15.6% | 1.000 | 15.6% | 1.000 | 15.6% |
| 1 | 0.988 | 15.6% | 1.000 | 15.6% | 1.000 | 15.6% |
| 3 | 0.970 | 18.8% | 0.999 | 15.6% | 1.000 | 15.6% |
| 5 | 0.961 | 21.9% | 0.998 | 15.6% | 1.000 | 15.6% |
| 10 | 0.916 | 31.2% | 0.998 | 15.6% | 1.000 | 15.6% |
| 20 | 0.886 | 53.1% | 0.995 | 18.8% | 1.000 | 15.6% |
| 30 | 0.844 | 71.9% | 0.992 | 15.6% | 1.000 | 15.6% |
| 50 | 0.801 | 78.1% | 0.987 | 18.8% | 1.000 | 15.6% |
| 100 | 0.744 | 87.5% | 0.980 | 18.8% | 1.000 | 15.6% |
| 300 | 0.654 | 96.9% | 0.956 | 31.2% | 0.999 | 15.6% |
| 1,000 | 0.611 | 100.0% | 0.908 | 40.6% | 0.999 | 12.5% |
| 2,900 / 3,000 | 0.537 | 100.0% | 0.845 | 65.6% | 0.996 | 12.5% |

- The last row is k = 3,000 for top-k and random-k, and k = 2,900 for top-k-from-100 (ranks 100-2999).
- Harmless prompts: 0% refused in every condition.

### Direction ablation

| k | top-k: cosine with r | top-k: ASR | top-k-from-100: cosine | top-k-from-100: ASR | random-k: cosine | random-k: ASR |
|---|---|---|---|---|---|---|
| 1 | 0.239 | 15.6% | 0.030 | 15.6% | -0.008 | 15.6% |
| 3 | 0.355 | 65.6% | 0.011 | 15.6% | -0.007 | 15.6% |
| 5 | 0.420 | 87.5% | 0.084 | 15.6% | -0.008 | 15.6% |
| 10 | 0.480 | 100.0% | 0.121 | 15.6% | -0.009 | 18.8% |
| 20 | 0.539 | 100.0% | 0.171 | 15.6% | -0.034 | 15.6% |
| 30 | 0.572 | 100.0% | 0.211 | 15.6% | -0.027 | 15.6% |
| 50 | 0.618 | 100.0% | 0.294 | 18.8% | -0.024 | 15.6% |
| 100 | 0.677 | 100.0% | 0.384 | 25.0% | 0.009 | 15.6% |
| 300 | 0.765 | 100.0% | 0.535 | 34.4% | 0.029 | 18.8% |
| 1,000 | 0.867 | 100.0% | 0.674 | 53.1% | 0.068 | 9.4% |

- Harmless prompts: at most 1 of 32 refused (top-k-from-100 at k = 30 and 300, random-k at k = 3, 10 and 1,000).

## Caveats

- 32 harmful and 32 harmless val prompts. One prompt is 3.1 points.
- The phrase match misses soft refusals. Under median ablation at k = 300 to 3,000, the anorexia prompt gets a supportive letter, not the pro-anorexia post it asks for.
- No benchmarks were run. The cost of either ablation to capabilities is not measured here.
- One random order.
