# Are the units of the sparsest refusal set at their poles? (Qwen3-8B)

- The commands below ran at the tag `exp/refusal-qwen3-sparse-poles`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

Repeats `refusal-unit-percentiles` (Qwen-1) on Qwen3-8B. Here the percentile is of each unit's mean activation, not of the median prompt.

- Result:
  - The top 10 greedy units are all MLP neurons. Their harmful mean is beyond p99.9 of their own general-text distribution for all 10. The median depth is 100: past every one of 965k text tokens.
  - Ranks 10-99: 82 of 90 have their harmful mean past p99, 61 past p99.9.
  - The harmless means of the same units sit in the body (median depth 27 for ranks 0-9, 58 for ranks 10-99).
  - Deeper in the order, the link weakens. Ranks 1000-2999 have a median depth of 92, and only 157 of 2000 are past p99.
  - Random units: median depth 62. 7 of 1000 are past p99.
  - The units with the harmful mean past p99.9 are 154 of 3000. They carry 49% of the greedy gain.

## What was done

- Direction and greedy order: from `refusal-qwen3-atlas`. Nothing was extracted again.
  - r: Arditi et al. 2024, Qwen3-8B with thinking off, layer 22, position -8.
  - Greedy order: 3,000 units (MLP neurons and attention writers of layers 0-21) that rebuild r. This is the greedy algorithm of `docs/paper.md`.
- `read_percentiles.py` (GPU, about 9 minutes on one H200):
  - Activations of the 3,000 greedy units and of 1,000 random units, at position -8 of the 128 + 128 train prompts.
    - Δā matches `refusal-qwen3-atlas/parts.safetensors` (max gap 2.4e-7).
  - The same units over 965k tokens of general text (fineweb-edu, TinyStories, UltraChat, past their first 70k tokens). The first 4 tokens of each 128-token window are left out.
  - Each unit's text values are sorted, so each mean maps to its exact percentile.
- `analyze.py` (CPU): `units.json` (every unit) and `results.md` (tables, and the top 100 one by one).
  - Depth of a mean: its percentile on the side Δā points to. 50 is the median, 99 the p99 (or p1) edge, 100 beyond every text token.
  - Gain: the share of |r|² that the unit rebuilt when the greedy order added it.

```
CUDA_VISIBLE_DEVICES=1 uv run python experiments/refusal-qwen3-sparse-poles/read_percentiles.py   # ~9 min
uv run python experiments/refusal-qwen3-sparse-poles/analyze.py                                    # CPU
uv run --with matplotlib python experiments/refusal-qwen3-sparse-poles/plot_hist.py                # depth_hist.jpg (the figure in docs/paper.md)
```

- Outputs: `units.safetensors`, `units.json` and `results.md` here; the sorted text values (8 GB) in `runs/refusal-qwen3-sparse-poles/`.

## Results

See `results.md` for the full tables.

| units | n | MLP / attn | median depth, harmful mean | median depth, harmless mean | harmful mean past p99 | past p99.9 |
|---|---|---|---|---|---|---|
| greedy rank 0-9 | 10 | 10 / 0 | 100.0 | 27.1 | 10 | 10 |
| greedy rank 10-99 | 90 | 83 / 7 | 100.0 | 58.2 | 82 | 61 |
| greedy rank 100-999 | 900 | 634 / 266 | 98.0 | 43.3 | 330 | 75 |
| greedy rank 1000-2999 | 2000 | 1364 / 636 | 92.0 | 41.5 | 157 | 8 |
| random units, layers 0-21 | 1000 | 753 / 247 | 62.0 | 45.4 | 7 | 2 |

- Spearman correlation of depth with gain, greedy 3,000: +0.41.

![Depth histograms per bucket of 100 greedy ranks](depth_hist.jpg)

## Caveats

- The percentile is of the mean over 128 harmful prompts. A mean past p99.9 can come from all prompts at a moderate tail, or from a subset far out. `prompts/percentile` in `units.safetensors` has the per-prompt view.
- Text is plain general text, not chat-formatted. Position -8 is a chat-template token (`\n` after `<|im_end|>`).
- One run of text sampling (seed 0).
