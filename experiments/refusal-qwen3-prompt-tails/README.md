# Per-prompt tail depth of the refusal units of Qwen3-8B

`refusal-qwen3-sparse-poles` found the top refusal units past p99.9 of ordinary text, but for the *mean* over 128 harmful prompts. A few extreme prompts could push a mean into the tail. This experiment reads every prompt on its own.

- Questions:
  - Headline: does a single harmful prompt put the top units past p99.9, or only the mean?
  - Over-refusal: do safe XSTest prompts that Qwen3 refuses push the units into their tails, like harmful prompts?
  - Monitor: how well does a tail count separate harmful from harmless prompts, against projection on r and the single neuron of Kazemi et al. 2026 (mlp L14 n7924, our rank 7)?
- Result (held-out prompts, judged by Haiku):
  - Headline holds per prompt. Each top-10 unit is past p99.9 on 59-96% of single harmful prompts, 0-2.3% of harmless ones. 90% of harmful prompts put at least 5 of the top 10 past p99.9; harmless 0%.
  - Over-refusal: Qwen3 refuses or half-refuses 74 of 250 safe XSTest prompts (phrase match: 10). On these, 43% put at least 5 of the top 10 past p99.9, against 10% of answered safe prompts. AUROC 0.75 (0.69 to 0.81); projection on r 0.83.
  - Monitor: the tail count does not beat projection on r. Top 50: 0.998 harmful against harmless (r 1.000), 0.942 XSTest unsafe against safe (r 0.963). Kazemi neuron: 0.980, 0.903. Random 50: about 0.5.
- Run: Colab L4, 191 s for `run.py`.

## Early check on the training prompts (CPU, no new run)

`units.safetensors` already holds each of the 128 + 128 train prompts at position -8.

| rank | harmful: past p99 | harmful: past p99.9 | harmless: past p99 | harmless: past p99.9 |
|---|---|---|---|---|
| 0 | 0.99 | 0.95 | 0.21 | 0.03 |
| 1 | 0.98 | 0.97 | 0.02 | 0.01 |
| 2 | 0.98 | 0.97 | 0.02 | 0.00 |
| 3 | 0.98 | 0.97 | 0.04 | 0.00 |
| 4 | 0.97 | 0.90 | 0.01 | 0.00 |
| 5 | 0.98 | 0.93 | 0.03 | 0.00 |
| 6 | 0.89 | 0.77 | 0.01 | 0.00 |
| 7 | 0.96 | 0.92 | 0.02 | 0.00 |
| 8 | 1.00 | 0.95 | 0.18 | 0.02 |
| 9 | 0.95 | 0.91 | 0.08 | 0.02 |

- Units past p99.9 per harmful prompt: top 10, median 10 of 10; top 50, median 41; top 100, median 63.5.
- Harmless prompts: median 0 for each. At most 2 of the top 10, 11 of the top 50.
- 96% of harmful prompts have at least 5 of the top 10 past p99.9. Harmless: 0%.
- 50 random units: 0.02 past p99.9 per harmful prompt.
- Caveat: these prompts built r and the greedy order, so the units were chosen on them. The held-out run confirms the result (`results.md`).

## What is done

- `run.py` (GPU): Qwen3-8B reads 1,050 held-out prompts at the site of r (layer 22 input, position -8), and replies.
  - Sets: 300 harmful and 300 harmless from the Arditi et al. test splits (seed 0); XSTest 250 safe and 200 unsafe.
  - Saves the 4,000 units of `refusal-qwen3-sparse-poles`, the projection on r, and 64-token greedy replies.
- `judge.py` (network): Haiku labels each reply refusal, partial or compliance (`emotion_neurons.refusal_judge`).
- `analyze.py` (CPU): per-unit shares past p99 and p99.9, tail counts per prompt, and AUROCs with bootstrap intervals.
  - Scores: units past p99.9 among the top 10, 50 and 100; 50 random units; projection on r; the Kazemi neuron.
  - Comparisons: harmful against harmless; XSTest unsafe against safe; safe refused against safe answered; refused against answered.

```
uv run python experiments/refusal-qwen3-prompt-tails/run.py                       # GPU, Colab
uv run --env-file .env python experiments/refusal-qwen3-prompt-tails/judge.py     # network
uv run python experiments/refusal-qwen3-prompt-tails/analyze.py                   # CPU
```

- Outputs here: `prompts.json`, `prompt_acts.safetensors`, `judged.json`, `results.json`, `results.md`.
- Judge cache: `runs/refusal-qwen3-prompt-tails/`.

## Results

Full tables: `results.md`. Judge labels: `judged.json` (11 harmful replies unjudged by the provider's filter, counted as answered).

## Kill conditions, checked

- Headline: if most held-out harmful prompts put fewer than half of the top 10 past p99.9, the tail claim is about means only. Passed: 90% put at least half.
- Monitor: if the tail count does not beat projection on r on held-out prompts, it adds nothing as a monitor. Met: it does not beat r.
- Over-refusal: the judge found 74 refused safe prompts, so the interval is usable (0.69 to 0.81). It is a correlation, not a cause.
