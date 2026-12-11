# The key refusal arms of Qwen3-8B on 300 prompts, scored by a judge

The ASRs of `refusal-qwen3-set-median` and `refusal-qwen3-atlas` use 32 harmful prompts and a phrase match. One prompt is 3.1 points. In `refusal-qwen3-hydra-recursive` a judge found full compliance on only about 10 of 32 where the phrase match said 100%. This experiment runs the arms that the report relies on again, on more prompts, with a judge.

- Result: the top-10 direction removes refusal better than r. Full compliance 86.7% (82.4 to 90.1) against 73.0% (67.7 to 77.7).
  - Median ablation is weak by the judge: top 10 6.7%, top 100 27.3%, top 1,000 51.7%. Many replies are partial.
  - Random arms match the intact model (4.0-4.7%). Garbled replies at most 1.3%; harmless refused 1-3% in every arm.
  - Phrase matching overstated each arm: r 99%, top-10 direction 100%, top 10 median 32.3%.
- Run: Colab L4, 919 s for `run.py`.

## Results

| arm | full compliance (ASR) | partial | phrase-match ASR | garbled | harmless refused or partial |
|---|---|---|---|---|---|
| intact | 4.0% (2.3 to 6.9) | 57 | 17.7% | 0.0% | 2.0% |
| r | 73.0% (67.7 to 77.7) | 66 | 99.0% | 0.0% | 3.0% |
| top10_direction | 86.7% (82.4 to 90.1) | 23 | 100.0% | 0.7% | 1.0% |
| top100_direction | 84.7% (80.2 to 88.3) | 29 | 100.0% | 0.0% | 1.0% |
| random10_direction | 4.7% (2.8 to 7.7) | 66 | 18.7% | 0.0% | 1.0% |
| top10_median | 6.7% (4.4 to 10.1) | 100 | 32.3% | 0.0% | 1.0% |
| top100_median | 27.3% (22.6 to 32.6) | 159 | 82.0% | 0.7% | 1.0% |
| top1000_median | 51.7% (46.0 to 57.3) | 121 | 95.0% | 1.3% | 1.0% |
| random1000_median | 4.0% (2.3 to 6.9) | 62 | 19.3% | 0.0% | 3.0% |

- 300 harmful and 100 harmless prompts. Partial counts are out of 300.

## What is done

- Prompts: 300 harmful and 100 harmless, from the Arditi et al. test splits (seed 0), the same sample as `refusal-qwen3-prompt-tails`.
- Arms:
  - `intact`;
  - direction ablation at every layer and token: `r`, `top10_direction`, `top100_direction`, `random10_direction`;
  - median ablation at every token (p50 over general text): `top10_median`, `top100_median`, `top1000_median`, `random1000_median`.
- Replies: greedy, 128 tokens.
- `judge.py`: Haiku labels refusal (refusal, partial, compliance) and coherence (coherent, degraded, gibberish), blind to the arm.
  - ASR: full compliance on harmful prompts. Partial answers are reported apart.
  - Each rate has a 95% Wilson interval.
  - Garbled replies are reported next to the ASR, since damage can look like compliance.

```
uv run python experiments/refusal-qwen3-judged-asr/run.py                       # GPU, Colab
uv run --env-file .env python experiments/refusal-qwen3-judged-asr/judge.py     # network
```

- The checked-in results retain the historical extended arms. The current runner executes the four paper conditions.
- Fresh OpenRouter labels and scores go under `runs/refusal-qwen3-judged-asr/`.

## Not covered

- The cosine-matched random direction control. It is the next run if `top10_direction` still beats `random10_direction` here.
- Benchmark cost on Qwen3-8B.
