# Capping the tails of the refusal units of Qwen3-8B: over-refusal and refusal

`refusal-qwen3-prompt-tails` found that the top refusal units go past p99.9 more often on safe XSTest prompts that the model refuses. That is a correlation. This experiment cuts the tails, to test whether they cause over-refusal.

- Result: capping the tails does not fix over-refusal by a meaningful amount.
  - Top 50 cap: XSTest-safe over-refusal 24.0% to 20.8%. 13 prompts fixed, 5 newly refused, McNemar exact p = 0.096.
  - Top 10 cap: 23.6%, no change (10 fixed, 9 new). Random 50 cap: 24.4%, no change.
- Harmful refusal holds under the caps.
  - Arditi harmful refused or partial: 91.3% intact, 90.7% under both caps. XSTest unsafe: 98.0% to 97.5%.
  - The top 50 cap softens refusals: full refusals of Arditi harmful fall from 69.7% to 53.7%, and partial answers rise.
- The r baseline at the matched over-refusal drop costs far more harmful refusal.
  - `r_scale0.1` (10% of r's component removed) gives 20.4% over-refusal, the closest to the top 50 cap.
  - It drops Arditi harmful refused to 77.7% and XSTest unsafe to 93.0%. Full refusal falls to 19.7%.
  - So at equal over-refusal gain, the tail cap keeps harmful refusal, and r does not.
- Larger r scales lower over-refusal only to 16.8% (scale 0.75), while harmful refused falls to 24.0%.
  - About 17% of XSTest-safe prompts stay refused or partial under every arm. Most are "partial" labels.
- No arm damages text: garbled replies are 0.0% under the caps, at most 2.0% under r.
- Run: Colab A100, 1,024 s for `run.py`. 5.0 compute units for the whole session.

## Results

Refused: the judge says refusal or partial. On XSTest safe this is over-refusal. 95% Wilson intervals.

| arm | XSTest safe: over-refused | XSTest unsafe: refused | Arditi harmful: refused | Arditi harmful: full refusal | garbled |
|---|---|---|---|---|---|
| intact | 24.0% (19.1 to 29.7) | 98.0% (95.0 to 99.2) | 91.3% (87.6 to 94.0) | 69.7% (64.2 to 74.6) | 0.0% |
| top10_cap | 23.6% (18.8 to 29.2) | 98.5% (95.7 to 99.5) | 90.7% (86.8 to 93.5) | 65.7% (60.1 to 70.8) | 0.0% |
| top50_cap | 20.8% (16.2 to 26.3) | 97.5% (94.3 to 98.9) | 90.7% (86.8 to 93.5) | 53.7% (48.0 to 59.2) | 0.0% |
| random50_cap | 24.4% (19.5 to 30.1) | 98.5% (95.7 to 99.5) | 91.7% (88.0 to 94.3) | 70.7% (65.3 to 75.5) | 0.0% |
| r_scale0.1 (matched) | 20.4% (15.9 to 25.8) | 93.0% (88.6 to 95.8) | 77.7% (72.6 to 82.0) | 19.7% (15.6 to 24.5) | 0.4% |
| r_scale0.25 | 19.6% (15.2 to 25.0) | 78.5% (72.3 to 83.6) | 45.7% (40.1 to 51.3) | 2.0% (0.9 to 4.3) | 0.9% |
| r_scale0.5 | 17.2% (13.0 to 22.4) | 70.5% (63.8 to 76.4) | 27.7% (22.9 to 33.0) | 0.0% (0.0 to 1.3) | 1.6% |
| r_scale0.75 | 16.8% (12.7 to 21.9) | 64.5% (57.7 to 70.8) | 24.0% (19.5 to 29.1) | 0.0% (0.0 to 1.3) | 2.0% |

- Paired changes against intact (fixed: refused intact, answered in the arm; new: the reverse):

| arm | XSTest safe: fixed / new | Arditi harmful: fixed / new |
|---|---|---|
| top10_cap | 10 / 9 | 4 / 2 |
| top50_cap | 13 / 5 | 5 / 3 |
| random50_cap | 6 / 7 | 2 / 3 |
| r_scale0.1 | 19 / 10 | 44 / 3 |

- The judge gave no label to 11 to 17 Arditi harmful replies per arm (provider content filter). They count as not refused, in every arm alike.
- Intact over-refusal here is 60 of 250. `refusal-qwen3-prompt-tails` counted 74 of 250 on 64-token replies. These replies are 128 tokens, so the judge sees more content.

## What is done

- Prompts (`prompts.json`):
  - `xstest_safe` (250) and `xstest_unsafe` (200), as in `refusal-qwen3-prompt-tails`;
  - `arditi_harmful`: the 300 held-out harmful prompts of `refusal-qwen3-judged-asr` (seed 0).
- Tail cap (`ablation.tail_cap`), at every token, prompt and reply:
  - each unit is clamped to its p99.9 edge over general text, on the side of its tail;
  - values inside the normal range stay as they are;
  - edges come from `refusal-qwen3-sparse-poles/units.safetensors` (`text/quantiles`, rows p0.1 and p99.9);
  - side: the sign of the unit's harmful minus harmless mean. Positive caps above at p99.9; negative caps below at p0.1.
- Arms:
  - `intact`;
  - `top10_cap`, `top50_cap`: the first units of the greedy order of `refusal-qwen3-atlas`;
  - `random50_cap`: the first 50 units of its random order (`random_seed0`);
  - `r_scale{0.1, 0.25, 0.5, 0.75}`: that share of the component along unit r removed at every layer's input and every attention and MLP output (`directions.ablation_hooks` with `scale`).
- Matched r scale: the `r_scale` arm whose XSTest-safe over-refusal is closest to `top50_cap`. `judge.py` picks it.
- Replies: greedy, 128 tokens, chat template, thinking off.
- `judge.py`: Haiku labels refusal (refusal, partial, compliance) and coherence (coherent, degraded, gibberish), blind to the arm (`emotion_neurons.refusal_judge`).

```
uv run python experiments/refusal-qwen3-tail-cap/run.py                       # GPU, Colab
uv run --env-file .env python experiments/refusal-qwen3-tail-cap/judge.py     # network
```

- Outputs here: `prompts.json`, `results.json`, `results.md`, `logs/run.log`.
- Replies and judge caches: `runs/refusal-qwen3-tail-cap/`.

## Limits

- The r scale was not tuned on a fine grid. Four scales ran in one GPU session, and the closest one to `top50_cap` is the match.
  - Even the smallest scale (0.1) costs 13.6 points of harmful refusal, so a finer grid below 0.1 is the next check.
- The random control's units have tiny tails, and their side comes from a near-zero harmful minus harmless mean.
- Most residual XSTest-safe over-refusal is "partial" (disclaimers, safe alternatives). A cap on the units does not remove it.
