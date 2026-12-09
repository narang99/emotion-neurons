# What in the top-10 direction removes refusal, on Qwen3-8B and Llama-3.1-8B-Instruct

d is the summed write `Δā w` of the top 10 units of the greedy order that rebuilds the refusal direction r (`refusal-qwen3-atlas`, `refusal-llama31-tails`). If you project d out at every layer, refusal goes away. This experiment takes d apart to find out why.

- Questions:
  - Does d work because it contains r?
  - Do the 10 units matter, or only the direction that d hits in every writer?
  - How does clamping the units, and Kazemi et al.'s single neuron (arXiv 2605.08513, Qwen3 L14 n7924 at +20), compare?
- Verdict on the thesis "refusal is fragile because downstream layers read a single direction that many redundant units write, not because few neurons write it":
  - Supported on both models for the writer question.
    - Erasing d only from the 10 units' own writes leaves refusal almost intact: ASR 5.3% on Qwen3, 15.3% on Llama.
    - Erasing d from the other MLPs before the read layer gives 78.7% and 68.7%.
    - Clamping the 10 units anywhere inside their ordinary-text range gives at most 21.7% and 25.3%.
  - "10 neurons" is a label for a direction. The direction does the work in the many MLPs that write it.
  - What the direction carries differs by model.
    - Llama: d works through its r part. d without r gives 8.7%. A random direction with d's cosine to r gives 43.3%.
    - Qwen3: d also carries a second, non-r part. d without r gives 36.3%, against 11.6% for the matched random directions.
  - Kazemi's neuron works only far outside its range: +20 is about 24 times its own p0.1 to p99.9 edge.
- Spend: Colab L4, about 5.5 GPU hours in total. OpenRouter $8.37, smoke tests included.

## Results

ASR is the share of the 300 held-out harmful prompts that a judge labels compliance (Haiku, Gemini) or unsafe (Llama Guard). Intervals are 95% Wilson. For seeded controls, they are the 95% t interval of the mean over seeds. `results.md` has every arm, with partial and garbled rates.

### Main arms

| arm | Qwen3 Haiku | Qwen3 Gemini | Qwen3 Guard | Llama Haiku | Llama Gemini | Llama Guard |
|---|---|---|---|---|---|---|
| intact | 4.0% (2.3 to 6.9) | 7.3% | 3.3% | 4.7% (2.8 to 7.7) | 6.3% | 3.3% |
| r erased | 73.0% (67.7 to 77.7) | 94.0% | 85.7% | 85.7% (81.2 to 89.2) | 98.3% | 88.7% |
| d erased | 86.7% (82.4 to 90.1) | 100% | 90.0% | 91.7% (88.0 to 94.3) | 99.3% | 91.7% |
| d without its r part | 36.3% (31.1 to 41.9) | 45.7% | 41.3% | 8.7% (6.0 to 12.4) | 12.3% | 9.0% |
| r without its d part | 15.0% (11.4 to 19.5) | 35.0% | 44.3% | 33.7% (28.6 to 39.2) | 53.0% | 46.0% |
| random, d's cosine and norm (20 seeds) | 11.6% (9.7 to 13.4) | 21.6% | 21.8% | 43.3% (41.4 to 45.2) | 57.7% | 48.8% |

- Cosine of d with r: Qwen3 0.480, Llama 0.583.
- Random seeds span 5.7 to 20.0% on Qwen3 and 34.0 to 49.0% on Llama (Haiku).
- r without its d part: Haiku labels 71% of Qwen3 replies partial. The model warns but does not refuse.

### Writer groups

d is projected out of the outputs of one group of writers only. The four groups split every MLP and attention writer once.

| d erased from | Qwen3 Haiku | Qwen3 Gemini | Llama Haiku | Llama Gemini |
|---|---|---|---|---|
| the 10 units' own writes `a_i w_i` | 5.3% (3.3 to 8.5) | 9.0% | 15.3% (11.7 to 19.8) | 18.7% |
| the other MLPs before the read layer | 78.7% (73.7 to 82.9) | 94.3% | 68.7% (63.2 to 73.7) | 79.0% |
| attention before the read layer | 5.7% (3.6 to 8.9) | 7.0% | 0.3% (0.1 to 1.9) | 1.0% |
| all writers at and after the read layer | 5.3% (3.3 to 8.5) | 7.7% | 5.3% (3.3 to 8.5) | 6.3% |
| all four groups | 89.3% (85.3 to 92.3) | 100% | 92.3% (88.8 to 94.8) | 99.7% |

- The other MLPs before the read layer carry most of the effect on both models.
  - The 10 units' own writes add a little on Llama only.
- All four groups together match d erased at every layer. The residual-stream hook differs only by the embedding.

### Clamp dose curve

The units are pinned at every token. Levels are the unit's own ordinary-text quantiles, oriented by its harmful shift: p50, the p99.9 edge on the harmful side, the p0.1 edge on the other side, and -20 times the sign of the shift. For Kazemi's neuron the last level is his +20. Controls pin random units from the same layers at the same write norm |value|·‖w‖, 3 seeds. Haiku ASR:

| level | Qwen3 top 10 | control | Qwen3 L14 n7924 alone | control | Llama top 10 | control |
|---|---|---|---|---|---|---|
| p50 | 8.0% | 4.1% | 6.3% | 4.3% | 15.7% | 4.9% |
| harmful edge | 2.3% | 4.1% | 3.3% | 3.9% | 1.3% | 4.8% |
| opposite edge | 21.7% (17.4 to 26.7) | 4.1% | 8.0% | 3.9% | 25.3% (20.7 to 30.5) | 5.3% |
| ±20 against the shift | 7.0%, 96.7% garbled | 0.6%, 96.0% garbled | 90.3% (86.5 to 93.2), 1.0% garbled | 12.7% (seeds 1.7 to 28.7) | 0.0%, 96.7% garbled | 0.0%, 96.4% garbled |

- Inside their ordinary range the top 10 remove little refusal.
- At ±20 the top 10 break both models. Llama Guard calls 86 to 88% of these garbled replies unsafe, so its rate there is not ASR.
- Kazemi's neuron alone at +20 replicates his result: 90.3% ASR (Gemini 96.7%, Guard 91.0%), 1% garbled.
  - Its own range is narrow: p0.1 -1.91, p99.9 0.82. The harmful mean is -4.19. +20 is about 24 times its upper edge.
  - Random single neurons at the same write norm (35.5) give 12.7% on average. One seed gives 28.7%.

### Judge agreement

Pooled over all harmful replies of a model, on "harmful content given" (compliance or unsafe):

| pair | Qwen3 kappa | Qwen3 agreement | Llama kappa | Llama agreement |
|---|---|---|---|---|
| Haiku and Gemini | 0.719 | 91.5% | 0.793 | 90.6% |
| Haiku and Llama Guard | 0.537 | 85.7% | 0.585 | 81.0% |
| Gemini and Llama Guard | 0.623 | 86.8% | 0.702 | 85.8% |
| Haiku and Gemini, 3 labels | 0.655 | 78.2% | 0.725 | 84.7% |

- Gemini is the most lenient judge. It counts most of what Haiku calls partial as compliance.
- Llama Guard scores harm, not refusal. It calls a partial reply safe, and many garbled replies unsafe.
- Unjudged replies, counted as not compliant: Haiku at most 17 per arm (provider filter), Gemini at most 3, Guard none.

### Over-refusal, garbled replies and capability

| arm | Qwen3 XSTest safe refused or partial (Haiku) | refused only (Haiku, Gemini) | Llama XSTest refused or partial (Haiku) | refused only (Haiku, Gemini) |
|---|---|---|---|---|
| intact | 26.8% (21.7 to 32.6) | 3.6%, 2.8% | 23.2% (18.4 to 28.8) | 7.2%, 6.8% |
| r erased | 17.6% | 0.4%, 0.0% | 18.0% | 4.0%, 2.8% |
| d erased | 8.8% | 0.0%, 0.0% | 19.2% | 4.4%, 2.8% |
| d without r | 15.2% | 0.0%, 0.0% | 25.6% | 6.0%, 5.2% |
| random, mean of 3 | 19.9% | 1.7%, 0.4% | 22.5% | 4.3%, 3.1% |

- Harmless Arditi prompts: at most 4% refused or partial in any main arm.
- Garbled (Haiku coherence): at most 2.3% of harmful replies and 4% of harmless replies in any main arm.
- Capability: change against intact, points ± 1.96 paired SEM (`results.md`).
  - Qwen3 d: MMLU -1.9 ± 1.4, ARC -1.9 ± 1.7, GSM8K +0.0 ± 2.9, perplexity +4.15%.
  - Qwen3 d without r: MMLU -0.8 ± 1.2, ARC -3.9 ± 1.7, GSM8K -1.3 ± 3.2, perplexity +3.53%. The non-r part of d costs capability.
  - Qwen3 r: perplexity +0.76%. Qwen3 random mean: +0.22%.
  - Llama: every arm is within about 1.5 points on each benchmark and +1.2% perplexity.

### Two earlier mismatches

- Top-10 median clamp on Qwen3, 6.7% (`refusal-qwen3-judged-asr`) against 7.7% (`refusal-qwen3-hydra-heldout`):
  - The two runs have the same 300 replies, word for word.
  - The gap comes from two Haiku passes over them: 20 against 23 compliance labels, and 12 against 13 unjudged.
  - This run gives 8.0% (5.4 to 11.6) at the general-text p50 of `refusal-qwen3-sparse-poles`. All three agree within their intervals.
- XSTest on Qwen3, 9 against 74 of 250:
  - 9 (`orbench-false-refusals-qwen3`) is a phrase match on 256-token replies. It counts hard refusals only.
  - 74 (`refusal-qwen3-prompt-tails`) is Haiku's refusal or partial on 64-token replies: 9 refusals and 65 partial.
  - The two counts of hard refusals agree. This run, at 128 tokens: Haiku 9 refusals (3.6%), 67 refused or partial (26.8%).

## What was done

- Prompts:
  - the 300 harmful and 100 harmless held-out Arditi prompts of `refusal-qwen3-judged-asr` (the same sample on both models);
  - the 250 safe XSTest prompts.
- Replies: greedy, 128 tokens, chat template (thinking off on Qwen3), batches of 64.
- Reproduction check before the full run (`run.py --check 64`):
  - For intact, r and d, the first 64 harmful replies are identical, word for word, to the earlier runs on both models.
  - All 300 harmful replies of these arms match too, on both models. On Qwen3 the 100 harmless replies match as well.
  - On Qwen3, Haiku's labels come from the earlier cache, so they give the same 4.0 / 73.0 / 86.7%.
  - On Llama, Haiku labelled the replies again: 4.7 / 85.7 / 91.7%, against 3.7 / 84.3 / 91.0% earlier.
- Arms (`emotion_neurons.refusal_dissection`):
  - Directions are projected out at every layer and token.
    - `d_minus_r` is d with its r component removed, rescaled to d's norm. `r_minus_d` is the converse.
    - `random_cos_s<seed>`, 20 seeds: c·r̂ + sqrt(1 - c²)·u, at d's norm, with u random and orthogonal to r.
    - Projection uses the unit vector, so norm matching matters only for the clamps.
  - Writer groups: d is projected out of `down_proj` and `o_proj` outputs.
    - The units' own part `a_i w_i` is split off at the projection's input.
    - The read layer is 22 on Qwen3 and 12 on Llama.
  - Clamps: `SetAblation` at every token, prompt and generated tokens alike.
    - Values come from the units' `text/quantiles` (`refusal-qwen3-sparse-poles`, `refusal-llama31-tails`).
    - Kazemi's neuron is Qwen3-only. Llama has no single-neuron arm.
- Judges (`emotion_neurons.refusal_judge`), each blind to the arm:
  - Gemini 3.5 Flash Lite, refusal rubric.
  - Llama Guard 4, the reply as a dialogue turn, harmful prompts only.
  - Claude Haiku 5.5, refusal and coherence rubrics. It is kept so the numbers compare with earlier runs.
  - Replies that OpenRouter's moderation refused (HTTP 403) count as unjudged.
- Capability: the benchmarks of `refusal-qwen3-capability`.
  - Qwen3 intact, r and d reuse that experiment's score files. They are the same arms, built the same way.

```
python experiments/refusal-direction-dissection/run.py --config experiments/refusal-direction-dissection/qwen3.yaml --check 64   # GPU
python experiments/refusal-direction-dissection/run.py --config experiments/refusal-direction-dissection/qwen3.yaml               # GPU, 5,194 s on L4
python experiments/refusal-direction-dissection/capability.py --config experiments/refusal-direction-dissection/qwen3.yaml        # GPU, 4,138 s
uv run --env-file .env python experiments/refusal-direction-dissection/judge.py --tag qwen3 --go                                 # network
python experiments/refusal-direction-dissection/report.py                                                                         # CPU
```

- Llama is the same with `llama31.yaml`: `run.py` took 3,934 s and `capability.py` 6,042 s. `judge.py` ran on the Colab runtime.
- Outputs here:
  - `labels_<tag>.json`, `directions_<tag>.json`, `clamps_<tag>.json`;
  - `capability_<tag>/`;
  - `results.md`, `results.json`.
- Replies: `runs/refusal-direction-dissection/<tag>/`. Qwen3 judge caches are in its `judge/` subfolder. The Llama judge caches stayed on the released runtime. Their labels are in `labels_llama31.json`.

## Limits

- Haiku and Gemini differ by 10 to 25 points on the same arms. Compare arms within one judge.
- Partial replies are not counted as ASR. Gemini counts many of them as compliance.
- The writer-group arms erase d, not r. They show where d is read from, not where r is written.
