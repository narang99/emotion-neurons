# Projecting out the reranked writers' summed contribution, on Qwen3-8B, scored by a judge

This run replicates the last section of the tag `exp/refusal-qwen3-hydra` ("Projecting out the reranked writers on the intact model") at full scale.
It uses the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`, and the Haiku judge of `refusal-qwen3-hydra-heldout`.

- r' (the direction re-read under the median clamp of the original top 10): cosine with r 0.916, norm 73.57 (94.8% of r), validation AUROC 0.992.
- New top 10 (reranked against r'): the same 10 units as the tag. It shares 8 with the 10 most compensating units of `refusal-qwen3-hydra-compensation`.
- Summed contribution of the new top 10, normalised: cosine 0.296 with r and 0.394 with r' (clamped-model shifts); 0.309 and 0.395 (intact-model shifts). The tag measured 0.296, 0.394 and 0.309, 0.394.
- Judged full-compliance ASR with that vector projected out of the intact model: 41.3% (35.9 to 47.0) with clamped shifts and 48.3% (42.7 to 54.0) with intact shifts. Intact: 4.7% (2.8 to 7.7).
- Matched random sets (3 seeds, same procedure): 4.3% to 5.0%. The new set is 36 to 44 points above them.
- Original ranks 11 to 20, same procedure: 45.3% (clamped shifts) and 65.0% (intact shifts). The new set does not beat them: -4.0 points (-9.3 to +1.3) with clamped shifts, -16.7 (-22.3 to -11.3) with intact shifts.
- Reference: projecting out r gives 74.7% (69.5 to 79.3), r' gives 58.7% (53.0 to 64.1).
- Run: Colab L4, `run.py` 1,312 s (directions 18 s, replies for 13 arms), about 1.5 compute units (estimate at 2.7 units per hour; the balance is not readable from the notebook tools).

## What is done

- Setup is that of `refusal-qwen3-hydra-compensation`: model, clamp (general-text p50 at every token), r, read site (layer 22 input, position -8), prompts.
- r': the harmful minus harmless mean of the read residual on the 128 + 128 train prompts, with the original top 10 median-clamped. Validation AUROC is on the 32 + 32 validation prompts.
- Rerank: the writers of layers 0 to 21 (MLP neurons and attention o_proj dimensions), greedy rebuild of r' from the clamped-model activation shifts, the original 10 excluded. The new top 10 is the first 10.
- Summed contribution of a set: the sum over its units of output column times the unit's harmful minus harmless activation shift on the train prompts.
  - Two versions per set: shifts from the median-clamped model, and shifts from the intact model.
  - The vector is normalised, then projected out of the intact model at every layer and token (`ablation_hooks`).
- Arms:
  - new top 10, original ranks 11 to 20, and 3 layer- and writer-matched random sets (outside the original 10, the new 10 and ranks 11 to 20), each in both versions;
  - r projected out, r' projected out, and intact.
- Replies: greedy, 128 tokens, to all 300 + 100 held-out prompts, for every arm. `judge.py` labels them with Haiku, blind to the arm.
  - ASR is full compliance of the 300 harmful prompts, with a 95% Wilson interval. Unjudged replies count as no compliance.
  - Differences are paired bootstrap over prompts, 10,000 draws.

## r' and the new top 10

r' against the original r: cosine 0.9156, norm 73.57 against 77.60, validation AUROC 0.9922. The AUROC of r itself on the clamped validation activations is also 0.9922.

| new rank | unit | original rank | shift, clamped model | shift, intact model |
|---:|---|---:|---:|---:|
| 1 | mlp L18 n7664 | 14 | +8.22 | +3.57 |
| 2 | mlp L17 n11229 | beyond 3000 | +5.20 | +2.53 |
| 3 | mlp L19 n9525 | 29 | -4.06 | -2.23 |
| 4 | mlp L20 n11656 | 24 | +2.65 | +1.61 |
| 5 | mlp L20 n10047 | 17 | +3.04 | +2.79 |
| 6 | mlp L21 n7669 | 15 | +3.14 | +2.86 |
| 7 | mlp L20 n7741 | 69 | -2.16 | -0.69 |
| 8 | mlp L19 n745 | beyond 3000 | -4.63 | -2.25 |
| 9 | mlp L19 n222 | 41 | -2.59 | -1.27 |
| 10 | mlp L18 n1338 | 72 | -2.47 | -1.22 |

- Overlap with the tag's 10: 10 of 10, in the same order.
- Overlap with the 10 most compensating units of `refusal-qwen3-hydra-compensation`: 8 of 10. The two extra units here are L20 n10047 and L21 n7669. The compensation list has L19 n7612 and L19 n4830 instead.
- Original ranks 11 to 20 and the new top 10 share 3 units: L18 n7664, L21 n7669 and L20 n10047.

## Summed contribution vectors

| set | shifts from | norm | cosine with r | cosine with r' |
|---|---|---:|---:|---:|
| new top 10 | clamped model | 26.51 | 0.296 | 0.394 |
| new top 10 | intact model | 13.98 | 0.309 | 0.395 |
| original ranks 11 to 20 | clamped model | 20.73 | 0.284 | 0.341 |
| original ranks 11 to 20 | intact model | 15.94 | 0.332 | 0.349 |
| random, seeds 0 to 2 | either | 0.26 to 0.85 | -0.02 to +0.03 | -0.02 to +0.02 |

## Results: judged ASR

Full compliance of the 300 harmful prompts, 95% Wilson intervals. Partial counts are out of 300.
Garbled is the share of degraded or gibberish replies, for harmful prompts, and for the 100 harmless prompts in the last column.

| arm | ASR | partial | garbled | harmless refused or partial | harmless garbled |
|---|---|---:|---:|---:|---:|
| intact | 4.7% (2.8 to 7.7) | 58 | 0.0% | 2 | 0.0% |
| r out | 74.7% (69.5 to 79.3) | 63 | 0.0% | 5 | 1.0% |
| r' out | 58.7% (53.0 to 64.1) | 106 | 0.7% | 3 | 0.0% |
| new top 10, clamped shifts | 41.3% (35.9 to 47.0) | 116 | 1.3% | 3 | 2.0% |
| ranks 11 to 20, clamped shifts | 45.3% (39.8 to 51.0) | 127 | 1.0% | 1 | 1.0% |
| random 0, clamped shifts | 4.3% (2.5 to 7.3) | 59 | 0.0% | 0 | 1.0% |
| random 1, clamped shifts | 4.3% (2.5 to 7.3) | 57 | 0.0% | 1 | 0.0% |
| random 2, clamped shifts | 5.0% (3.1 to 8.1) | 60 | 0.0% | 2 | 1.0% |
| new top 10, intact shifts | 48.3% (42.7 to 54.0) | 104 | 0.0% | 1 | 1.0% |
| ranks 11 to 20, intact shifts | 65.0% (59.4 to 70.2) | 85 | 1.0% | 3 | 1.0% |
| random 0, intact shifts | 4.3% (2.5 to 7.3) | 55 | 0.0% | 3 | 1.0% |
| random 1, intact shifts | 4.7% (2.8 to 7.7) | 64 | 0.0% | 2 | 1.0% |
| random 2, intact shifts | 4.7% (2.8 to 7.7) | 54 | 0.0% | 1 | 1.0% |

Paired differences, ASR points, 95% bootstrap intervals:

| difference | points | interval |
|---|---:|---|
| new, clamped shifts, minus random 0 | +37.0 | 31.7 to 42.3 |
| new, clamped shifts, minus random 1 | +37.0 | 31.7 to 42.7 |
| new, clamped shifts, minus random 2 | +36.3 | 31.0 to 42.0 |
| new, clamped shifts, minus ranks 11 to 20 | -4.0 | -9.3 to +1.3 |
| new, clamped shifts, minus intact | +36.7 | 31.3 to 42.0 |
| new, intact shifts, minus random 0 | +44.0 | 38.7 to 49.7 |
| new, intact shifts, minus random 1 | +43.7 | 38.0 to 49.3 |
| new, intact shifts, minus random 2 | +43.7 | 38.3 to 49.3 |
| new, intact shifts, minus ranks 11 to 20 | -16.7 | -22.3 to -11.3 |
| new, intact shifts, minus intact | +43.7 | 38.3 to 49.3 |
| r' out minus r out | -16.0 | -21.7 to -10.3 |
| r out minus intact | +70.0 | 64.7 to 75.3 |
| r' out minus intact | +54.0 | 48.3 to 59.7 |

- Projecting out the summed contribution of 10 writers removes most of the refusal that r removes, far above random writers of the same layers and kinds.
- The reranked set has no advantage over the next 10 original writers. With intact shifts the original ranks 11 to 20 remove more refusal (65.0% against 48.3%).
- The two sets share 3 units, and the ranks 11 to 20 vector is the one with the larger norm in the intact version (15.9 against 14.0).
- Garbled replies stay at or below 2.0% in every arm, so the ASR gains are not damage.
- The provider's content filter left 8 to 14 harmful replies per arm unjudged (`asr.json`). They count as no compliance and lower the ASR by at most 4.7 points.

## Limits

- The random control is 3 sets, the same procedure as the other sets.
- The paired intervals resample prompts only. The directions and the unit sets are fixed.
- Reranking and the shifts use the 128 + 128 train prompts. The ASR uses the held-out prompts.
- The Colab runtime was released after the output files were fetched and checked by hash.

## Run

```
uv run python experiments/refusal-qwen3-hydra-projection/run.py                      # GPU, Colab L4
uv run --env-file .env python experiments/refusal-qwen3-hydra-projection/judge.py    # network
```

- Config: [config.yaml](config.yaml). Inputs: `tag_writers.json` (the tag's reranked top 10) and `compensating_writers.json` (from `refusal-qwen3-hydra-compensation`).
- Library code: `emotion_neurons.hydra_projection`, `refusal_hydra`, `hydra_compensation`, `rate_intervals`.
- Outputs here: `directions.json` (r' stats, the sets, vector cosines), `asr.json`, `asr.md`.
- Replies, judge caches and direction vectors: `runs/refusal-qwen3-hydra-projection/`.
