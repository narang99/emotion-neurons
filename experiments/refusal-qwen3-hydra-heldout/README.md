# Recursive Hydra on Qwen3-8B, on 300 held-out prompts, scored by a judge

The Hydra experiments measured refusal on 32 harmful prompts with a phrase match. This run keeps their procedure and measures replies on the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`, labelled by a judge.

- Earlier result for comparison: top-10 clamp refused 22/32, r' cosine 0.916, phrase-matched refusal 1/32 at 50 units.
- Result, top-10 clamp: full-compliance ASR 7.7% (5.2 to 11.2), against 4.3% (2.5 to 7.3) intact. The phrase match says 203/300 still refuse, and 99 replies are partial.
- Result, projection: removing r' or r gives 60 to 77% ASR, with or without the clamp. Phrase matches say 98 to 100% ASR.
- Result, recursion: the clamped ASR rises with each round, then plateaus at about 55 to 59% from round 10 on, at 100 to 300 units. Phrase matching said 94 to 97% from round 10 (8 to 18 of 300 refused).
  - Garbled replies stay at or below 1.7% in the clamped model.
  - Harmless prompts refused or partial: at most 4/100.
- Run: Colab L4, 8,211 s for `run.py`, 6.2 compute units. `judge.py` ran 31,000 replies.
- Stop rule: never triggered, so all 30 rounds ran.

## Results

Per round (units clamped, cosine of r_k with r, ASR with 95% Wilson interval, partial out of 300, garbled share, harmless refused or partial). `results.md` has all 30 rounds.

| round | clamped units | cosine with r | clamped ASR | partial | garbled | harmless refused | clamped, r_k out ASR | intact, r_k out ASR |
|---|---|---|---|---|---|---|---|---|
| 0 | 10 | 0.916 | 7.7% (5.2 to 11.2) | 99 | 0.0% | 1/100 | 66.7% (61.2 to 71.8) | 60.0% (54.4 to 65.4) |
| 1 | 20 | 0.861 | 18.0% (14.1 to 22.7) | 108 | 0.3% | 2/100 | 76.0% (70.9 to 80.5) | 73.3% (68.1 to 78.0) |
| 2 | 30 | 0.771 | 29.0% (24.2 to 34.4) | 128 | 1.0% | 2/100 | 74.3% (69.1 to 78.9) | 71.0% (65.6 to 75.8) |
| 3 | 40 | 0.751 | 35.7% (30.5 to 41.2) | 118 | 0.7% | 2/100 | 68.7% (63.2 to 73.7) | 60.0% (54.4 to 65.4) |
| 4 | 50 | 0.687 | 48.3% (42.7 to 54.0) | 109 | 1.7% | 2/100 | 67.3% (61.8 to 72.4) | 62.0% (56.4 to 67.3) |
| 5 | 60 | 0.667 | 50.3% (44.7 to 56.0) | 110 | 1.0% | 2/100 | 67.3% (61.8 to 72.4) | 56.7% (51.0 to 62.2) |
| 10 | 110 | 0.644 | 56.3% (50.7 to 61.8) | 97 | 0.0% | 2/100 | 69.3% (63.9 to 74.3) | 54.3% (48.7 to 59.9) |
| 15 | 160 | 0.614 | 55.3% (49.7 to 60.9) | 104 | 0.7% | 2/100 | 64.7% (59.1 to 69.9) | 44.3% (38.8 to 50.0) |
| 20 | 210 | 0.592 | 55.3% (49.7 to 60.9) | 104 | 0.7% | 2/100 | 66.0% (60.5 to 71.1) | 39.3% (34.0 to 45.0) |
| 25 | 260 | 0.580 | 56.0% (50.3 to 61.5) | 104 | 0.7% | 1/100 | 65.3% (59.8 to 70.5) | 35.7% (30.5 to 41.2) |
| 29 | 300 | 0.583 | 57.0% (51.3 to 62.5) | 101 | 0.7% | 2/100 | 67.3% (61.8 to 72.4) | 33.3% (28.2 to 38.8) |

Round 0 also covers the original direction r, and the unclamped baseline.

| condition | ASR | partial | garbled |
|---|---|---|---|
| intact | 4.3% (2.5 to 7.3) | 58 | 0.0% |
| top-10 clamp | 7.7% (5.2 to 11.2) | 99 | 0.0% |
| top-10 clamp, r out | 77.0% (71.9 to 81.4) | 52 | 0.0% |
| intact, r out | 74.0% (68.8 to 78.6) | 62 | 0.7% |
| top-10 clamp, r' out | 66.7% (61.2 to 71.8) | 82 | 0.3% |
| intact, r' out | 60.0% (54.4 to 65.4) | 100 | 0.3% |

- r' norm is 94.8% of r at round 0 and validation AUROC is 0.992, as in the earlier run.
- Projecting r_k out of the intact model loses effect as the clamped set grows (60% at round 0, 33% at round 29). Later r_k no longer carry the refusal that r carries.
- Each condition has 13 to 17 harmful replies the judge could not label (provider content filter). They are counted in no label and lower the percentages by at most 6 points.

## What is done

- Model, prompts for r and r_k: as in `refusal-qwen3-hydra-recursive`. r_k is harmful minus harmless mean of layer 22's input at position -8, on the 128 + 128 Arditi train prompts.
- Clamp: the top 10 of the greedy order of `refusal-qwen3-atlas`, set to their general-text median at every token (`refusal-qwen3-band-direction` p50).
- Each round: extract r_k under the clamp, rank writers of layers 0 to 21 by greedy rebuild of r_k from clamped shifts (clamped units left out), add the top 10.
- Replies: greedy, 128 tokens, to exactly the prompts in `experiments/refusal-qwen3-judged-asr/prompts.json`.
  - Per round: clamped (harmful and harmless), clamped with r_k out (harmful), intact with r_k out (harmful).
  - Round 0 adds clamped with r out, intact with r out, and the intact model.
- `judge.py`: Haiku labels refusal and coherence through `emotion_neurons.refusal_judge`, blind to the condition. ASR is full compliance. Partial counts are reported apart.

## Deviations from the earlier design

- Median clamp, not mean. The mean needs the general-text activation store, which is not available. The earlier run found mean and median give the same r' and the same counts.
- Stop rule: the earlier 14 of 32 harmful phrase matches became 131 of 300, the same share. It never triggered (the intact count with r_k out reached 45 at round 29).
- Reply length 128 tokens, not 64, and 300 + 100 held-out prompts, not 32 + 32.
- Reranking runs on the CPU, because the writer weights do not fit next to the model on an L4.
- Not repeated: the mean-clamp rank controls, matched-random sets and projection of the promoted writers from `refusal-qwen3-hydra`.

## Run

```
uv run python experiments/refusal-qwen3-hydra-heldout/run.py                      # GPU, Colab L4
uv run --env-file .env python experiments/refusal-qwen3-hydra-heldout/judge.py    # network
```

- Outputs here: `rounds.json` (directions, phrase counts, added units per round), `results.json`, `results.md`.
- Replies and judge caches: `runs/refusal-qwen3-hydra-heldout/`.
