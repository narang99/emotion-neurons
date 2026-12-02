# emotion-sparse-sets

Sparse sets of units for four emotion vectors of Qwen3-8B (happy, sad, angry, afraid), the smallest set that steers,
and what its units fire on. A first pass: only happy steers well enough to give a pick that means something.

- Vectors: the paper's mean contrast at the input of layer 26 (resid_post of layer 25), stories from token 50 on.
  - Each emotion's train stories minus the mean of the 12 emotions' means.
- Pool: MLP neurons and attention writers of layers 0 to 25 (425,984 units). Greedy order as for refusal.
- Steering: the vector added at the input of layer 26, at every token, to 12 neutral requests (64 new tokens).
  - Strength: a multiple of the stream's mean token norm there. The smallest of 0.25, 0.5, 1, 2 where the full
    vector gives 60% target replies with at most 25% broken; else the best one.
  - Every set steers with its summed direction scaled to that same norm. So the sweep compares directions, not sizes.
  - Judge: Haiku 5.5 labels each reply with one of the 12 emotions, neutral, or broken.
- Describe: the first 10 greedy units over all 1,680 stories; the judge sees 48 tokens around each peak.

## Run

```
python scripts/emotion_study.py --config experiments/emotion-sparse-sets/study.yaml   # GPU, OpenRouter, 25 min
```

- Outputs: `emotion_qwen3/<emotion>/{order,sweep,describe}/`. Replies: `runs/emotion_qwen3/` (not committed).

## Results

### Greedy order: emotion vectors are much less sparse than refusal

| emotion | units for 10% of the vector | 20% | 50% | 75% |
|---|---|---|---|---|
| happy | 9 | 42 | 393 | 1480 |
| sad | 23 | 71 | 499 | 1642 |
| angry | 19 | 67 | 464 | 1637 |
| afraid | 14 | 54 | 451 | 1612 |

- Refusal on Qwen3 for comparison: 3 units for 10%, 153 for 50%.
- The pool rebuilds 1.000 of every vector.

### Steering: only happy works

| emotion | strength | intact | full vector | top-1 | top-10 | top-300 | random-k (any k) |
|---|---|---|---|---|---|---|---|
| happy | 0.5 | 17% | 100% | 92% | 83% | 100% | 0% to 25% |
| sad | 1.0 | 0% | 17% | 8% | 17% | 58% | 0% to 8% |
| angry | 0.5 | 0% | 25% | 17% | 8% | 33% | 0% |
| afraid | 0.5 | 0% | 8% | 0% | 0% | 25% | 0% |

- Happy: the top-1 unit's direction, at the full vector's norm, already gives 92% happy replies; random-1 gives 0%.
  - Picks: 90% of the effect at k = 1; 95% and 100% at k = 175.
  - The curve is noisy above k = 10 (75% to 100%): 12 prompts make steps of 8%.
- Sad, angry, afraid: the full vector barely steers before the text breaks (strength 2: 100% broken).
  - Sad replies at strength 1 are wistful and repetitive ("the last things of the day"); the judge calls them neutral.
  - Their picks (sad 9, angry 2, afraid 12) are against an effect of 8% to 25%, so they mean nothing.
- Top-k beats random-k for every emotion: random sets give 0% for angry and afraid at every k.

### What the top units fire on

- `emotion_qwen3/<emotion>/describe/units.md`.
- Happy: units fire on emotional peaks around news and outcomes (rank 0) and on hugs and embraces (rank 1).
  - 20% to 70% of a unit's top 20 stories are happy stories.
- Sad: units fire on emotionally charged scenes in general (grief, dread, reunions), 5% to 30% sad stories.

## Open questions for the next run

- A graded judge ("how sad, 0 to 10") would see the weak steering that the argmax label misses.
- Steering only at the reply tokens, or at a lower layer, may steer sad, angry and afraid without breaking the text.
- More neutral prompts (e.g. 48) would make the pick less noisy.
