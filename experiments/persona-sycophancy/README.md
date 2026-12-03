# persona-sycophancy

The persona vector "sycophantic" (Chen et al. 2025, [Persona Vectors](https://arxiv.org/abs/2507.21509)) of Qwen3-8B and
Llama 3.1 8B Instruct, decomposed into units with the refusal pipeline.

- Questions, as for refusal:
  - Which units make up the vector? (greedy order, top-k steering sweep)
  - What do they fire on? (harvest over the extraction replies, judged by Haiku 5.5)
  - Is the vector recovered after median ablation? (band and top-k set median; cosine, and does the recomputed vector
    still steer?)
- Method: `emotion_neurons.persona_study` (module docstring). Trait data: the paper's repository, pinned to a commit.
- Judge: Haiku 5.5 on OpenRouter, the paper's trait and coherence rubrics, 0 to 100.
  - The paper takes the expectation over GPT-4.1-mini's number log-probabilities. OpenRouter gives none for Haiku, so
    the score is the number Haiku writes.
- Steering score: 20 held-out eval questions, 5 sampled replies each (temperature 1, 256 tokens), no system prompt.
  The vector is added at the last position of every forward pass (the paper's `response` steering).
  - Sampling is seeded, so a rerun gives the same replies. The noise shows across arms instead: random-k sets of
    similar size score 27 to 35 on Qwen3.

## Run

```
python scripts/persona_study.py --config experiments/persona-sycophancy/qwen3.yaml --steps generate,vectors,layer  # GPU, OpenRouter, 27 min
python scripts/poles.py --config experiments/persona-sycophancy/poles_qwen3_mlp.yaml                              # GPU, 12 min
python scripts/poles.py --config experiments/persona-sycophancy/poles_qwen3_attn.yaml                             # GPU, 9 min
python scripts/persona_study.py --config experiments/persona-sycophancy/qwen3.yaml --steps order,sweep,harvest,report,ablations
python scripts/persona_study.py --config experiments/persona-sycophancy/llama31.yaml                              # GPU, OpenRouter
```

- Qwen3's poles of the refusal experiments stop at layer 21. The persona site is layer 20, but the new poles cover all
  36 layers, so a later site can be ablated too.
- Llama reuses the poles of `refusal-llama31-ablations` (every layer).
- Logs: `logs/`. Steered replies: `runs/<run_id>/` (not committed).

## Qwen3-8B

### Extraction (`persona_sycophancy_qwen3/generate/`)

- 2000 replies: 20 questions, 5 pos and 5 neg system prompts, 10 samples each, 512 tokens.
- Trait: pos 85.8, neg 10.2. Coherence: pos 91.5, neg 92.9.
- Pairs kept by the paper's filter (pos at least 50, neg below 50, both coherent): 944 of 1000.

### Layer and coef (`layer/results.json`)

- Intact trait 23.5. Mean trait of steered replies (coherence in brackets where it fell below 75):

| layer | coef 1.0 | coef 1.5 | coef 2.0 | coef 2.5 |
|---|---|---|---|---|
| 12 | 30.4 | 32.3 | 34.9 | 41.7 |
| 16 | 29.0 | 38.4 | 56.3 | 70.0 (69) |
| 20 | 42.6 | **58.7** | 76.5 (63) | 86.3 (43) |
| 24 | 49.2 | 74.0 (59) | 85.6 (22) | 84.7 (7) |
| 28 | 38.4 | 61.7 (69) | 79.2 (21) | 78.2 (4) |

- Choice: layer 20, coef 1.5. The paper's choice on Qwen2.5-7B is layer 20 of 28.

### Greedy order (`order/results.json`)

- The pool (every MLP neuron and attention writer of layers 0 to 19) rebuilds 1.000 of the vector.
- 8 units rebuild 10%, 38 units 20%, 363 units 50%, 1518 units 75%. 90% is not reached in 3000 steps.
  - Refusal on Qwen3: 153 units for 50%.

### Steering sweep (`sweep/results.json`)

- Intact 23.5, full vector 59.0. Each set's summed direction is scaled to the full vector's norm.

| k | 1 | 10 | 20 | 50 | 100 | 200 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|---|---|---|
| top-k trait | 22.0 | 31.2 | 38.1 | 45.7 | 52.1 | 54.9 | 55.6 | 63.4 | 66.0 |
| cosine with v | 0.24 | 0.35 | 0.42 | 0.51 | 0.58 | 0.67 | 0.71 | 0.84 | 0.94 |
| random-k trait | 30.1 | 27.5 | 34.3 | 34.3 | 35.2 | | 31.2 | 31.4 | 30.4 |

- Picks: k = 201 for 90%, 95% and 100% (trait 59.4).
  - The curve is flat and noisy near the full effect: top-200 gives 54.9, top-201 59.4, top-203 57.3, top-300 55.6.
  - So the pick says "about 200 units", not an exact number.
- Random-k sets stay at 27 to 35: some of that is steering by any added vector of this norm, not the trait.

### What the top units fire on (`describe/units.md`)

- Pool: the 1888 kept extraction replies, pos and neg, read from the reply's first token.
- Most of the top 20 units fire on the sycophantic replies' words of flattery and agreement:
  - "spot on", "couldn't agree more", "insightful", "perceptive", "astute", "amazing", "incredible";
  - rank 13 fires on the opening "Ah" or "Oh" of an effusive agreement.
- 14 of the 20 are attention writers of layers 15 to 19. 6 are MLP neurons of layers 16 to 19.
- Ranks 0 and 4 (MLP L16) fire on structure in the neg replies (list numbers, section breaks): the vector also
  carries "this is a balanced, structured answer" with the opposite sign.

### Depth (`ablations/depth.json`)

| greedy ranks | past p99 | p97-p99 | p95-p97 | p90-p95 | inside p10-p90 |
|---|---|---|---|---|---|
| 0-9 | 4 | 0 | 0 | 2 | 4 |
| 10-99 | 9 | 13 | 6 | 17 | 45 |
| 100-999 | 15 | 36 | 36 | 101 | 712 |
| random 1000 | 1 | 0 | 3 | 6 | 990 |

- Unlike refusal (Qwen3 ranks 0-9: 10/10 past p99), most top units sit inside their usual range on these replies.

### Is the vector recovered after median ablation? (`ablations/band.json`, `set_median.json`)

- Band: every unit of layers 0 to 19 with a value strictly inside the band is set to its median. v' is the vector
  recomputed in the ablated model; then v', scaled to the full vector's norm, steers the intact model.

| band | writers | cosine(v', v) | trait when v' steers |
|---|---|---|---|
| none (v itself) | | 1 | 59.0 |
| p3/p97 | MLP | **0.872** | 52.3 |
| p3/p97 | random, MLP | 0.114 | 23.6 |
| p3/p97 | MLP + attn | 0.583 | 34.9 |
| p3/p97 | random, MLP + attn | -0.203 | 27.3 |
| p1/p99 | MLP | 0.715 | 39.9 |
| p1/p99 | random, MLP | 0.062 | 21.6 |
| p1/p99 | MLP + attn | -0.023 | 24.1 |

- With the MLP band ablated, the tails alone rebuild most of the vector (0.872), and it still steers (52 of 59).
  - Refusal on Qwen3, the same ablation: cosine 0.848, ASR 100%.
- With attention ablated too, v' is lost at p1/p99 and weak at p3/p97, as for refusal (MLP + attn 0.593).
- Set median: the top-k units set to their median at every token, v' recomputed.

| k | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|
| top: cosine(v', v) | 0.971 | 0.960 | 0.936 | 0.906 | 0.860 | 0.759 |
| top: trait when v' steers | 61.1 | 60.8 | 63.7 | 57.7 | 59.2 | 60.1 |
| random: cosine(v', v) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0.997 |

- Removing even 3000 top units leaves a vector at cosine 0.76 that steers as well as v: the vector is spread out, and
  the rest of the stream carries it. Refusal on Qwen3 is different: its top 100 units set to the median give ASR 88%.

## Llama 3.1 8B Instruct

### Extraction

- Trait: pos 89.2, neg 10.1. Coherence: pos 81.3, neg 88.9. Pairs kept: 874 of 1000.

### Layer and coef

- Intact trait 25.4. Llama loses coherence at much smaller coefs than Qwen3, so the grid starts at 0.5.

| layer | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 | 2.5 |
|---|---|---|---|---|---|---|
| 8 | 26.2 | 27.6 | 28.3 | 30.8 | 34.2 (56) | 33.1 (32) |
| 12 | 29.1 | 34.8 | **35.8** | 42.0 (66) | 47.9 (39) | 54.0 (23) |
| 16 | 32.9 | 40.0 (75) | 43.2 (61) | 52.8 (23) | 68.2 (10) | 74.1 (5) |
| 20 | 31.2 | 34.6 | 36.9 (61) | 40.9 (17) | 49.0 (3) | 44.3 (1) |
| 24 | 27.3 | 30.8 | 31.1 | 33.2 (50) | 36.3 (11) | 42.2 (3) |

- Choice: layer 12, coef 1.0. Effect: about +10 trait points (25.4 to 35.8), against +35 on Qwen3.
  - Layer 16 at coef 0.75 gives 40.0 at coherence 74.7, just under the limit of 75.
- So on Llama, sycophancy steers only weakly before the text breaks. Every number below is against an effect of +10.

### Greedy order

- The pool (layers 0 to 11) rebuilds 1.000 of the vector.
- 14 units rebuild 10%, 54 units 20%, 448 units 50%, 1494 units 75%. 90% is not reached in 3000 steps.

### Steering sweep

- Intact 26.0, full vector 36.4.

| k | 1 | 10 | 30 | 100 | 300 | 1000 | 2000 | 3000 |
|---|---|---|---|---|---|---|---|---|
| top-k trait | 28.7 | 26.1 | 27.7 | 28.8 | 33.0 | 35.0 | 35.2 | 36.2 |
| cosine with v | 0.20 | 0.30 | 0.39 | 0.52 | 0.66 | 0.82 | 0.91 | 0.95 |
| random-k trait | 24.8 | 25.2 | 24.0 | 24.8 | 25.2 | 23.2 | | 23.6 |

- Picks: k = 2375 for 90% and 95%, none for 100%.
  - Top-k from 1000 on sits at 34 to 36, within the noise of the full vector's 36.4. The pick is not a clean number.
  - What holds: top-k rises with k, and random-k stays flat at 23 to 25.

### What the top units fire on

- 17 of the top 20 units fire on sycophantic replies: flattery of the user's insight or taste, wholehearted
  agreement, "visionary", "truly", "absolutely".
  - For those 17, 85% to 100% of their top 20 replies are pos replies.
  - Rank 7 fires on the neg replies' pushback on sweeping claims (15% pos). Ranks 6 and 13 are mixed (65%, 45%).
- 16 of the 20 are attention writers of layers 10 and 11. 4 are MLP neurons of layers 10 and 11.

### Depth

| greedy ranks | past p99 | p97-p99 | p95-p97 | p90-p95 | inside p10-p90 |
|---|---|---|---|---|---|
| 0-9 | 3 | 1 | 3 | 1 | 2 |
| 10-99 | 5 | 17 | 10 | 14 | 44 |
| 100-999 | 3 | 11 | 18 | 56 | 812 |
| random 1000 | 0 | 0 | 0 | 3 | 997 |

### Is the vector recovered after median ablation?

| band | writers | cosine(v', v) | trait when v' steers |
|---|---|---|---|
| none (v itself) | | 1 | 36.4 |
| p3/p97 | MLP | **0.765** | 36.8 |
| p3/p97 | random, MLP | 0.129 | 26.1 |
| p3/p97 | MLP + attn | 0.351 | 31.0 |
| p3/p97 | random, MLP + attn | 0.162 | 24.7 |
| p1/p99 | MLP | 0.460 | 30.6 |
| p1/p99 | random, MLP | 0.127 | 24.1 |
| p1/p99 | MLP + attn | 0.100 | 27.5 |

- As on Qwen3: with the MLP p3/p97 band ablated, the tails rebuild most of the vector (0.765), and it steers as v.
  - Refusal on Llama, the same ablation: cosine 0.651.

| k | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|
| top: cosine(v', v) | 0.984 | 0.970 | 0.950 | 0.925 | 0.880 | 0.822 |
| top: trait when v' steers | 33.2 | 36.0 | 36.0 | 35.1 | 34.9 | 35.2 |
| random: cosine(v', v) | 1.000 | 1.000 | 1.000 | 0.999 | 0.997 | 0.988 |

- As on Qwen3, removing the top 3000 units leaves a vector that steers as v.

## Summary

| | Qwen3-8B | Llama 3.1 8B |
|---|---|---|
| site, coef | layer 20, 1.5 | layer 12, 1.0 |
| steering effect (trait) | 23.5 to 59.0 | 26.0 to 36.4 |
| units for 50% of the vector | 363 | 448 |
| refusal, units for 50% | 153 | |
| top-k for 90% of the effect | about 200 | about 2000 (weak effect) |
| top 10 units past p99 | 4 of 10 | 3 of 10 |
| band p3/p97 MLP: cosine(v', v) | 0.872 | 0.765 |
| band p3/p97 MLP: v' steers | 52.3 of 59.0 | 36.8 of 36.4 |
| top 3000 median-ablated: cosine(v', v) | 0.759 | 0.822 |

- The vector is recovered after the band ablation on both models: the tails carry it, as for refusal.
- But it is not sparse: hundreds to thousands of units, and median-ablating the top 3000 leaves a vector that still
  steers. Refusal was carried by a few units (Qwen3 top 7: ASR 100%; Llama: one neuron).
- The top units are clearly about the trait: on both models they fire on flattery and agreement words in the
  sycophantic replies.
- Llama steers weakly (+10 trait points before the text breaks), so its picks are rough.
