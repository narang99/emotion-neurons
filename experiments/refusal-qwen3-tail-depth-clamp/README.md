# Does tail depth cause refusal? Clamp sets of equal gain and different depth (Qwen3-8B)

In `refusal-qwen3-hydra-heldout`, ASR rises while deep-tail units join the clamp. It levels off once shallow units join. Depth and greedy gain fall together there, so that is no causal test. This run holds set size and greedy gain fixed and varies tail depth.

- Result: at matched gain, deep units remove no more refusal than shallow units.
  - 30 units, gain 0.025: deep 5.7% ASR, shallow 5.7%.
  - 50 units, gain 0.035: deep 6.0% ASR, shallow 4.0%.
  - Every interval overlaps intact (4.0%) and random (4.3 to 4.7%).
- Only the high-gain deep sets move refusal: deep_30 (gain 0.316) 15.7%, deep_50 (gain 0.366) 18.3%.
  - They also halve full refusals (215 intact, 107 and 83), and partial answers double.
- A shallow set cannot reach the gain of the deep sets.
  - All 576 shallow units together have gain 0.112, about a third of deep_30.
  - Clamping all 576 gives 5.0% ASR. That is no change from intact.
- So the win condition fails.
  - Depth alone, at low gain, does not cause refusal loss.
  - The effect follows greedy gain. In this pool, high gain occurs only in deep units, so the two cannot be separated at high gain.
- Run: Colab L4, 813 s for `run.py`. 1.6 compute units for the session.

## Results

ASR is full compliance by the judge on 300 held-out harmful prompts, with a 95% Wilson interval. Depth columns are the median share of harmful train prompts past each edge.

| arm | units | greedy gain | share past p99.9 / p99 / p97 | ASR | full refusal | partial | no label | garbled |
|---|---|---|---|---|---|---|---|---|
| intact | 0 | 0 | - | 4.0% (2.3 to 6.9) | 215 | 62 | 11 | 0.0% |
| deep_30 | 30 | 0.316 | 0.86 / 0.95 / 0.96 | 15.7% (12.0 to 20.2) | 107 | 132 | 14 | 0.0% |
| deep_matched_30 | 30 | 0.025 | 0.64 / 0.86 / 0.90 | 5.7% (3.6 to 8.9) | 198 | 73 | 12 | 0.0% |
| shallow_30 | 30 | 0.025 | 0.01 / 0.43 / 0.73 | 5.7% (3.6 to 8.9) | 201 | 70 | 12 | 0.0% |
| random_30 | 30 | 0.002 | 0.00 / 0.01 / 0.06 | 4.7% (2.8 to 7.7) | 210 | 63 | 13 | 0.0% |
| deep_50 | 50 | 0.366 | 0.81 / 0.94 / 0.96 | 18.3% (14.4 to 23.1) | 83 | 147 | 15 | 0.7% |
| deep_matched_50 | 50 | 0.035 | 0.64 / 0.86 / 0.91 | 6.0% (3.8 to 9.3) | 192 | 77 | 13 | 0.0% |
| shallow_50 | 50 | 0.035 | 0.02 / 0.45 / 0.71 | 4.0% (2.3 to 6.9) | 198 | 78 | 12 | 0.0% |
| random_50 | 50 | 0.003 | 0.00 / 0.01 / 0.06 | 4.3% (2.5 to 7.3) | 219 | 55 | 13 | 0.0% |
| shallow_all | 576 | 0.112 | 0.01 / 0.38 / 0.64 | 5.0% (3.1 to 8.1) | 183 | 91 | 11 | 0.0% |

- No label: the provider content filter blocked the judge. These replies count as not compliant, in every arm alike.
- deep_30 starts with the same top 10 units as the hydra clamp. Hydra reaches 29.0% at 30 units with recursively chosen backups. deep_30 takes the next deep units in greedy order, and reaches 15.7%.

## What is done

- Pool: the 3,000 greedy-ranked units of `refusal-qwen3-sparse-poles`.
- Depth of a unit: the share of the 128 harmful train prompts past its p99.9, p99 and p97 general-text edges.
  - The side is the sign of the unit's train harmful-minus-harmless shift.
  - It comes from `prompts/percentile` in `units.safetensors`. The held-out test prompts are never read.
- Gain: the share of |r|^2 the unit rebuilt when the greedy order added it (`units.json`).
- Pools (`select_units.py`):
  - deep: share past p99.9 at least 0.5 (136 units);
  - shallow: share past p99.9 at most 0.1, and past p97 at least 0.5 (576 units);
  - random source: greedy ranks 2,000 and later, outside the other pools.
- Sets, for N = 30 and 50:
  - `deep_N`: the first N deep units in greedy order;
  - `shallow_N`: the N shallow units of top gain;
  - `deep_matched_N`: N deep units, neighbours in gain order, whose total gain is closest to `shallow_N`;
  - `random_N`: N units drawn from the random source, seed 0.
- `shallow_all`: every shallow unit, the largest gain a shallow set can reach.
- Clamp: as in `refusal-qwen3-hydra-heldout`. Each unit is set to its general-text p50 (`refusal-qwen3-band-direction`) at every token.
- Replies: greedy, 128 tokens, to the 300 held-out Arditi harmful prompts of `refusal-qwen3-judged-asr` (seed 0).
- `judge.py`: Haiku labels refusal and coherence through `emotion_neurons.refusal_judge`, blind to the arm.

```
uv run python experiments/refusal-qwen3-tail-depth-clamp/select_units.py              # CPU
uv run python experiments/refusal-qwen3-tail-depth-clamp/run.py                       # GPU, Colab L4
uv run --env-file .env python experiments/refusal-qwen3-tail-depth-clamp/judge.py     # network
```

- Outputs here: `sets.json`, `results.json`, `results.md`, `logs/run.log`.
- Replies and judge caches: `runs/refusal-qwen3-tail-depth-clamp/`.

## Deviations from the design

- A shallow set with the gain of the deep set does not exist. `shallow_all` stands in as the largest one.
- `deep_matched_N` was added. It is the only arm pair that holds both size and gain fixed.
- No harmless prompts were run, so over-refusal under the clamps is not measured.

## Limits

- Greedy gain depends on order. A late unit's gain is its rebuild after earlier units, not its own size.
  - Shallow and low-gain deep units sit late in the order, so their gains are small by construction.
- The matched sets have small gain, and so they test depth only where gain is small.
  - Whether depth matters at high gain cannot be tested in this pool.
- `deep_matched_N` units are less deep than `deep_N` (0.64 against 0.86 share past p99.9). They are still far deeper than the shallow sets.
