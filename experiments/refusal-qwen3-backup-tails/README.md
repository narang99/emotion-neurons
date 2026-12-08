# refusal-qwen3-backup-tails

## Question

- Each round of `refusal-qwen3-hydra-heldout` clamps the units found so far and picks 10 backup units.
- Are those backups tail units, like the top 10?
  - A tail unit fires past p99.9 of ordinary text on harmful prompts.
- Does the clamp push the backups further into their tails?

## What was done

- Units (610):
  - `top10`: the first 10 units of the greedy order of `refusal-qwen3-atlas`;
  - `backup`: the 10 units added in each of the 30 hydra rounds (300 units);
  - `random`: 300 units of the random order of the atlas, none in the sets above (the control).
- Ordinary text: the 1M tokens of `refusal-qwen3-sparse-poles`, same corpora, windows and skips.
  - Each unit's values are sorted to give its p0.1 and p99.9 edges.
- Prompts: the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`.
  - Read at the site of r (layer 22 input, position -8).
  - Conditions: intact, and the clamp of each round k (the set clamped when round k picked its backups).
  - The clamp is mean ablation to the p50 of the band thresholds.
- Side of a unit: the sign of its harmful-minus-harmless shift when it was picked.
  - Random units have no picking shift: their side is the sign of the intact held-out shift.
- Per round, over the 10 backups of that round:
  - `means past`: units whose harmful-prompt mean is past p99.9;
  - `prompt share`: median share of single harmful prompts past p99.9.

## Commands

- `uv run python experiments/refusal-qwen3-backup-tails/run.py` (Colab L4, 494 s)
  - Writes `backup_acts.safetensors`.
- `uv run python experiments/refusal-qwen3-backup-tails/analyze.py` (CPU)
  - Writes `results.json` and `results.md`.

## Results

Top 10, intact: 10/10 means past p99.9. Median prompt share 0.822 on harmful prompts, 0.0 on harmless.

| round | clamped | backups clamped: means past | clamped: prompt share | backups intact: means past | intact: prompt share | random 300 clamped: means past |
|---|---|---|---|---|---|---|
| 0 | 10 | 10/10 | 0.692 | 8/10 | 0.570 | 2/300 |
| 1 | 20 | 6/10 | 0.533 | 8/10 | 0.593 | 1/300 |
| 2 | 30 | 5/10 | 0.308 | 3/10 | 0.277 | 1/300 |
| 4 | 50 | 1/10 | 0.293 | 4/10 | 0.323 | 1/300 |
| 10 | 110 | 0/10 | 0.112 | 0/10 | 0.133 | 1/300 |
| 20 | 210 | 0/10 | 0.063 | 0/10 | 0.038 | 1/300 |
| 29 | 300 | 0/10 | 0.017 | 0/10 | 0.010 | 1/300 |

All 30 rounds are in `results.md`.

- The first backups are tail units: round 0 has 10/10 means past p99.9 under the clamp, round 1 has 6/10.
- The tails thin out fast.
  - From round 5 on, at most 2 of 10 backups have a mean past p99.9, and from round 19 at most 1.
  - Late backups (round 10 and later) fire past p99.9 on only 0 to 11% of harmful prompts.
- The clamp does not push backups deeper into their tails.
  - Clamped and intact values are close in every round.
  - The clamp does not change them much, except in round 0 (10/10 clamped against 8/10 intact).
- Harmless prompts stay at 0.0 share in every round, so the late backups do not fire on harmless text either.
- The random control stays at 1 to 2 of 300 past p99.9, with 0.0 prompt share.
  - The early backups are far above this baseline.
  - The late backups are above it only in prompt share, not in means past.
