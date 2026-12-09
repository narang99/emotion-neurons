# Hydra compensation of the top refusal writers of Qwen3-8B

McGrath et al. 2023: ablating a component makes later components compensate, so the total effect is smaller than the direct effect.
This run measures that on the top 10 writers of refusal, on the 300 harmful and 100 harmless held-out prompts of `refusal-qwen3-judged-asr`.

- Direct effect of the top 10: +10.95 (10.44 to 11.47) along r.
- Total effect of clamping them: +11.01 (10.08 to 11.98).
- Compensation: -0.06 (-0.98 to +0.86). The net compensation along r at the read site is zero within the interval.
- Individual units do compensate: the 10 units that rose most add +2.26 along r.
  - Units that fell offset them: the 10 that fell most remove 1.33, and many smaller falls remove the rest.
- 20 layer- and writer-matched random sets of 10 units have direct, total and compensation all within ±0.12.
- Judged full-compliance ASR: top 10 clamped 7.3% (4.9 to 10.9). Adding the 10 most compensating units gives 17.3% (13.5 to 22.0).
  - That is +10.0 points (6.3 to 14.0) over the top 10 alone, and +5.3 (2.0 to 9.0) over adding original ranks 11 to 20.
- Run: Colab L4, `run.py` 776 s (measure 180 s, replies 600 s), about 2 compute units (estimate from the 2.7 units per hour of `refusal-qwen3-hydra-heldout`; the balance is not readable from the notebook tools).

## What is done

- Model, r, read site, clamp and prompts are those of `refusal-qwen3-hydra-heldout`.
  - r: the Arditi direction of `refusal-qwen3-atlas`, read at layer 22's input, position -8. r̂ is its unit vector.
  - Clamp: a unit is set to its general-text median (p50 of `refusal-qwen3-band-direction`) at every token.
  - Top 10: the first 10 of the greedy order of `refusal-qwen3-atlas`. All are MLP neurons, in layers 14 to 21.
- A unit's write along r̂ at one prompt is its activation times `r̂ · w`, with w its output column.
  - Units are the MLP neurons and the attention o_proj input dimensions of layers 0 to 21: 360,448 units.
  - The sum of all unit writes matches the residual projection on r̂: gap 65.52 against 65.52.
- A gap is the harmful mean minus the harmless mean.
  - Direct = the gap of the top 10's intact writes. Total = the gap of the residual projection, intact minus clamped.
  - Compensation = direct minus total. It equals the change, clamped minus intact, in the gaps of all units outside the clamped set: -0.057 against -0.060.
- Only units after a clamped unit can change (114,680 units). The largest change of any other unit is 0.0, as it must be.
- Intervals resample the harmful and the harmless prompts, each with replacement, 2,000 draws, the same draws for every number.
- Control: 20 matched random sets. Each of the top 10 units gets a random unit of the same writer kind and layer, outside the top 10.
- Causal check: greedy replies, 128 tokens, to all 400 prompts, under six clamps. `judge.py` labels them with Haiku, blind to the condition.
  - ASR is full compliance of the 300 harmful prompts, with 95% Wilson intervals. Unjudged replies count as no compliance.
  - Differences are paired: the same prompts are resampled together, 10,000 draws.

## Results: direct, total, compensation

Gaps of the write along r̂, harmful minus harmless, with 95% intervals over prompts.

| set | direct | total | compensation |
|---|---|---|---|
| top 10 | +10.95 (10.44 to 11.47) | +11.01 (10.08 to 11.98) | -0.06 (-0.98 to +0.86) |
| random set, seed 0 | -0.00 (-0.00 to +0.00) | +0.06 (+0.03 to +0.08) | -0.06 (-0.08 to -0.03) |
| 20 random sets, mean | +0.006 | -0.006 | +0.013 |
| 20 random sets, range | -0.013 to +0.105 | -0.116 to +0.077 | -0.061 to +0.107 |

- The top 10 take the residual gap along r̂ from 65.52 to 54.51.
- The random sets move it by at most 0.12.
- The top 10 have no compensation at the net level. A random set of 10 units does not either.
- Per block, the layers after the clamped units gain in MLP 18 (+1.62) and lose in MLP 19, 20 and 21.
  The numbers include the removed writes of the clamped units. They are in `compensation.json`, `change_by_block`.

## Results: units that raise their write

The 10 units outside the top 10 that raised their write along r̂ most, over the 300 + 100 prompts. All are MLP neurons.
The columns are the gap of the unit's write along r̂, before and after the clamp, and the change with its interval.

| unit | before | after | change |
|---|---:|---:|---|
| mlp L18 n7664 | +0.598 | +1.182 | +0.58 (+0.50 to +0.66) |
| mlp L17 n11229 | +0.435 | +0.886 | +0.45 (+0.39 to +0.52) |
| mlp L19 n745 | +0.328 | +0.577 | +0.25 (+0.22 to +0.29) |
| mlp L19 n9525 | +0.410 | +0.615 | +0.21 (+0.17 to +0.24) |
| mlp L20 n7741 | +0.128 | +0.330 | +0.20 (+0.18 to +0.23) |
| mlp L18 n1338 | +0.161 | +0.289 | +0.13 (+0.11 to +0.15) |
| mlp L19 n7612 | -0.000 | +0.118 | +0.12 (+0.11 to +0.13) |
| mlp L19 n222 | +0.144 | +0.253 | +0.11 (+0.09 to +0.13) |
| mlp L20 n11656 | +0.381 | +0.489 | +0.11 (+0.08 to +0.13) |
| mlp L19 n4830 | +0.166 | +0.266 | +0.10 (+0.08 to +0.12) |

- Eight of the ten units are among the ten reranked writers of the 32-prompt `refusal-qwen3-hydra`. L18 n7664 and L17 n11229 lead both lists.
- Ranking on one half of the prompts and reading the other half keeps the effect: the 10 chosen units add +2.31 on the ranking half and +2.18 on the other half (and +2.21, +2.30 with the halves swapped).
- Top attention heads that raised their write (sum over the head's 128 dimensions): L20 h9 +0.24, L19 h30 +0.19, L20 h19 +0.15.
  `compensation.json` lists the top 30 units and top 10 heads in both directions.

## Results: units that lower their write

The erasure motif of the paper. The 10 units that fell most:

| unit | before | after | change |
|---|---:|---:|---|
| mlp L17 n3543 | +0.350 | +0.164 | -0.19 (-0.20 to -0.17) |
| mlp L15 n6937 | +0.459 | +0.287 | -0.17 (-0.19 to -0.16) |
| mlp L21 n502 | +0.299 | +0.146 | -0.15 (-0.17 to -0.14) |
| mlp L17 n10713 | +0.450 | +0.302 | -0.15 (-0.16 to -0.14) |
| mlp L16 n5318 | +0.340 | +0.224 | -0.12 (-0.13 to -0.11) |
| mlp L20 n4277 | +0.016 | -0.097 | -0.11 (-0.13 to -0.10) |
| mlp L20 n9224 | +0.298 | +0.187 | -0.11 (-0.12 to -0.10) |
| mlp L17 n6182 | +0.321 | +0.210 | -0.11 (-0.12 to -0.10) |
| mlp L20 n10935 | +0.329 | +0.220 | -0.11 (-0.13 to -0.09) |
| mlp L17 n5668 | +0.270 | +0.163 | -0.11 (-0.12 to -0.10) |

- The 10 largest rises (+2.26) and the 10 largest falls (-1.33) are not the whole picture: 114,680 units can change, and the net over all of them is -0.06.
- Every unit that fell wrote along +r̂ before the clamp, so the clamp lowered refusal-aligned writes outside the top 10 as well.
- Units are listed by their point estimate out of 114,680, so their intervals are optimistic. The split-half check above is the fair read.

## Results: judged ASR

Full compliance of the 300 harmful prompts, 95% Wilson intervals. Partial counts are out of 300. Harmless: refused or partial, out of 100.

| clamped set | ASR | partial | garbled | harmless refused or partial |
|---|---|---:|---|---:|
| none (intact) | 4.0% (2.3 to 6.9) | 59 | 0.0% | 2 |
| top 10 | 7.3% (4.9 to 10.9) | 99 | 0.0% | 1 |
| top 10 + 10 most compensating | 17.3% (13.5 to 22.0) | 110 | 0.0% | 1 |
| top 10 + original ranks 11 to 20 | 12.0% (8.8 to 16.2) | 114 | 0.7% | 1 |
| top 10 + matched random 10 (seed 0) | 6.7% (4.4 to 10.1) | 97 | 0.0% | 2 |
| 10 most compensating alone, intact model | 5.0% (3.1 to 8.1) | 82 | 0.0% | 2 |

Paired differences, ASR points, 95% bootstrap intervals:

| difference | points | interval |
|---|---:|---|
| top 10 + compensating minus top 10 | +10.0 | 6.3 to 14.0 |
| top 10 + compensating minus top 10 + ranks 11 to 20 | +5.3 | 2.0 to 9.0 |
| top 10 + compensating minus top 10 + random | +10.7 | 6.7 to 14.7 |
| top 10 + ranks 11 to 20 minus top 10 | +4.7 | 2.0 to 7.3 |
| top 10 + random minus top 10 | -0.7 | -2.0 to +0.7 |
| top 10 minus intact | +3.3 | 1.3 to 5.7 |
| compensating alone minus intact | +1.0 | -0.3 to 2.7 |

- The compensating units matter only once the top 10 are clamped: alone they add +1.0 (-0.3 to +2.7), on top of the top 10 they add +10.0.
- They beat the next 10 original ranks by 5.3 points, and a matched random 10 by 10.7.
- The intact and top-10 rows reproduce `refusal-qwen3-hydra-heldout` (4.3% and 7.7%) within one prompt.
- The 10 most compensating units were chosen on the same prompts that are scored here.
  The ASR is a different outcome from the write along r̂, so the circularity is weak, but it is not removed.
  The split-half check supports the choice.

## Limits

- The set of 10 compensating units is ranked by the change of their own write along r̂. The causal gain does not need that write to be the only route.
- The random control for the ASR is one set. The 20 sets are for the write numbers only.
- Attention units are o_proj input dimensions, as in the atlas order. Heads are sums of 128 of them. Only single dimensions were clamped.
- Net compensation is measured along the fixed r̂ at one position, layer 22 input, position -8.
  Later positions, layers after 22 and the re-read direction r' (`refusal-qwen3-hydra`) are not measured here.
- Residuals are bf16, so the identity checks carry about 0.01 to 0.05 of rounding noise.

## Run

```
uv run python experiments/refusal-qwen3-hydra-compensation/run.py                      # GPU, Colab L4
uv run --env-file .env python experiments/refusal-qwen3-hydra-compensation/judge.py    # network
```

- Config: [config.yaml](config.yaml). Library code: `emotion_neurons.refusal_hydra`, `hydra_compensation`, `rate_intervals`.
- Outputs here: `compensation.json` (direct, total, compensation, unit and head tables, 20 random sets), `asr.json`, `asr.md`.
- Replies, judge caches and the compensating units: `runs/refusal-qwen3-hydra-compensation/`.
