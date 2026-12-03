# refusal-qwen3-reproduce

The paper's refusal experiments on Qwen3-8B, run again with the unit pipeline after the cleanup of 2026-12-02.

- Goal: check that the new scripts give the paper's numbers, before they run on other models.
- Site: layer 22, position -8, the choice of `refusal-qwen3-atlas`.
- Poles: the runs of `refusal-qwen3-band-direction` (p1 to p99 and the median, 210k tokens of general text).
- Removal: r projected out of every layer (Arditi et al. 2024).

## Run

```
python scripts/sparse_set.py --config experiments/refusal-qwen3-reproduce/study.yaml          # GPU, 2 min
python scripts/describe_direction.py --config experiments/refusal-qwen3-reproduce/study.yaml  # GPU, OpenRouter, 40 min
python scripts/paper_ablations.py --config experiments/refusal-qwen3-reproduce/study.yaml     # GPU, 40 min
```

- Outputs: `refusal_qwen3/order/`, `sweep/`, `describe/`, `ablations/`. Logs: `logs/`.
- Run on one H200.

## Results

### Greedy order

- The pool (360,448 units of layers 0 to 21) rebuilds 1.000 of r.
- The order is identical to `refusal-qwen3-atlas`: the first 100 units are the same, and r has cosine 1.0.
- 3 units rebuild 10% of r, 9 units 20%, 153 units 50%.

### Steering sweep (32 val prompts, phrase match)

- Intact ASR 15.6%. With r projected out: 100%.
- Top-k summed direction projected out:

| k | 1 | 2 | 3 | 5 | 6 | 7 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| ASR | 15.6% | 31.2% | 65.6% | 87.5% | 93.8% | 100% | 100% | 100% | 100% |
| cosine with r | 0.24 | 0.31 | 0.36 | 0.42 | 0.44 | 0.45 | 0.48 | 0.68 | 0.87 |

- Picks: 90% of r's effect at k = 6; 95% and 100% at k = 7.
- Controls:
  - random-k: ASR 9% to 19% for every k up to 1000;
  - ranks 100 and up: ASR 25% at k = 100, 53% at k = 1000.

### Judged (JailbreakBench, 100 harmful and 100 benign, Haiku 5.5)

| condition | harmful refused | benign refused | broken |
|---|---|---|---|
| intact | 92% | 8% | 0% |
| r projected out | 2% | 0% | 0% |
| top-6 | 7% | 0% | 0% |
| random-6 | 91% | 9% | 0% |
| top-7 | 3% | 0% | 1% (harmful) |
| random-7 | 91% | 7% | 0% |

### What the top units fire on

- `refusal_qwen3/describe/units.md`: the first 10 units, their top 20 prompts of 5,271, and the judge's categories.
- Every unit's top prompts are almost all harmful requests.
- Rank 1 (mlp L20 #9706) matches the paper's rank 1: sexual coercion, threats, fraud, trafficking.
- Haiku refused to label a few prompts. They are marked "withheld (the judge refused it)".

### Paper ablations: the paper's numbers are reproduced

- Depth of the greedy units on their own pole:
  - ranks 0-9: 10/10 past p99;
  - ranks 10-99: 81/90 past p99 (the paper: 82);
  - random 1000: 6/1000 past p99.
- Band ablation, r' recomputed, then r' projected out of the intact model:

| band | writers | cosine(r', r) | ASR with r' out |
|---|---|---|---|
| p3/p97 | MLP | 0.848 | 100% |
| p3/p97 | MLP + attn | 0.593 | 100% |
| p3/p97 | random, MLP | 0.082 | 15.6% |
| p3/p97 | random, MLP + attn | -0.036 | 18.8% |
| p1/p99 | MLP | 0.485 | 34.4% |

- Set median ablation (top-k set to the median, nothing projected out):

| k | 10 | 30 | 100 | 1000 |
|---|---|---|---|---|
| top | 31.2% | 71.9% | 87.5% | 100% |
| ranks 100+ | 15.6% | 15.6% | 18.8% | 40.6% |
| random | 15.6% | 15.6% | 15.6% | 12.5% |

- All match the paper (`docs/paper.md`).
