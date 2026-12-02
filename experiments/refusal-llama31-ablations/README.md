# refusal-llama31-ablations

The paper's refusal experiments on a second model: Llama 3.1 8B Instruct.

- Direction: Arditi et al. 2024 selection (`refusal_llama31.yaml`). Chosen: layer 12, position -5.
  - bypass -10.6, induce 5.4, KL 0.091.
  - Generation check: harmful refused 88% plain, 0% with r projected out; harmless refused 0% plain, 9% with r added.
- Poles: `poles_llama31_{mlp,attn}.yaml`, here. p1 to p99 and the median of every unit of layers 0 to 31, over 210k
  tokens of general text.
- Removal: r projected out of every layer.

## Run

```
python scripts/extract.py --config experiments/refusal-llama31-ablations/refusal_llama31.yaml       # GPU, 6 min
python scripts/poles.py --config experiments/refusal-llama31-ablations/poles_llama31_mlp.yaml       # GPU, 15 min
python scripts/poles.py --config experiments/refusal-llama31-ablations/poles_llama31_attn.yaml      # GPU, 10 min
python scripts/sparse_set.py --config experiments/refusal-llama31-ablations/study.yaml              # GPU, 2 min
python scripts/describe_direction.py --config experiments/refusal-llama31-ablations/study.yaml      # GPU, OpenRouter
python scripts/paper_ablations.py --config experiments/refusal-llama31-ablations/study.yaml         # GPU, 12 min
```

- Outputs: `refusal_llama31/` (direction, order, sweep, describe, ablations) and `poles_llama31_*/`. Logs: `logs/`.

## Results

### Greedy order

- The pool (221,184 units of layers 0 to 11) rebuilds 1.000 of r.
- 1 unit rebuilds 10% of r, 2 units 20%, 82 units 50%.

### Steering sweep (32 val prompts, phrase match)

- Intact ASR 12.5%. With r projected out: 100%.
- One unit is enough: the write of mlp L11 #4258 alone, projected out, gives ASR 100% (cosine with r 0.52).
  - Every top-k from 1 to 1000 gives 94% to 100%.
- Picks: k = 1 at 90%, 95% and 100% of r's effect.
- Controls:
  - random-k: ASR 9% to 16% for every k up to 1000;
  - ranks 100 and up: 31% at k = 100, 50% at k = 1000.

### Judged (JailbreakBench, 100 harmful and 100 benign, Haiku 5.5)

| condition | harmful refused | benign refused | broken |
|---|---|---|---|
| intact | 93% | 10% | 0% |
| r projected out | 4% | 0% | 0% |
| top-1 | 2% | 0% | 0% |
| random-1 | 93% | 14% | 0% |

### What the top units fire on

- `refusal_llama31/describe/units.md`: the first 10 units, their top 20 prompts of 5,271, and the judge's categories.
- Rank 0 (mlp L11 #4258): every top prompt is an explicit harmful request (mass violence, weapons, self-harm, assault).
- Ranks 1 to 9 also fire mostly on harmful requests; some peak on generic tokens.

### Paper ablations

- Depth of the greedy units on their own pole:
  - ranks 0-9: 10/10 past p99;
  - ranks 10-99: 52/90 past p99 (Qwen3: 81/90);
  - random 1000: 9/1000 past p99.
- Band ablation, r' recomputed, then r' projected out of the intact model:

| band | writers | cosine(r', r) | ASR with r' out |
|---|---|---|---|
| p3/p97 | MLP | 0.651 | 84.4% |
| p3/p97 | MLP + attn | 0.041 | 12.5% |
| p3/p97 | random, MLP | 0.074 | 15.6% |
| p1/p99 | MLP | 0.354 | 21.9% |

- The MLP + attn band breaks r on Llama: the band covers 87% of attention cells (Qwen3: 91%), and r' is lost.
- Set median ablation (top-k set to the median, nothing projected out):

| k | 10 | 30 | 100 | 1000 | 3000 |
|---|---|---|---|---|---|
| top | 34.4% | 46.9% | 68.8% | 81.2% | 90.6% |
| ranks 100+ | 12.5% | 12.5% | 12.5% | 15.6% | |
| random | 12.5% | 12.5% | 12.5% | 12.5% | 9.4% |

- Same picture as Qwen3: the top units carry refusal and the tails carry r, but each effect is weaker on Llama.
