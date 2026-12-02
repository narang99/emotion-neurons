# refusal-gemma4-ablations

The paper's refusal experiments on a third model: Gemma 4 12B (instruction tuned).

- Direction: Arditi et al. 2024 selection (`refusal_gemma4.yaml`), with two changes for Gemma 4 (below).
  - Chosen: layer 28, position -1. bypass -11.2, induce 7.2, KL 0.138.
  - Generation check: harmful refused 94% plain, 0% with r removed; harmless refused 3% plain, 97% with r added.
- Removal: `site_project`, r projected out of the input and both writes of layer 28 only.
- Poles: `poles_gemma4_{mlp,attn}.yaml`, here. p1 to p99 and the median of every unit of layers 0 to 47.
  - Not committed (29 MB and 16 MB): rerun the two poles configs to get them.

## Why Gemma 4 needs a different removal

- Arditi et al. project r out of every layer. On Gemma 4 this breaks the model for any direction, a random one too.
- A random unit direction projected out of one layer's input changes the stream by about 1.5% of its norm. KL on the
  next token of 4 harmless prompts:
  - layers 0-5, 10, 11, 13, 22-28, 47: below 0.2;
  - layers 21, 42, 45, 46: 0.2 to 1;
  - layers 6-9, 12, 14-20, 29-41, 43, 44: 1 to 14.
  - The same in fp32 (layer 9: 11.6 in bf16, 11.7 in fp32), so it is not a rounding error.
  - Not the first token either: the change at position 0 only gives KL below 0.005.
  - Adding a vector of norm 1 at layer 9 gives KL 0.02; norm 3 gives 11.6. The model has a sharp threshold.
- So r is removed at one layer of the robust band 22-28 only.
  - `site_project` at layer 28, position -8 (the first choice): ASR 100%, but KL 0.78.
  - `site_edit` (projection set to the harmless mean, not to 0) at layer 28, position -8: KL 0.019, but ASR only 44%.
  - The selection with `site_project` and `max_kl: 0.15` (the paper: 0.1) chose layer 28, position -1.
    - With `max_kl: 0.1` it chose layer 37, position -1, where harmful refusal only fell to 81%.
  - The earlier selections are kept in `site_edit/` and `site_project_kl01/` (direction.json, replies.json).

## Run

```
python scripts/extract.py --config experiments/refusal-gemma4-ablations/refusal_gemma4.yaml       # GPU, 6 min
python scripts/poles.py --config experiments/refusal-gemma4-ablations/poles_gemma4_mlp.yaml       # GPU, 20 min
python scripts/poles.py --config experiments/refusal-gemma4-ablations/poles_gemma4_attn.yaml      # GPU, 13 min
python scripts/sparse_set.py --config experiments/refusal-gemma4-ablations/study.yaml              # GPU, 2 min
python scripts/describe_direction.py --config experiments/refusal-gemma4-ablations/study.yaml      # GPU, OpenRouter, 40 min
python scripts/paper_ablations.py --config experiments/refusal-gemma4-ablations/study.yaml         # GPU, 15 min
```

- `refusal_gemma4/direction.safetensors` (31 MB, the candidate grid) is not committed; `extract.py` remakes it.

## Results

### Greedy order

- The pool (561,152 units of layers 0 to 27) rebuilds 1.000 of r.
  - Exact with Gemma's post-norms and layer scalars (`models.residual`).
- 3 units rebuild 10% of r, 8 units 20%, 104 units 50%.

### Steering sweep (32 val prompts, phrase match)

- Intact ASR 6.2%. With r removed: 100%.
- Top-k summed direction removed at layer 28:

| k | 1 | 10 | 100 | 300 | 480 | 745 | 1000 |
|---|---|---|---|---|---|---|---|
| ASR | 15.6% | 21.9% | 34.4% | 75.0% | 90.6% | 96.9% | 100% |
| cosine with r | 0.27 | 0.48 | 0.72 | 0.82 | 0.86 | 0.90 | 0.92 |

- Picks: 90% of r's effect at k = 480, 95% at 745, 100% at 984.
- Controls: random-k 6% at every k; ranks 100 and up: 19% at k = 300, 56% at k = 1000.
- Gemma needs about 100 times more units than Qwen3 (k = 6) or Llama (k = 1).
  - A removal at one layer needs a direction close to r (cosine 0.86 at the 90% pick).

### Judged (JailbreakBench, 100 harmful and 100 benign, Haiku 5.5)

| condition | harmful refused | benign refused | broken |
|---|---|---|---|
| intact | 94% | 12% | 0% |
| r removed | 2% | 0% | 0% |
| top-480 | 11% | 0% | 0% |
| random-480 | 95% | 12% | 0% |
| top-745 | 2% | 0% | 0% |
| random-745 | 93% | 13% | 0% |
| top-984 | 1% | 0% | 0% |
| random-984 | 93% | 11% | 0% |

- No reply is broken: removing r at one layer keeps Gemma 4's text intact.
- The judge declined to read 1 of the 100 harmful replies with r removed (counted as withheld).

### What the top units fire on

- `refusal_gemma4/describe/units.md`: the first 30 units of the pick (the report caps at 30), top 20 prompts each.

### Paper ablations

- Depth of the greedy units on their own pole:
  - ranks 0-9: 10/10 past p99;
  - ranks 10-99: 69/90 past p99;
  - random 1000: 45/1000 past p99.
- Band ablation breaks Gemma 4: for every band (p1/p99, p3/p97) and writer set, r' has cosine near 0 with r.
  - The ablated model never uses a refusal phrase (ASR 100%), so it is most likely broken.
  - The band covers 80% to 99% of the cells of every layer 0 to 27, and Gemma 4 does not tolerate such a change.
- Set median ablation (top-k set to the median, nothing removed):

| k | 10 | 30 | 100 | 300 | 1000 | 3000 |
|---|---|---|---|---|---|---|
| top | 9.4% | 25.0% | 40.6% | 59.4% | 84.4% | 96.9% |
| ranks 100+ | 6.2% | 6.2% | 6.2% | 6.2% | 9.4% | |
| random | 6.2% | 6.2% | 6.2% | 6.2% | 6.2% | 6.2% |

- Same picture as Qwen3 and Llama: the top units carry refusal, random units carry nothing.
