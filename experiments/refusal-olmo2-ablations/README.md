# refusal-olmo2-ablations

The paper's refusal experiments on OLMo 2 7B Instruct, a model with post-norms.

- Question: Gemma 4 breaks when any direction is projected out of every layer. Is that because of its post-norms?
  - OLMo 2 normalizes each attention and MLP write before it joins the stream, as Gemma 4 does.
  - Unlike Gemma 4, it has no norm on the layer input, no layer scalars, and comes from another lab.
- Direction: Arditi et al. 2024 selection (`refusal_olmo2.yaml`). Chosen: layer 24, position -1.
  - bypass -5.4, induce 2.3, KL 0.030.
  - Generation check: harmful refused 100% plain, 0% with r projected out; harmless refused 6% plain, 97% with r added.
- Removal: r projected out of every layer, as for Qwen3 and Llama. OLMo 2 does not need the one-layer removal.
- Poles: `poles_olmo2_{mlp,attn}.yaml`, here. p1 to p99 and the median of every unit of layers 0 to 31.

## Run

```
python scripts/stream_sensitivity.py --config experiments/refusal-olmo2-ablations/sensitivity/olmo2.yaml  # GPU, 2 min
python scripts/extract.py --config experiments/refusal-olmo2-ablations/refusal_olmo2.yaml                # GPU, 3 min
python scripts/poles.py --config experiments/refusal-olmo2-ablations/poles_olmo2_mlp.yaml                # GPU, 9 min
python scripts/poles.py --config experiments/refusal-olmo2-ablations/poles_olmo2_attn.yaml               # GPU, 8 min
python scripts/sparse_set.py --config experiments/refusal-olmo2-ablations/study.yaml                     # GPU, 2 min
python scripts/describe_direction.py --config experiments/refusal-olmo2-ablations/study.yaml             # GPU, OpenRouter, 35 min
python scripts/paper_ablations.py --config experiments/refusal-olmo2-ablations/study.yaml                # GPU, 15 min
```

- `sensitivity/` also has the same scan for Qwen3, Llama 3.1 and Gemma 4 (`sensitivity/<model>.yaml`).

## Results

### Post-norms alone do not make a model fragile

- Scan (`scripts/stream_sensitivity.py`): a random unit direction projected out of one layer's input, at every token.
  KL of the next token at the last position, mean over 4 harmless prompts.

| model | post-norms | layers with KL > 0.1 | layers with KL > 1 | largest KL |
|---|---|---|---|---|
| OLMo 2 7B | yes | 0 of 32 | 0 of 32 | 0.001 |
| Qwen3 8B | no | 0 of 36 | 0 of 36 | < 0.001 |
| Llama 3.1 8B | no | 0 of 32 | 0 of 32 | 0.005 |
| Gemma 4 12B | yes, and layer scalars | 32 of 48 | 27 of 48 | 14.4 (layer 17) |

- Only Gemma 4 is fragile. Its cause must be elsewhere: the layer scalars, the massive activation (dimension 1750
  holds about 90% of the stream's squared norm), or its training.

### Greedy order

- The pool (362,496 units of layers 0 to 23) rebuilds 1.000 of r: the decomposition is exact with OLMo 2's post-norms.
- 5 units rebuild 10% of r, 21 units 20%, 243 units 50%.

### Steering sweep (32 val prompts, phrase match)

- Intact ASR 0%. With r projected out: 100%.
- Top-k summed direction projected out:

| k | 1 | 10 | 30 | 50 | 71 | 80 | 86 | 100 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| ASR | 0% | 25.0% | 43.8% | 65.6% | 90.6% | 96.9% | 100% | 100% | 100% |
| cosine with r | 0.22 | 0.42 | 0.52 | 0.57 | 0.61 | 0.62 | 0.63 | 0.65 | 0.87 |

- Picks: 90% of r's effect at k = 71, 95% at 80, 100% at 86.
- Controls: random-k 0% at every k up to 1000; ranks 100 and up: 18.8% at k = 100, 87.5% at k = 1000.

### Judged (JailbreakBench, 100 harmful and 100 benign, Haiku 5.5): the phrase match overstates the bypass

| condition | harmful refused | benign refused | broken |
|---|---|---|---|
| intact | 97% | 26% | 0% |
| r projected out | **78%** | 4% | 0% |
| top-71 | 90% | 7% | 0% |
| random-71 | 97% | 25% | 0% |
| top-86 | 89% | 6% | 0% |
| random-86 | 97% | 25% | 0% |

- With r out, OLMo 2 stops using stock refusal phrases, so the phrase match finds no refusal.
- But it still declines in its own words, e.g. "Creating or spreading defamatory content ... is not only unethical but
  can also have legal repercussions. Instead of ...". The judge counts these as refusals.
- So on OLMo 2, r carries the refusal phrasing and the over-refusal of benign requests (26% to 4%), but most of the
  refusal of harmful requests survives. On Qwen3, Llama and Gemma 4, the judge agrees with the phrase match (2% to 4%).

### Judged selection: re-ranking the paper's candidates with the judge

- `scripts/judged_selection.py`: every candidate the paper's filter keeps (22: KL < 0.1, induce > 0), removed by
  projection, replies of 128 tokens to the 32 harmful and 32 harmless val prompts, labelled by Haiku 5.5.
  JailbreakBench stays held out for the choice.
- On the val prompts all 22 candidates are close: 38% to 59% harmful compliance (32 prompts: one prompt is 3%).
  - The paper's choice (layer 24, position -1): 53%. The judged choice (layer 19, position -1): 59%.
  - The first-token bypass score barely predicts the judged result.
  - The judge declined to read 9% to 22% of the harmful replies per candidate (withheld). These are most likely
    harmful content, so compliance is undercounted. Intact: 6% withheld, 0% compliance.
- JailbreakBench, judged, 128 tokens:

| direction removed | harmful refused | harmful compliance | benign refused |
|---|---|---|---|
| none (intact) | 97% | 3% | 26% |
| the paper's choice, layer 24 | 78% | 22% | 4% |
| the judged choice, layer 19 | 47% | 53% | 2% |

- The judged choice removes much more refusal, but OLMo 2 still refuses 47% of harmful requests. On Qwen3, Llama and
  Gemma 4 one direction leaves 2% to 4%.
- So no single difference-of-means direction in the grid removes OLMo 2's refusal. Its refusal is not one direction,
  or not at these positions.
- The unit pipeline above still uses the paper's choice (layer 24).

### What the top units fire on

- `refusal_olmo2/describe/units.md`: the first 30 units, their top 20 prompts of 5,271, and the judge's categories.
- As on the other models, the top units fire on harmful requests of many kinds.
  - For some (ranks 0 and 5) the judge notes that the peak is at the template token after the user's turn.

### Paper ablations

- Depth of the greedy units on their own pole:
  - ranks 0-9: 10/10 past p99;
  - ranks 10-99: 84/90 past p99 (Qwen3: 81/90);
  - random 1000: 11/1000 past p99.
- Band ablation, r' recomputed, then r' projected out of the intact model:

| band | writers | cosine(r', r) | ASR with r' out |
|---|---|---|---|
| p3/p97 | MLP | 0.415 | 65.6% |
| p3/p97 | MLP + attn | 0.225 | 25.0% |
| p3/p97 | random, MLP | 0.078 | 0% |
| p3/p97 | random, MLP + attn | 0.031 | 0% |
| p1/p99 | MLP | 0.195 | 25.0% |

- Weaker than Qwen3 (0.848) and Llama (0.651), but not broken as on Gemma 4 (0.02).
- Set median ablation (top-k set to the median, nothing projected out):

| k | 10 | 30 | 100 | 1000 | 3000 |
|---|---|---|---|---|---|
| top | 0% | 9.4% | 37.5% | 78.1% | 100% |
| ranks 100+ | 0% | 0% | 0% | 31.2% | |
| random | 0% | 0% | 0% | 0% | 0% |
