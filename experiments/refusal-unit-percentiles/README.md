# Where refusal neurons sit in their own activation distribution

A first look, not a proof: is a neuron's importance for refusal related to how far harmful prompts push it into its tail?

- Neurons: the first 1000 MLP neurons of the merged post5 refusal order (`refusal-multi-position`), and 1000 random MLP neurons of layers 0-17.
- Result:
  - The top neurons are pure tail behaviour. Ranks 0-9 sit beyond every one of 1M general-text tokens on harmful prompts (pole depth 100), and ranks 10-99 at a median of p99.8.
    - Harmless prompts leave the top 10 at a median depth of 11: on the other side of their median.
  - Below the top 100 the link weakens. Across the top 1000, depth against share of r: Spearman +0.22.
    - 231 of the top 1000 sit below their median on harmful prompts. They add to r through small shifts in the body of their distribution.
  - Random neurons barely move (median depth 60.7). Only 9 of 1000 reach p99 on harmful prompts.

## Method

- `read_percentiles.py` (GPU, 5 minutes on one H200):
  - each neuron's activations on 965k tokens of general text (fineweb-edu, TinyStories, UltraChat, past the 70k tokens the poles read), sorted;
  - its activations at the 5 post-instruction tokens of the 128 + 128 train prompts;
  - each prompt activation as an exact percentile of the neuron's own text distribution.
- `analyze.py` (CPU):
  - position of a neuron: the one whose greedy order gave it its largest gain (as in the merge); -1 for a random neuron in no order;
  - Δā: harmful mean minus harmless mean at that position, in raw activation units (`silu(gate) * up`);
  - pole depth: the median harmful prompt's percentile, flipped to the side Δā points to (harmful_pct if Δā > 0, else 100 - harmful_pct). 50 is the median, 99 the p99 edge, 100 past every text token;
  - share of r: (Δā w) · r / |r|², w the neuron's column of W_down, r the refusal direction at its position.
- 1M tokens resolve percentiles up to about p99.9999. A depth of 100.0 means beyond every token seen.

## Run

```
python experiments/refusal-unit-percentiles/read_percentiles.py   # neurons.safetensors; runs/refusal-unit-percentiles/
python experiments/refusal-unit-percentiles/analyze.py            # neurons.json, results.md
python experiments/refusal-unit-percentiles/plot.py               # report.html (thresholds.png, depth_bands.png are screenshots)
```

## Results

| neurons | n | median pole depth, harmful | median depth, harmless | median abs Δā | median share of r | Δā > 0 |
|---|---|---|---|---|---|---|
| merged MLP rank 0-9 | 10 | 100.0 | 11.3 | 3.677 | 0.0171 | 6 |
| rank 10-99 | 90 | 99.8 | 45.7 | 1.497 | 0.0044 | 44 |
| rank 100-999 | 900 | 96.7 | 36.2 | 0.491 | 0.0005 | 471 |
| random MLP neurons, layers 0-17 | 1000 | 60.7 | 48.4 | 0.011 | 0.0000 | 501 |

Pole depth of the harmful prompts, binned: neurons per bin, and their median share of r.

| pole depth (percentile of own distribution) | merged top 1000: n | median share of r | random: n | median share of r |
|---|---|---|---|---|
| 0-50 | 231 | 0.0005 | 375 | -0.0000 |
| 50-90 | 144 | 0.0005 | 492 | 0.0000 |
| 90-97 | 101 | 0.0004 | 96 | 0.0000 |
| 97-99 | 143 | 0.0005 | 28 | -0.0000 |
| 99-99.9 | 250 | 0.0007 | 8 | 0.0000 |
| 99.9-100 | 131 | 0.0018 | 1 | 0.0001 |

Spearman correlation of pole depth with importance:
- merged top 1000, depth against share of r: +0.22
- merged top 1000, depth against rank (lower rank = more important): -0.25
- random, depth against share of r: +0.05

- The top 10, one by one (`analyze.py` prints them): 9 of 10 sit at percentile 0.00-0.17 or 97.6-100.00 on harmful prompts.
  - Rank 0 (L15 n7782): Δā -8.16, harmful at percentile 0.00, harmless at 10.8.
  - Rank 7 (L15 n8354) is the shallowest: p97.6.

### Which depth threshold picks refusal neurons

![Neurons passing each threshold](thresholds.png)

- The random line is a false-positive rate: how often a neuron unrelated to refusal reaches the threshold on harmful prompts.
  - p99: 381 of the top 1000 pass, 9 of 1000 random (0.9%). p97: 524 against 37 (3.7%).
- "harmless < p95" also keeps the harmless median out of the pole. At p99, 294 of the 381 pass.

![Median share of r by depth band](depth_bands.png)

- Per neuron, the share of r is flat from p0 to p99 (median 0.0004 to 0.0005). It rises at p99 (0.0007) and jumps above p99.9 (0.0018).
  - So the p97-p99 band carries no more of r per neuron than neurons on the wrong side of their median.
- Together with `refusal-unit-labels` (Haiku labels predict text above p99 at 78%, p97-p99 at 54%), this sets p99 as the threshold for `refusal-unit-categories`.

## Open

- Per-prompt view: do the top neurons reach their tail on every harmful prompt, or on a subset (one harm type)? See #92.
- The 231 body neurons: what do they add, and does projecting out only their parts do anything?
