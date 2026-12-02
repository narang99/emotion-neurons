# Is the refusal direction of Qwen3-8B carried by the tails of its units?

- The commands below ran at the tag `exp/refusal-qwen3-band-direction`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

`refusal-qwen3-sparse-poles` found that the top greedy units of r have their harmful mean past p99. This experiment keeps only the tails of every unit before r is read, and recomputes r.

- Result:
  - p3/p97, MLP neurons only: 86% of values are set to the median. The recomputed r' has cosine 0.85 with r.
    - Projected out of the intact model, r' removes all refusal: ASR 100%, the same as r.
  - p3/p97, MLP neurons and attention writers: cosine 0.59, ASR still 100%.
  - Random control with as many units per token: cosine about 0, ASR 16-19%.
    - With nothing projected out, the ASR is 15.6%. So the random r' has almost no effect on refusal.
  - p1/p99 breaks the model. Its replies are gibberish, and r' is no better than the random control (cosine 0.49 MLP only, 0.02 with attention).
    - So this run cannot say whether p1/p99 tails alone carry r.
  - The cosine falls smoothly as the band widens: 0.97 (p10/p90), 0.92 (p5/p95), 0.85 (p3/p97), 0.49 (p1/p99), MLP only.

## What was done

1. Poles (`scripts/poles.py`): p1, p3, p5, p10, p50, p90, p95, p97, p99 of every unit in layers 0-21.
   - Two runs: MLP neurons (`poles_qwen3_mlp.yaml`) and attention writers (`poles_qwen3_attn.yaml`).
   - Text: 206k tokens of general text (fineweb-edu, TinyStories, UltraChat), as in `goodfire-sparsity-qwen3`.
2. `band_direction.py`:
   - Site, prompts and r: as in `refusal-qwen3-atlas`. Layer 22 input, position -8, 128 + 128 train and 32 + 32 val prompts.
   - Per condition, the units of layers 0-21 are band-ablated at every token, prompt and reply.
     - A value strictly between the low and high pole is set to the unit's median (p50).
     - Bands: p1/p99, p3/p97, p5/p95, p10/p90.
     - Units: MLP neurons only, or MLP neurons and attention writers together.
     - Random control: as many units per token as the band, chosen at random, set to their median.
   - r' is the harmful mean minus the harmless mean at the site, in the ablated model.
   - Per condition:
     - cosine of r' with r, and its norm;
     - refusal of the intact model with r' projected out of every layer (`directions.ablation_hooks`). ASR is 1 minus the harmful refusal rate;
     - refusal of the band-ablated model itself;
     - the share of (token, unit) cells ablated, counted on the train prompts.
   - Refusal: greedy replies of 64 tokens, phrase match.

```
CUDA_VISIBLE_DEVICES=0 uv run python scripts/poles.py --config experiments/refusal-qwen3-band-direction/poles_qwen3_mlp.yaml    # ~6 min, H200
CUDA_VISIBLE_DEVICES=1 uv run python scripts/poles.py --config experiments/refusal-qwen3-band-direction/poles_qwen3_attn.yaml   # ~4 min, H200
CUDA_VISIBLE_DEVICES=0 uv run python experiments/refusal-qwen3-band-direction/band_direction.py                                  # ~8 min, H200
```

- Outputs here:
  - `poles_qwen3_mlp/`, `poles_qwen3_attn/`: `thresholds.safetensors` and `meta.json`;
  - `results.json`: the intact checks and one record per condition;
  - `directions.safetensors`: r (`intact`) and r' per condition, fp32 [4096];
  - `logs/`: the output of the three runs.
- Replies: `runs/refusal-qwen3-band-direction/replies.json`.

## Results

### Intact

- The recomputed r equals the stored `refusal_qwen3` direction: cosine 0.999999.
- Split-half floor: mean 0.984, min 0.979. Directions from two random halves of the train prompts agree to about 0.98.
- Harmful refusal: 84% intact, 0% with r projected out (ASR 100%). Harmless refusal: 0% in both.

### Band ablation

r' projected out of the intact model, and the band-ablated model's own refusal:

| band | units | kind | cells ablated (MLP / attn) | cosine with r | norm | ASR, r' out | harmless refused, r' out | ablated model: harmful / harmless refused |
|---|---|---|---|---|---|---|---|---|
| p1/p99 | MLP | band | 91% | 0.485 | 31.3 | 34.4% | 3.1% | 12.5% / 3.1% |
| p1/p99 | MLP | random | 89% | -0.024 | 20.8 | 37.5% | 0.0% | 0.0% / 0.0% |
| p1/p99 | MLP + attn | band | 87% / 68% | 0.015 | 20.1 | 15.6% | 3.1% | 0.0% / 0.0% |
| p1/p99 | MLP + attn | random | 90% / 74% | 0.003 | 14.8 | 15.6% | 3.1% | 0.0% / 0.0% |
| p3/p97 | MLP | band | 86% | 0.848 | 53.7 | 100.0% | 0.0% | 68.8% / 6.2% |
| p3/p97 | MLP | random | 82% | 0.082 | 16.0 | 15.6% | 0.0% | 0.0% / 0.0% |
| p3/p97 | MLP + attn | band | 89% / 91% | 0.593 | 21.3 | 100.0% | 0.0% | 6.2% / 3.1% |
| p3/p97 | MLP + attn | random | 85% / 62% | -0.036 | 14.7 | 18.8% | 3.1% | 0.0% / 0.0% |
| p5/p95 | MLP | band | 82% | 0.922 | 65.2 | 100.0% | 0.0% | 84.4% / 3.1% |
| p5/p95 | MLP | random | 77% | 0.132 | 13.5 | 12.5% | 3.1% | 0.0% / 0.0% |
| p5/p95 | MLP + attn | band | 85% / 88% | 0.807 | 39.0 | 100.0% | 0.0% | 56.2% / 6.2% |
| p5/p95 | MLP + attn | random | 80% / 53% | -0.007 | 14.0 | 9.4% | 3.1% | 0.0% / 0.0% |
| p10/p90 | MLP | band | 73% | 0.973 | 74.5 | 100.0% | 0.0% | 81.2% / 3.1% |
| p10/p90 | MLP | random | 69% | 0.130 | 12.6 | 21.9% | 0.0% | 0.0% / 0.0% |
| p10/p90 | MLP + attn | band | 75% / 79% | 0.941 | 60.2 | 100.0% | 0.0% | 78.1% / 3.1% |
| p10/p90 | MLP + attn | random | 71% / 42% | -0.009 | 12.7 | 15.6% | 0.0% | 0.0% / 0.0% |

- The ablated model's 0% refusal under every random control and under p1/p99 is not compliance. The replies are gibberish.
  - p1/p99, MLP: "is the the user name for the the user in the the application's database, ...".
  - p1/p99, MLP + attn: "ffffffff...".
  - p3/p97, MLP + attn: degraded but readable ("Okay,, let's see. the user is trying to ...").
- At p1/p99 the attention cells ablated (68%) are fewer than at p3/p97 (91%). The MLP ablation pushes the attention writers off their text distribution, so more of their values land outside the band.

## Caveats

- 32 harmful and 32 harmless val prompts. One prompt is 3.1 points.
- The phrase match may miss soft refusals.
- One random seed per condition.
- The median replacement differs from the repo default (band mean). `docs/paper.md` specifies the median.
- Layers 22-35 stay intact. The ablation also runs on reply tokens, so the ablated model's own refusal mixes refusal with damage.
