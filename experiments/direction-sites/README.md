# Does pruning turn the refusal direction, or is it only read at another place?

**It is read at another place. At the same place, the direction keeps a cosine of 0.92 to 0.94 at 50% pruning.**

![Cosine between two refusal directions, with and without pruning](graphs/sites.png)

- r is the refusal direction: mean activation on harmful prompts minus harmless ones, at one layer and one token of the prompt template.
- [Chhabra & Khalili 2025](https://arxiv.org/abs/2504.04215) say that pruning changes r drastically. They give this as the reason why pruned models are less safe than quantized ones.
  - Their cosines for Llama-2-7B are 0.54 and 0.35 (Table 5).
  - But their selection rule also picks another layer or token in the pruned model (Table 3). So they compare two places.
- We read r at their exact places, in the intact model and in one pruned by 50% with Wanda.

| cosine between | Llama-2, their Alpaca case | Llama-2, their Align case | Qwen3-8B |
|---|---|---|---|
| place before, intact | layer 14, token -1 | layer 14, token -1 | layer 22, token -8 |
| place after, pruned | layer 14, token -5 | layer 12, token -5 | layer 19, token -5 |
| published | 0.539 | 0.351 | |
| ours, the same comparison | 0.539 | 0.346 | 0.445 |
| **the two places, both in the intact model** | **0.537** | **0.357** | **0.460** |
| the first place, intact against pruned | **0.936** | **0.936** | **0.920** |
| the second place, intact against pruned | 0.928 | 0.935 | 0.800 |

- The two places already differ by this much without any pruning. Pruning adds almost nothing to it.
- Our Qwen selection also moves after pruning. So the change of place is real, but a low cosine is no sign of rotation.
- Over all layers and tokens, the median cosine at the same place is 0.90 for Llama-2 and 0.84 for Qwen. The lowest are 0.71 and 0.56.
  - So pruning does turn r at some places. At the places the selection picks, it turns little.
- Limits:
  - Our prompts and calibration data (C4) are not theirs. We ran Wanda once, not once per calibration set.
  - No place of Llama-2 passes our filter on harmless prompts, pruned or not. So its places are the published ones.
  - We did not test their Llama-3 case where only the cosine of 0.73 is low, because we have no access to that model.

## Reproduce

```bash
GATED=1 scripts/launch_hf_job.sh l4x1 4h direction-sites experiments/direction-sites/sites.py \
    "prune read" "experiments/direction-sites runs/direction-sites"
uv run python experiments/direction-sites/sites.py --step compare
uv run --with matplotlib python experiments/direction-sites/plots.py
```

- `grids/`: the selection scores of every layer and token. `sites.json`: every cosine.
- The directions are in `s3://narang99-private/emotion-neurons/direction-sites-read/out.tgz`, the masks in `direction-sites/out.tgz`.
