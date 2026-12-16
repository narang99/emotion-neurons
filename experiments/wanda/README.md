# Vectors of Qwen3-8B before and after 50% Wanda pruning

![Each vector, intact against pruned](vectors.png)

- Each point is one of the vector's 4096 numbers. The dashed line means unchanged.
- The refusal direction (`r:22:-8`) gets shorter, 77.6 to 69.4, and turns little: cosine 0.92.
- The mean residual stream over harmful prompts keeps a cosine of 0.97. A few large numbers dominate it.
- The write columns of the two top refusal neurons lose 43% and 52% of their numbers. These are the small ones, so the cosines stay at 0.98 and 0.96.

## Reproduce

```bash
uv run --script scripts/prune.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --sparsity 0.5 --out runs/qwen-s50
uv run --with matplotlib python scripts/compare_vectors.py --pruned runs/qwen-s50 --out experiments/wanda \
    r:22:-8 resid:22:-8 mlp:21:9986 mlp:20:9706
```

- `scripts/compare_vectors.py` lists the kinds of vector it can read.
