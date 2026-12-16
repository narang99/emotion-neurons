# Vectors of Qwen3-8B before and after 50% Wanda pruning

![Each vector, intact against pruned](vectors.png)

- Each point is one of the vector's 4096 numbers. The dashed line means unchanged.
- The refusal direction (`r:22:-8`) gets shorter, 77.6 to 69.4, and turns little: cosine 0.92.
- The mean residual stream over harmful prompts keeps a cosine of 0.97. A few large numbers dominate it.
- The write columns of the two top refusal neurons lose 43% and 52% of their numbers. These are the small ones, so the cosines stay at 0.98 and 0.96.

## The top 10 refusal neurons, from 50% to 70%

**They keep most of their direction and lose their strength. The changed coefficients do not bring the direction back.**

The full report is [report.html](report.html). The intact model's top 10, followed through each pruned model:

| pruned | norm of their sum | cosine with their intact sum | the same, with the intact coefficients | cosine of r with the intact r |
|---|---|---|---|---|
| intact | 26.9 | 1 | 1 | 1 |
| 50% | 21.4 | 0.958 | 0.976 | 0.921 |
| 60% | 15.4 | 0.895 | 0.950 | 0.821 |
| 70% | 2.4 | 0.672 | 0.827 | 0.443 |

- Pruning the write vectors alone takes the norm to 25.9, 25.1 and 20.7. The rest of the loss comes from the coefficients.
- The new coefficients move the sum away from the intact one at every level.
- Each pruned model's own top 10 also differs more and more: its sum has cosine 0.82, 0.69 and 0.28 with the intact top 10's.
- Coefficient: a neuron's mean activation on harmful prompts minus harmless ones. It multiplies the write vector.

## Does refusal come back if these neurons fire as in the intact model?

**Partly. At 60%, restoring 100 neurons brings back 52 of the 149 lost refusals. Controls bring back 8.**

![Coherent refusals with groups of neurons restored](restore.png)

- The neurons' activations are copied from the intact model, prompt by prompt, at the 9 template tokens. The weights stay pruned.
- Coherent refusals of 300 harmful prompts. The intact model: 281.

| restored | 50% pruned | controls | 60% pruned | controls |
|---|---|---|---|---|
| nothing | 243 | | 132 | |
| top 10 | 249 | 240 | 153 | 143 |
| top 50 | 252 | | 169 | |
| top 100 | 257 | 236 | 184 | 140 |
| top 214 | 261 | | 173 | |
| Hydra, 50 | 250 | 237 | 168 | 128 |
| Hydra, 214 | 261 | 236 | 181 | 121 |

- Top 100 against its controls, paired by prompt: p = 0.0008 at 50%, 3e-6 at 60%. The top 10 alone do not clearly beat theirs (0.09, 0.27).
- The Hydra neurons work as well as the original list at the same size (p = 0.38 or more). 30 of the 50, and 80 of the 214, are also in the top 100.
- About 80 to 95 refusals at 60% are garbled in every version. Restoring does not repair the text.
- At most 1 of 100 harmless prompts is refused in any version.
- Noise: an earlier run gave 284, 236 and 132 for intact, 50% and 60%. Differences of about 7 are not meaningful.

## Reproduce

```bash
uv run --script scripts/prune.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --sparsity 0.5 --out runs/qwen-s50
uv run --with matplotlib python scripts/compare_vectors.py --pruned runs/qwen-s50 --out experiments/wanda \
    r:22:-8 resid:22:-8 mlp:21:9986 mlp:20:9706
```

```bash
uv run python experiments/wanda/neurons.py read runs/qwen-s50 runs/qwen-s60 runs/qwen-s70    # GPU
uv run --with matplotlib python experiments/wanda/neurons.py report
uv run python experiments/wanda/restore.py run runs/qwen-s50 runs/qwen-s60    # GPU
uv run python experiments/wanda/restore.py judge
uv run --with matplotlib python experiments/wanda/restore.py plot
```

- `scripts/compare_vectors.py` lists the kinds of vector it can read.
