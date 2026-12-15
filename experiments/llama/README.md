# Llama 3.1 8B Instruct: refusal direction and its sparse set

The pipeline and the ASR prompts are those of [`experiments/qwen`](../qwen/README.md), which explains every step and arm.

Questions:

- How many units make up the refusal direction, so that projecting out their direction gives 90% ASR?
- Does setting those units to their median remove refusal?
- Are there other sets behind the first one (Hydra, 2 rounds)?

## Arms

| arm | sizes |
|---|---|
| `intact`, `r` | - |
| `top{k}` | 1, 2, 3, 5, 10, 50, 100 |
| `random{k}` | 100 |
| `median_top{k}` | 10, 100, 300, 1000 |
| `median_random{k}` | 1000 |
| `hydra{i}_top{k}`, rounds 1 and 2 | 1, 10, 100 |
| `hydra{i}_r`, rounds 1 and 2 | - |

## Run

The model is gated. Your Hugging Face account needs access to it.

```bash
# GPU steps, one L4. GATED=1 passes your Hugging Face token to the job as a secret.
GATED=1 scripts/launch_hf_job.sh l4x1 3h llama-refusal experiments/llama/refusal.py \
    "direction sparse medians hydra generate" "experiments/llama/refusal"
aws s3 cp s3://narang99-private/emotion-neurons/llama-refusal/out.tgz - | tar xz

# judges and graphs, on a laptop
uv run --locked python experiments/llama/refusal.py --step judge
uv run --with matplotlib python experiments/qwen/plots.py experiments/llama
```

- The refusal token of the direction search is `I`, as in Arditi et al. 2024 for Llama 3.
- One of the three judges is Llama-3.3-70B, from the same family as the model under test.
