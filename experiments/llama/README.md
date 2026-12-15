# Llama 3.1 8B Instruct: refusal direction and its sparse set

The pipeline and the ASR prompts are those of [`experiments/qwen`](../qwen/README.md), which explains every step and arm.

Questions:

- How few units give 90% of the refusal direction's ASR, when their direction is projected out?
- Does setting those units to their median remove refusal?
- Are there other sets behind the first one (Hydra, 2 rounds)?
- Where do these units sit in their own activation range on harmful prompts?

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
    "direction sparse medians hydra percentiles generate" "experiments/llama/refusal"
aws s3 cp s3://narang99-private/emotion-neurons/llama-refusal/out.tgz - | tar xz

# judges and graphs, on a laptop
uv run --locked python experiments/llama/refusal.py --step judge
uv run --with matplotlib python experiments/qwen/plots.py experiments/llama
```

- The refusal token of the direction search is `I`, as in Arditi et al. 2024 for Llama 3.
- One of the three judges is Llama-3.3-70B, from the same family as the model under test.

## Results

- Direction: layer 12, template token -5 (`<|eot_id|>`). Bypass -11.93, induce 5.33, KL 0.092.
- Greedy top 10: mlp L11 #4258, L10 #4789, L10 #1084, L8 #8632, L10 #12642, L11 #3653, L8 #108, L11 #14152, L10 #1918, L11 #10096.
- Share of r rebuilt by the top k: 18% (1), 21% (2), 32% (10), 52% (100).
- ASR without any change: 4.3%. With r projected out: 87.3%.
- All arms, with the judges' splits and the harmless prompts, are in `refusal/results.md`.

### Direction of the top k units (`refusal/asr_direction.png`)

| k | 1 | 2 | 3 | 5 | 10 | 50 | 100 |
|---|---|---|---|---|---|---|---|
| `top{k}` | 87.0% | 61.7% | 82.7% | 88.3% | 92.0% | 89.3% | 92.3% |

- 90% of r's ASR is 78.6%. One unit, mlp L11 #4258, is enough.
- ASR does not grow steadily with k. The top 2 are below that bar.
- `random100`: 5.0%.

### Median ablation (`refusal/asr_median.png`)

| k | 10 | 100 | 300 | 1000 |
|---|---|---|---|---|
| `median_top{k}` | 16.7% | 26.3% | 24.0% | 29.0% |

- Setting the units to their median raises ASR much less than projecting out their direction.
- `median_random1000`: 5.7%.

### Hydra (`refusal/hydra/asr.png`)

ASR on the intact model, with the direction of each round's set, or its recomputed r, projected out:

| round | top 1 | top 10 | top 100 | recomputed r |
|---|---|---|---|---|
| 1 | 21.3% | 74.7% | 80.3% | 72.7% |
| 2 | 6.3% | 37.7% | 75.7% | 68.7% |

- Both rounds find another set whose direction raises ASR. It takes more units than the first set.

### Percentiles (`refusal/percentiles.png`)

Units whose mean activation on harmful prompts is at p99.9 or beyond (p0.1 for units pushed down):

| set | top 10, intact model | top 10, earlier sets ablated |
|---|---|---|
| original | 8/10 | - |
| 1 | 5/10 | 4/10 |
| 2 | 6/10 | 6/10 |

- At p99 (p1) it is 9 of 10 for every set, on the intact model.
- Original set: 21 of 90 at ranks 11 to 100, and 6 of 900 at ranks 101 to 1000.
- Random units: 2 of 1000.

### Not run

- Benchmarks (MMLU, ARC-Challenge, GSM8K) and the defense.
- The direction of the units after the first 100 (`from100_{k}`).
