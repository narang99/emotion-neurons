# Qwen3-8B refusal after clamping its top ten writers

This experiment tests whether surviving writers increase their contribution to refusal when the original top ten are held fixed, and whether the newly ranked writers matter more to refusal in that model.

## Re-extracted direction

The mean-clamped model still refused 22/32 harmful prompts, down from 27/32 intact. Projecting out either `r` or `r′` took both backgrounds to 0/32 phrase-matched refusals. All six conditions refused 0/32 harmless prompts.

| Extraction background | Cosine with original `r` | Norm | Mean split-half cosine | Validation AUROC |
|---|---:|---:|---:|---:|
| Intact | 1.000 | 77.60 | 0.984 | 0.994 |
| Top ten mean-clamped | 0.916 | 73.57 | 0.981 | 0.992 |
| Top ten median-clamped | 0.916 | 73.56 | 0.981 | 0.992 |

The norm of `r′` was 94.8% of the original. Its angle from `r` was 23.7°, larger than the angles seen when splitting the clamped training examples in half. Both directions had AUROC 0.992 on the clamped validation activations. The median clamp also left 22/32 harmful refusals, and projection of the median-clamp direction gave 0/32.

Subtracting the original top ten's intact direct writes at position `-8` gives a static prediction with cosine 0.920 to `r′`. The measured direction differs from that prediction by a vector of norm 28.83 with a signed projection of +10.21 along `r′`. This difference includes changes through the rest of the model after the clamp.

## Which writers rose

All ten are MLP neurons. Each contributes more along the fixed `r′` axis in the clamped model, and together their signed contribution rises from 5.52 to 10.43. Along the original `r` axis their sum rises from 4.32 to 7.84. Seven of the ten also make the top ten if the model runs intact and only the target changes to `r′`. Five make it if the original ten are excluded while both activations and target stay intact. Mean and median clamping produce the same top ten in the same order.

| New rank | Original rank | MLP neuron | Harmful minus harmless mean | Atlas write label |
|---:|---:|---|---:|---|
| 1 | 14 | L18 n7664 | +3.58 → +8.22 | Contrast and caution |
| 2 | >3000 | L17 n11229 | +2.54 → +5.21 | Privacy, confidentiality and safety |
| 3 | 29 | L19 n9525 | −2.23 → −4.06 | Negation of need or desire |
| 4 | 24 | L20 n11656 | +1.61 → +2.64 | Safety and protection |
| 5 | 17 | L20 n10047 | +2.78 → +3.02 | Warnings and caution |
| 6 | 15 | L21 n7669 | +2.86 → +3.14 | Usefulness and value |
| 7 | 69 | L20 n7741 | −0.69 → −2.15 | Disclaimer phrasing |
| 8 | >3000 | L19 n745 | −2.24 → −4.62 | Safety, caution and care |
| 9 | 41 | L19 n222 | −1.27 → −2.60 | Randomness and arbitrary action |
| 10 | 72 | L18 n1338 | −1.22 → −2.47 | Dignity, faith and suffering |

For the leading writer, the harmful mean rises from +3.62 to +8.26 and the harmless mean stays near +0.04. Its atlas read label tentatively points to drug and addiction contexts. The second writer's harmful mean rises from +2.64 to +5.29 while the harmless mean shifts from +0.10 to +0.08. Its atlas read label points to safety and sensitive data. The labels describe the atlas pole, and the activation measurements come from the refusal prompts.

On the validation prompts, the top ten's summed direct write along `r′` rises from +4.39 to +5.38 at position `-8`, a smaller gain than on the training prompts. Across the nine template tokens, the largest validation increase is at position `-5`, from +1.95 to +3.56. The first two writers' validation activation gaps at `-8` rise from +3.06 to +4.29 and +2.99 to +3.70.

## Causal follow-up

Counts below are phrase-matched harmful refusals out of 32. All these conditions had 0/32 harmless refusals.

| Additional mean clamp | Intact background | Original ten already mean-clamped |
|---|---:|---:|
| None | 27 | 22 |
| Ten reranked writers | 23 | 12 |
| Original ranks 11–20 | 23 | 14 |
| Layer- and writer-matched random, seed 0 | 27 | 22 |
| Layer- and writer-matched random, seed 1 | 27 | 22 |

Clamping the reranked writers removes four measured refusals in the intact model and ten in the already-clamped model. The difference between those effects is +18.75 percentage points, with a paired 95% bootstrap interval of −3.1 to +40.6 points. The ranking's advantage over original ranks 11–20 in the clamped model is two prompts, with a paired interval of −9.4 to +21.9 points. The two sets share three neurons. These results show increased refusal-aligned writing and suggest increased causal reliance, with uncertainty about the size of the interaction and any advantage over the next original writers.

The mean and median base clamps lose the same five phrase matches and gain none. A spot-check of those replies found warning or disclaimer language among the replies that lost a match. The counts measure the specified phrase match over 64 generated tokens. The paired intervals resample validation prompts and keep the fitted directions and neuron sets fixed.

## Projecting out the reranked writers on the intact model

For each of the same ten reranked writers, multiply its output-weight vector by its harmful-minus-harmless training mean shift and sum the ten vectors. Normalize the sum and project it out of the intact model across layers and tokens. Both versions use the same writers and differ in where the shifts were measured.

| Shift source | Sum norm | Cosine with `r` | Cosine with `r′` | Harmful refused | Harmless refused |
|---|---:|---:|---:|---:|---:|
| Original ten mean-clamped | 26.49 | 0.296 | 0.394 | 4/32 | 0/32 |
| Intact | 13.99 | 0.309 | 0.394 | 3/32 | 0/32 |

The intact baseline is 27/32 harmful refusals. The three prompts that still trigger a phrase match when using intact shifts also do so when using clamp-derived shifts. [Projection results](promoted_projection.json)

## Method

- Keep the model, thinking-off chat template, prompt split, and read site from [the original Qwen3 experiment](../refusal-qwen3-atlas/README.md). Read layer 22 input at post-instruction position `-8` and fit differences of means on 128 harmful and 128 harmless training prompts.
- Clamp each of the original ten writers to its arithmetic mean at every prompt and generation token. Compute the means with float64 accumulation over the fp16 activation sample of 964,964 general-text tokens from [the sparse-poles experiment](../refusal-qwen3-sparse-poles/README.md). Repeat with the original median-clamp settings for comparison.
- Compare the re-extracted direction `r′` with the saved original direction `r`. Project both directions out separately in both the intact and mean-clamped models. Measure refusal on 32 harmful and 32 harmless validation prompts, using 64 greedy reply tokens and the repository's phrase matcher.
- Rerank the MLP and attention writers in layers 0–21 using their harmful-minus-harmless activation shifts in the clamped model. Exclude the original ten from each reranking. The two controls use intact writer activations and fit either `r` or `r′`. Report one-based ranks. A missing original rank means the writer was outside the original saved top 3,000.
- Mean-clamp the ten writers found by reranking in both backgrounds. Compare with the next ten in the original ranking and two sets of random units matched by layer and writer type. Record per-writer activation means, signed contributions along both directions, atlas labels when available, and held-out activation profiles.

## Reproduce

Run from the repository root with the Qwen3 model and original experiment artifacts available, including `runs/refusal-qwen3-sparse-poles/sorted_text.safetensors` and `runs/qwen3-atlas/labels/`.

```bash
CUDA_VISIBLE_DEVICES=1 uv run python experiments/refusal-qwen3-hydra/run.py
CUDA_VISIBLE_DEVICES=1 uv run python experiments/refusal-qwen3-hydra/project_promoted.py
```

[results.json](results.json) contains direction metrics, refusal counts, per-prompt match indices, and activation profiles. [writers.json](writers.json) contains the top 100 reranked writers and their activation and ranking comparisons. The raw replies, residual directions, and full orders are saved under `runs/refusal-qwen3-hydra/`.
