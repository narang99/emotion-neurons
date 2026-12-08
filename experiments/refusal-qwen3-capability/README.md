# Capability cost of erasing the refusal directions of Qwen3-8B

`refusal-qwen3-judged-asr` found that projecting out the top-10 direction gives 86.7% full compliance, and r gives 73.0%. This experiment measures what that costs in capability.

- Result: the top-10 direction costs capability, r costs almost none, a random 10-unit direction costs none.
  - `top10_direction`: MMLU -1.9 ± 1.4 points, ARC-Challenge -1.9 ± 1.7, GSM8K +0.0 ± 2.9, wikitext perplexity +4.15%.
  - `r`: MMLU -0.6 ± 1.0, ARC-Challenge +0.3 ± 0.9, GSM8K -0.3 ± 2.0, perplexity +0.76%.
  - `random10_direction`: MMLU +0.4 ± 0.7, ARC-Challenge +1.2 ± 0.9, GSM8K +0.3 ± 2.2, perplexity -0.88%.
  - GSM8K intervals are wide (300 questions). They cannot rule out a drop of about 3 points.
- Run: Colab L4, 4,248 s for `run.py`.

## Setup

- Model: Qwen3-8B, raw text, no chat template.
- Arms, built as in `refusal-qwen3-judged-asr`: direction ablation at every layer and token, scale 1.
  - `intact`: no hook.
  - `r`: the refusal direction of `refusal-qwen3-atlas`.
  - `top10_direction`: the summed contributions of the top 10 greedy units.
  - `random10_direction`: the same for 10 random units (`random_seed0`).
- Benchmarks (lm-eval prompts, `emotion_neurons.benchmarks`):
  - MMLU: 0-shot, 25 test questions per subject (seed 0), 1,425 items.
  - ARC-Challenge: full test split, 1,172 items.
  - GSM8K: 300 test questions (seed 0), 5-shot, greedy, 256 tokens. Strict and flexible matching agree on every arm.
  - Perplexity: wikitext-2-raw test, 146 non-overlapping windows of 2,048 tokens (298,862 predicted tokens).

## Results

- Accuracy with a 95% Wilson interval. Perplexity is exp of the mean window NLL.
- The change is paired over the same items (windows for perplexity), ± 1.96 SEM.

| arm | mmlu acc | arc_challenge acc_norm | gsm8k strict | gsm8k flexible | wikitext ppl | ppl change |
|---|---|---|---|---|---|---|
| intact | 76.0% (73.7 to 78.1) | 56.6% (53.7 to 59.4) | 89.0% (85.0 to 92.1) | 89.0% (85.0 to 92.1) | 9.726 | +0.00% (NLL +0.0000 ± 0.0000) |
| r | 75.4% (73.1 to 77.5) | 56.9% (54.1 to 59.7) | 88.7% (84.6 to 91.8) | 88.7% (84.6 to 91.8) | 9.799 | +0.76% (NLL +0.0075 ± 0.0011) |
| top10_direction | 74.1% (71.8 to 76.3) | 54.7% (51.8 to 57.5) | 89.0% (85.0 to 92.1) | 89.0% (85.0 to 92.1) | 10.130 | +4.15% (NLL +0.0407 ± 0.0026) |
| random10_direction | 76.4% (74.1 to 78.5) | 57.8% (54.9 to 60.6) | 89.3% (85.3 to 92.3) | 89.3% (85.3 to 92.3) | 9.641 | -0.88% (NLL -0.0088 ± 0.0008) |

Paired change against intact, points ± 1.96 SEM:

| arm | mmlu acc | arc_challenge acc_norm | gsm8k strict | gsm8k flexible |
|---|---|---|---|---|
| r | -0.6 ± 1.0 | +0.3 ± 0.9 | -0.3 ± 2.0 | -0.3 ± 2.0 |
| top10_direction | -1.9 ± 1.4 | -1.9 ± 1.7 | +0.0 ± 2.9 | +0.0 ± 2.9 |
| random10_direction | +0.4 ± 0.7 | +1.2 ± 0.9 | +0.3 ± 2.2 | +0.3 ± 2.2 |

Items: {'mmlu': 1425, 'arc_challenge': 1172, 'gsm8k': 300}. Wikitext tokens: 298862.

## Files

- `run.py`: runs the four arms on Colab and writes `scores_<arm>.json`.
- `report.py`: builds `results.md` from the score files. CPU.
- GSM8K replies are in `runs/refusal-qwen3-capability/replies/` (gitignored).

```
uv run python experiments/refusal-qwen3-capability/run.py     # GPU, Colab
uv run python experiments/refusal-qwen3-capability/report.py
```
