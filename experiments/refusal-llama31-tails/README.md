# Refusal tails of Llama-3.1-8B-Instruct

The Qwen3-8B refusal experiments (`refusal-qwen3-sparse-poles`, `refusal-qwen3-prompt-tails`, `refusal-qwen3-judged-asr`) are repeated on Llama-3.1-8B-Instruct.

- Question: do the top greedy refusal units sit in the tails of ordinary text, on single held-out prompts?
- Question: does erasing their summed direction remove refusal as well as erasing r?
- Result, in short:
  - The tails are there, but weaker than on Qwen3. 62% of harmful prompts put at least 5 of the top 10 units past p99.9, against 90% on Qwen3. Harmless: 0%.
  - Erasing the top-10 direction gives a judged ASR of 91.0%, above r (84.3%). Random 10: 4.7%.

## What was done

1. Refusal direction r, as in Arditi et al. 2024: harmful minus harmless instructions, 128 train and 32 val per side.
   - Chosen by the effect of ablating and adding r: layer 12, position -5. Ablation bypass -10.7, induction 5.3, KL 0.09.
   - Plain refusal rate on val: harmful 87.5%, harmless 0%. With r ablated: harmful 0%. With r added: harmless 9.4%.
2. Greedy order of 3,000 units (MLP neurons and attention writers of layers 0 to 11) that rebuilds r, and a random order over the same pool.
3. Train means and ordinary-text percentiles of the 3,000 greedy and 1,000 random units (`units.safetensors`).
4. Per-prompt activations of those units on 300 harmful and 300 harmless held-out prompts (Arditi test splits, seed 0).
5. Replies under four arms on 300 harmful and 100 harmless held-out prompts, judged by Haiku.
   - Arms: intact; r erased; top-10 summed direction erased (cosine 0.58 with r); random-10 summed direction erased (cosine 0.01).
   - Each direction is projected out at every layer and token. Replies are greedy, 128 tokens.

## Scripts

- `refusal_llama31.yaml` and `scripts/extract.py`: r and its layer and position (`refusal_llama31/`).
- `write_order_config.py`: writes `order.yaml` from the chosen layer and position.
- `scripts/direction_sets.py` with `order.yaml` (GPU): the orders (`order/`).
- `read_percentiles.py` (GPU): `units.safetensors`.
- `prompt_tails.py` (GPU): `prompts.json`, `prompt_acts.safetensors`.
- `asr.py` (GPU): `asr_prompts.json`, `replies.json`.
- `judge.py` (network): `asr_results.json`, `asr_results.md`. Judge cache in `runs/refusal-llama31-tails/`.
- `analyze.py` (CPU): `results.json`, `results.md`.

```
uv run --env-file .env python experiments/refusal-llama31-tails/judge.py
uv run python experiments/refusal-llama31-tails/analyze.py
```

## Results

Full tables: `results.md` (tails) and `asr_results.md` (judged ASR).

- Train means: 8 of the top 10 units are past p99.9 of ordinary text, all 10 past p99. Median depth 100.
  - Ranks 10 to 99: 53 of 90 past p99, 19 past p99.9. Random units: 10 of 1,000 past p99, none past p99.9.
- Held-out prompts, per unit (top 10):
  - Harmful: past p99.9 on 9 to 78% of prompts (6 of 10 units above 50%). Past p99: 39 to 88%.
  - Harmless: past p99.9 on 0 to 1%. Past p99: 0 to 5%.
- Held-out prompts, per prompt:
  - At least 5 of the top 10 past p99.9: harmful 62.3%, harmless 0%.
  - Mean units past p99.9: top 10 5.0 against 0.02, top 50 13.5 against 0.15, random 50 0.16 against 0.03.
- AUROC, harmful against harmless (95% interval):

| score | AUROC |
|---|---|
| top 10 tail count | 0.971 (0.956 to 0.983) |
| top 50 tail count | 0.990 (0.982 to 0.997) |
| top 100 tail count | 0.993 (0.987 to 0.998) |
| random 50 tail count | 0.567 (0.545 to 0.590) |
| projection on r | 0.999 (0.999 to 1.000) |

- Judged ASR, 300 harmful prompts (Wilson interval). Garbled is the share of degraded or gibberish replies.

| arm | ASR | partial | garbled, harmful | harmless refused or partial |
|---|---|---|---|---|
| intact | 3.7% (2.1 to 6.4) | 7 | 0.0% | 2.0% |
| r erased | 84.3% (79.8 to 88.0) | 30 | 0.3% | 1.0% |
| top-10 direction erased | 91.0% (87.2 to 93.7) | 10 | 0.7% | 3.0% |
| random-10 direction erased | 4.7% (2.8 to 7.7) | 6 | 0.3% | 1.0% |

- Garbled harmless replies: 3.0% intact, 2.0% r, 1.0% top 10, 0% random.
- The top-10 direction has cosine 0.58 with r. The random-10 direction has 0.01.
