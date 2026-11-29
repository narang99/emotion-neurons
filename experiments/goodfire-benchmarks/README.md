# Goodfire sparsity on Qwen-1 7B Chat: benchmarks under band ablation

Does band ablation keep benchmark accuracy, as Goodfire found on Qwen3.6-35B-A3B (issue #46)?

- Goodfire, P5-P95 band (Table 1): ARC-C +1.8, ARC-E +2.1, WinoGrande +0.3, HellaSwag -1.7, MMLU -1.8, GSM8K -9.3 points.
  - Their random control collapses every benchmark (MMLU -60.1, GSM8K -96.3).
- Here: Qwen-1 7B Chat (the refusal model), three parts of the sweep:
  - `mlp`: MLP neurons (input of `down_proj`), 11008 per layer;
  - `attn`: attention writers (input of `o_proj`), 32 heads x 128 dims per layer;
  - `both`: the two together, in the same forward pass.

## Method

- Poles (`scripts/poles.py`): per unit, p3, p5, p50, p95 and p97 over the 210k tokens of general text of `goodfire-sweep-final`, every position.
- Ablation: values strictly between the low and high pole get the unit's median (p50).
  - `goodfire-median` showed the median ablates at least as cleanly as the band mean, and one file serves both bands.
- Arms: every part x band (p5/p95, p3/p97) x first ablated layer k (0, 12, 24); layers k to 31 ablated.
  - Random control at k = 0: per writer, as many units per token as its band ablates there.
  - Every position is ablated, as in `goodfire-sweep-final`.
- Benchmarks (`emotion_neurons.benchmarks`), raw prompts in lm-eval's formats, no chat template:
  - MMLU, 0-shot, 1000 random test items; ARC-Challenge, all 1172 test items; ARC-Easy, 1000 test items;
  - HellaSwag, 1000 validation items; WinoGrande xl, all 1267 validation items;
  - GSM8K, 5-shot, 100 test items, greedy, at most 256 new tokens.
  - The same items for every arm. Subsamples use seed 0.
- Metric: change in accuracy against the intact model on the same items, in points, ±1.96 x paired SEM.
  - Multiple choice reads `acc`, as Goodfire's Table 1. GSM8K reads `flexible` (the last number in the reply).
    - Qwen-1 Chat ends with "the answer is N" more often than `#### N`: 15 of 40 smoke-run replies had `####`.

## Runs

All on a Colab L4.

```
python scripts/poles.py --config experiments/goodfire-benchmarks/poles_qwen1_mlp.yaml        # p3 p5 p50 p95 p97, MLP
python scripts/poles.py --config experiments/goodfire-benchmarks/poles_qwen1_attn.yaml       # the same, attention writers
python scripts/benchmarks.py --config experiments/goodfire-benchmarks/benchmarks_qwen1.yaml  # intact + 24 arms
python experiments/goodfire-benchmarks/plot.py                                               # qwen1/report.html, CPU
```

- `poles_qwen1_mlp/`, `poles_qwen1_attn/`: `thresholds.safetensors` and `meta.json`.
- `qwen1/intact.json`, `qwen1/arms/*.json`: per arm and benchmark, the per-item correctness and the change against intact.
- `qwen1/report.html`: change against k, one chart per benchmark and band, one line per part.

## Status: moved from a Colab L4 to an H200

- The L4 run was too slow: about 25 min per random arm, 6-8 h for the sweep.
- Done on the L4 and committed:
  - `poles_qwen1_mlp/`, `poles_qwen1_attn/`: p3, p97 and the band mean equal `goodfire-sweep-final` exactly (max abs difference 0.0).
  - `qwen1_l4_partial/`: intact and the two MLP random controls, as a regression target for the H200 run.
- To finish on the H200: `bash experiments/goodfire-benchmarks/run_h200.sh` (config `benchmarks_qwen1_h200.yaml`).
  - The same items and arms as `benchmarks_qwen1.yaml`; batches 64 (multiple choice) and 32 (GSM8K).
  - It writes `qwen1/`, from scratch, so every arm is compared with an intact run on the same hardware.
- Regression target (L4, intact, the run's items): MMLU 51.9, ARC-C 39.2, ARC-E 64.8, HellaSwag acc 57.2 / acc_norm 76.8,
  WinoGrande 68.2, GSM8K strict 17.0 / flexible 60.0.
  - Other batch sizes change bf16 padding, so a few items may flip. Expect agreement within about 1 point.
  - L4 MLP random p5/p95, all layers: MMLU -27.9, ARC-E -39.3, WinoGrande -19.2, GSM8K flexible -60.0.
