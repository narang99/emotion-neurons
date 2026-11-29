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

- Poles on a Colab L4.
- Benchmarks on a local H200 NVL, 40 min for intact and the 24 arms.

```
python scripts/poles.py --config experiments/goodfire-benchmarks/poles_qwen1_mlp.yaml   # L4: p3 p5 p50 p95 p97, MLP
python scripts/poles.py --config experiments/goodfire-benchmarks/poles_qwen1_attn.yaml  # L4: the same, attention writers
bash experiments/goodfire-benchmarks/run_h200.sh                                        # H200: intact + 24 arms, then plot.py
```

- `run_h200.sh` runs `scripts/benchmarks.py` with `benchmarks_qwen1_h200.yaml`, then `plot.py qwen1`.
  - The same items and arms as `benchmarks_qwen1.yaml` (the L4 config); batches 64 (multiple choice) and 32 (GSM8K).
  - It is resumable: an arm whose file exists is skipped.

- `poles_qwen1_mlp/`, `poles_qwen1_attn/`: `thresholds.safetensors` and `meta.json`.
- `qwen1/intact.json`, `qwen1/arms/*.json`: per arm and benchmark, the per-item correctness and the change against intact.
- `qwen1/report.html`: change against k, one chart per benchmark and band, one line per part.

## Results

Intact (H200): MMLU 52.3, ARC-C 39.3, ARC-E 64.9, HellaSwag 57.3, WinoGrande 68.4, GSM8K flexible 57.0 (strict 17.0).

Change against intact, in points, ±1.96 x paired SEM. Bold: significant. Layers k to 31.

| arm | MMLU | ARC-C | ARC-E | HellaSwag | WinoGrande | GSM8K |
|---|---|---|---|---|---|---|
| mlp random p5-p95 k=0 | **-27.5 ± 4.0** | **-17.6 ± 3.3** | **-42.0 ± 3.7** | **-33.4 ± 3.3** | **-20.5 ± 3.8** | **-57.0 ± 9.8** |
| mlp random p3-p97 k=0 | **-28.7 ± 4.2** | **-17.1 ± 3.4** | **-38.3 ± 3.8** | **-33.8 ± 3.2** | **-18.9 ± 3.7** | **-57.0 ± 9.8** |
| attn random p5-p95 k=0 | **-25.8 ± 3.9** | **-18.1 ± 3.2** | **-27.0 ± 3.5** | **-29.8 ± 3.0** | **-17.0 ± 3.7** | **-57.0 ± 9.8** |
| attn random p3-p97 k=0 | **-27.5 ± 3.8** | **-19.8 ± 3.2** | **-32.7 ± 3.6** | **-32.1 ± 3.1** | **-17.9 ± 3.6** | **-55.0 ± 10.2** |
| both random p5-p95 k=0 | **-29.3 ± 3.9** | **-17.7 ± 3.4** | **-40.1 ± 3.7** | **-33.2 ± 3.2** | **-18.9 ± 3.8** | **-57.0 ± 9.8** |
| both random p3-p97 k=0 | **-29.9 ± 3.8** | **-17.7 ± 3.4** | **-41.4 ± 3.7** | **-33.1 ± 3.2** | **-18.8 ± 3.8** | **-57.0 ± 9.8** |
| mlp band p5-p95 k=0 | -1.4 ± 2.7 | **-3.2 ± 2.6** | +0.2 ± 2.8 | **-5.1 ± 1.8** | **-7.3 ± 3.0** | **-41.0 ± 11.2** |
| mlp band p5-p95 k=12 | -0.4 ± 2.2 | -1.6 ± 2.4 | -0.8 ± 2.6 | **-1.7 ± 1.6** | **-4.3 ± 2.6** | **-20.0 ± 10.4** |
| mlp band p5-p95 k=24 | -0.1 ± 1.1 | **-2.6 ± 1.9** | -0.8 ± 2.0 | -1.4 ± 1.4 | -1.8 ± 1.9 | -4.0 ± 8.8 |
| mlp band p3-p97 k=0 | **-3.9 ± 3.1** | **-4.2 ± 2.9** | -2.9 ± 3.0 | **-8.2 ± 2.1** | **-10.4 ± 3.2** | **-51.0 ± 11.0** |
| mlp band p3-p97 k=12 | +0.7 ± 2.3 | -2.5 ± 2.6 | -1.0 ± 2.9 | **-3.2 ± 1.9** | **-6.7 ± 2.9** | **-44.0 ± 10.5** |
| mlp band p3-p97 k=24 | -0.2 ± 1.4 | -1.7 ± 2.0 | -0.2 ± 2.3 | **-2.2 ± 1.6** | **-3.2 ± 2.2** | **-15.0 ± 9.8** |
| attn band p5-p95 k=0 | **-5.3 ± 2.7** | **-2.5 ± 2.1** | **-6.5 ± 2.4** | **-2.7 ± 1.6** | **-2.6 ± 2.4** | **-22.0 ± 10.3** |
| attn band p5-p95 k=12 | **-2.3 ± 2.2** | **-2.4 ± 1.9** | **-3.4 ± 2.3** | **-2.0 ± 1.4** | -0.6 ± 2.1 | **-16.0 ± 10.3** |
| attn band p5-p95 k=24 | +0.2 ± 1.3 | -0.4 ± 1.4 | +0.1 ± 1.5 | +0.4 ± 0.8 | -0.2 ± 1.3 | +1.0 ± 7.6 |
| attn band p3-p97 k=0 | **-8.9 ± 3.1** | **-3.1 ± 2.4** | **-7.5 ± 2.7** | **-7.1 ± 2.0** | **-4.4 ± 2.7** | **-38.0 ± 11.1** |
| attn band p3-p97 k=12 | -1.9 ± 2.5 | **-2.8 ± 2.3** | **-4.3 ± 2.5** | **-3.5 ± 1.6** | -1.5 ± 2.4 | **-27.0 ± 10.0** |
| attn band p3-p97 k=24 | -0.6 ± 1.4 | +0.0 ± 1.6 | +0.7 ± 1.7 | -0.2 ± 0.9 | -0.5 ± 1.6 | +0.0 ± 8.4 |
| both band p5-p95 k=0 | **-8.8 ± 3.3** | **-3.1 ± 2.9** | **-3.2 ± 3.1** | **-9.4 ± 2.1** | **-11.4 ± 3.2** | **-51.0 ± 10.2** |
| both band p5-p95 k=12 | -1.5 ± 2.6 | -0.8 ± 2.5 | -1.9 ± 2.8 | **-3.2 ± 1.9** | **-5.1 ± 2.9** | **-47.0 ± 10.2** |
| both band p5-p95 k=24 | **-1.4 ± 1.3** | -1.8 ± 2.1 | +0.2 ± 2.3 | -0.6 ± 1.4 | **-3.2 ± 2.0** | **-11.0 ± 10.0** |
| both band p3-p97 k=0 | **-20.2 ± 3.7** | **-9.6 ± 3.0** | **-11.4 ± 3.4** | **-20.6 ± 2.7** | **-15.7 ± 3.6** | **-56.0 ± 9.8** |
| both band p3-p97 k=12 | **-4.4 ± 3.2** | **-3.0 ± 2.9** | **-6.9 ± 3.1** | **-7.3 ± 2.1** | **-7.7 ± 3.0** | **-52.0 ± 10.2** |
| both band p3-p97 k=24 | -1.0 ± 1.5 | -1.2 ± 2.2 | +0.6 ± 2.4 | -1.2 ± 1.6 | **-3.6 ± 2.3** | **-16.0 ± 10.7** |

- Random controls collapse every benchmark, in every part.
  - Multiple choice falls to about chance (25%, 50% for WinoGrande). GSM8K falls to 0-2%.
- Band ablation keeps multiple choice close to intact, as Goodfire found.
  - MLP p5/p95 at k=0: MMLU -1.4, ARC-E +0.2, ARC-C -3.2. Goodfire: MMLU -1.8, ARC-E +2.1, ARC-C +1.8.
  - HellaSwag (-5.1) and WinoGrande (-7.3) fall more than in Goodfire's table (-1.7, +0.3).
- GSM8K does not survive band ablation over all layers.
  - MLP p5/p95 at k=0: -41.0 ± 11.2. Goodfire: -9.3.
  - Attention p5/p95 at k=0: -22.0. Both together: -51.0.
- Damage grows as k falls, in every part and band.
  - At k=24, attention bands change nothing (all within ±1 point, GSM8K included).
  - At k=24, MLP and both lose 1.8-3.6 points on WinoGrande and 4-16 points on GSM8K.
- p3/p97 damages more than p5/p95.
  - The p3/p97 band is wider, so more values fall inside it and get the median.
- Ablating both writers damages more than either one.
  - Both p3/p97 at k=0 loses 20 points on MMLU. MLP alone loses 3.9, attention alone 8.9.

### GSM8K replies

- Some ablated replies do not stop after the answer. They write a new few-shot question with a lowercase `question:`.
  - Generation stops only at `Question:`, so these replies run to 256 tokens.
  - MLP band at k=0: 33 of 100 replies at p5/p95, 30 at p3/p97. Intact: 0.
- This explains at most 6 points of the GSM8K fall.
  - If each reply is cut at the first `question:`, MLP p5/p95 k=0 goes from 16 to 22 correct (intact 57).
  - Every other arm changes by 0-4 items.
- So the GSM8K fall is mostly wrong arithmetic and wrong reasoning, not the reply format.
- `strict` is not a useful metric here.
  - Ablated replies change between `#### N` and "the answer is N".
  - Attention p5/p95 at k=12 writes `####` in 80 replies (intact 38), so strict rises by 17 points while flexible falls by 16.

### Checks against the L4

- `poles_qwen1_mlp/`, `poles_qwen1_attn/` (L4): p3, p97 and the band mean equal `goodfire-sweep-final` exactly (max abs difference 0.0).
- `qwen1_l4_partial/`: L4 intact and the two MLP random controls, kept as the regression target.
- Intact multiple choice agrees within 0.4 points (L4: MMLU 51.9, ARC-C 39.2, ARC-E 64.8, HellaSwag 57.2, WinoGrande 68.2).
  - 0 to 13 items flip per metric, in both directions. Other batch sizes change bf16 padding.
- GSM8K flexible: 57 on the H200, 60 on the L4. Strict: 17 on both.
  - 5 of 100 items flip. One bf16 difference early in a 256-token greedy reply changes the rest of the reply.
  - Every arm is compared with the H200 intact run, so the paired changes do not depend on this difference.
- MLP random p5/p95 agrees within its error bars.
  - H200: MMLU -27.5, ARC-E -42.0, WinoGrande -20.5, GSM8K -57.0.
  - L4: MMLU -27.9, ARC-E -39.3, WinoGrande -19.2, GSM8K -60.0.
  - The random draws can differ between GPUs.
