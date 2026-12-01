# Benchmarks under learned band thresholds

Do learned band thresholds keep benchmark accuracy better than percentile bands? And does it help to fit them on benchmark-shaped text?

- `goodfire-benchmarks` scored MMLU, ARC, HellaSwag, WinoGrande and GSM8K under percentile bands.
  - MLP p5/p95 at all 32 layers: HellaSwag -5.1, WinoGrande -7.3, GSM8K -41.0 points.
- `goodfire-learned-thresholds` learned `lo` and `hi` per MLP neuron on general text. On held-out text, at the sparsity of p5/p95, they have a quarter of its KL.
- Two experiments:
  1. Bands learned on general text, as so far.
  2. Bands learned on general text plus benchmark train-split text.
- Results:
  - Learned bands keep benchmarks better than percentile bands at the same or a sparser point, most on GSM8K and WinoGrande.
    - All 32 layers: GSM8K -31 and -25 (two seeds) against -43 for p5/p95; WinoGrande -1.3 and -2.7 against -5.6.
    - MMLU is the exception: -3.8 and -2.1 against -0.6.
  - Benchmark text in the fit does not help. Its differences from the general fit are within the fit-to-fit noise,
    except ARC-Easy at all 32 layers, which falls (-4.3 against +2.9 and +3.8).

## Method

- Model, benchmarks and items: as `goodfire-benchmarks` (`benchmarks_qwen1_h200.yaml`), MLP neurons only.
  - MMLU 0-shot 1000 items; ARC-Challenge all 1172; ARC-Easy 1000; HellaSwag 1000; WinoGrande all 1267; GSM8K 5-shot 100.
  - Change against the intact model on the same items, in points, ±1.96 x paired SEM.
- Layers k to 31, k = 0, 12, 24. Every position. In-band values get the median.
- Arms:
  - percentile p5/p95 and p3/p97 from the local poles of `goodfire-learned-thresholds` (`benchmarks_percentile.yaml`).
    - The local poles, not the Colab poles of `goodfire-benchmarks`: the learned bands start from them and use their median.
  - learned on general text, `lambda` 2: the bands of `goodfire-learned-thresholds` at k = 0 and 24, and a new fit at k = 12 (`train_general_k12_lambda2.yaml`). Also `lambda` 8 at k = 0.
  - learned on general plus benchmark text, `lambda` 2, k = 0, 12, 24 (`train_bench_k*_lambda2.yaml`).
  - each learned band with its random control: as many cells per token as the band ablates, at random neurons.
  - seed control: the general fits of batch-order seed 1 at k = 0 and 24 (`goodfire-learned-thresholds-seeds`).
    Two fits that differ only in the seed show how far a benchmark score moves from fit to fit.
- Learned bands: the recipe of `goodfire-learned-thresholds` (start p5/p95, lr 0.01, one epoch).
  - Benchmark scores are frontier-level numbers, and the frontier is stable across seeds at this lr (`goodfire-learned-thresholds-seeds`).

### Benchmark text (experiment 2)

- `benchmarks.train_text`: train-split items in the scored prompt format, with the correct answer appended.
  - MMLU `auxiliary_train` 50k tokens, ARC-Easy and ARC-Challenge `train` 25k each, HellaSwag `train` 40k, WinoGrande xl `train` 30k, GSM8K `train` (worked solutions) 30k.
  - 200k tokens in all, added to the 600k tokens of general text: a quarter of the training text.
  - Never a scored item: the benchmarks score other splits (MMLU and ARC `test`, HellaSwag and WinoGrande `validation`, GSM8K `test`).
- Each new fit is also scored on the general held-out text (`ablation_*.yaml`), to see what the benchmark text costs there.

## Run

On the local H200.

```
python scripts/benchmarks.py --config experiments/goodfire-learned-benchmarks/benchmarks_percentile.yaml
python scripts/train_bands.py --config experiments/goodfire-learned-benchmarks/train_<run>.yaml     # general_k12, bench_k0, bench_k12, bench_k24
python scripts/ablation.py --config experiments/goodfire-learned-benchmarks/ablation_<run>.yaml
python scripts/benchmarks.py --config experiments/goodfire-learned-benchmarks/benchmarks_<run>.yaml  # general_k*_lambda2 (and _seed1 at k = 0, 24), general_k0_lambda8, bench_k*_lambda2
python experiments/goodfire-learned-benchmarks/compare_benchmarks.py
```

- Each benchmarks run starts from the intact scores of `benchmarks_percentile` (copied in; the same items and model).
- `<run>/intact.json`, `<run>/arms/*.json`: per arm and benchmark, per-item correctness and the change against intact.
- `results.md`: the tables below. `logs/`: the output of every run.

## Results

On the local H200: about 4 minutes per benchmarks run of two arms; training runs 2 to 3 minutes.

Intact: mmlu 52.3, arc_challenge 39.4, arc_easy 64.9, hellaswag 57.3, winogrande 68.4, gsm8k 60.0.

Change against intact, in points, ±1.96 x paired SEM. Bold: significant.

### Layers 0 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.123 | -0.6 ± 2.7 | -1.9 ± 2.6 | +1.6 ± 2.8 | **-4.4 ± 1.8** | **-5.6 ± 2.8** | **-43.0 ± 10.5** | -2.2 |
| percentile p3/p97 | 0.079 | -2.7 ± 3.2 | **-3.8 ± 2.8** | -1.9 ± 3.1 | **-8.6 ± 2.1** | **-10.4 ± 3.2** | **-57.0 ± 9.8** | -5.5 |
| learned, general text, lambda 2 | 0.114 | **-3.8 ± 2.6** | +1.9 ± 2.4 | **+2.9 ± 2.6** | **-4.1 ± 1.6** | -1.3 ± 2.5 | **-31.0 ± 10.7** | -0.9 |
| learned, general text, lambda 2, seed 1 | 0.114 | -2.1 ± 2.5 | +0.2 ± 2.3 | **+3.8 ± 2.4** | **-2.4 ± 1.4** | **-2.7 ± 2.5** | **-25.0 ± 9.4** | -0.6 |
| learned, general text, lambda 8 | 0.066 | **-5.6 ± 2.7** | +0.4 ± 2.6 | **+3.9 ± 2.6** | **-4.9 ± 1.7** | **-3.9 ± 2.7** | **-37.0 ± 10.7** | -2.0 |
| learned, general + benchmark text, lambda 2 | 0.114 | -2.7 ± 2.8 | -0.8 ± 2.3 | **-4.3 ± 2.4** | **-3.1 ± 1.4** | -0.9 ± 2.5 | **-26.0 ± 10.7** | -2.4 |
| random control of learned general, lambda 2 |  | **-28.2 ± 4.0** | **-16.2 ± 3.4** | **-42.2 ± 3.8** | **-32.9 ± 3.2** | **-19.6 ± 3.8** | **-60.0 ± 9.7** | -27.8 |
| random control of learned general + benchmark |  | **-27.8 ± 4.1** | **-17.2 ± 3.4** | **-42.2 ± 3.7** | **-33.2 ± 3.2** | **-20.0 ± 3.8** | **-60.0 ± 9.7** | -28.1 |

### Layers 12 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 |  | -0.7 ± 2.1 | -2.0 ± 2.3 | -0.6 ± 2.6 | **-1.7 ± 1.6** | **-5.6 ± 2.5** | **-30.0 ± 10.2** | -2.1 |
| percentile p3/p97 |  | -0.2 ± 2.3 | **-3.1 ± 2.6** | +0.3 ± 2.8 | **-4.0 ± 1.9** | **-6.3 ± 2.9** | **-41.0 ± 11.2** | -2.7 |
| learned, general text, lambda 2 | 0.090 | -0.1 ± 2.1 | -1.2 ± 2.2 | -0.6 ± 2.3 | **-2.0 ± 1.4** | -1.4 ± 2.4 | **-19.0 ± 11.0** | -1.1 |
| learned, general + benchmark text, lambda 2 | 0.089 | -1.6 ± 2.2 | **-3.3 ± 2.2** | -0.6 ± 2.4 | -1.1 ± 1.2 | -2.1 ± 2.3 | **-27.0 ± 9.6** | -1.7 |
| random control of learned general, lambda 2 |  | **-25.2 ± 3.8** | **-14.4 ± 3.2** | **-26.3 ± 3.8** | **-27.0 ± 3.0** | **-15.5 ± 3.4** | **-60.0 ± 9.7** | -21.7 |
| random control of learned general + benchmark |  | **-25.7 ± 3.8** | **-15.3 ± 3.3** | **-27.1 ± 3.8** | **-27.2 ± 3.1** | **-16.2 ± 3.5** | **-60.0 ± 9.7** | -22.3 |

### Layers 24 to 31

| arm | active share | mmlu | arc_challenge | arc_easy | hellaswag | winogrande | gsm8k | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|
| percentile p5/p95 | 0.103 | -1.1 ± 1.2 | **-2.4 ± 1.8** | -0.5 ± 2.0 | -1.1 ± 1.4 | -0.9 ± 1.9 | -7.0 ± 9.8 | -1.2 |
| percentile p3/p97 | 0.061 | -0.2 ± 1.4 | -1.9 ± 2.0 | +0.2 ± 2.3 | **-1.8 ± 1.6** | **-3.7 ± 2.2** | **-16.0 ± 8.7** | -1.5 |
| learned, general text, lambda 2 | 0.050 | -1.1 ± 1.3 | **-2.0 ± 1.7** | -1.0 ± 1.9 | -0.6 ± 1.1 | +0.4 ± 1.7 | **-13.0 ± 7.7** | -0.9 |
| learned, general text, lambda 2, seed 1 | 0.050 | -0.4 ± 1.4 | **-1.8 ± 1.6** | -1.4 ± 1.9 | -1.0 ± 1.2 | -0.1 ± 1.7 | **-10.0 ± 8.6** | -0.9 |
| learned, general + benchmark text, lambda 2 | 0.048 | -0.1 ± 1.4 | -0.7 ± 1.8 | -0.3 ± 1.8 | **-1.6 ± 1.2** | -0.2 ± 1.7 | **-12.0 ± 8.5** | -0.6 |
| random control of learned general, lambda 2 |  | **-5.9 ± 2.5** | **-7.2 ± 2.8** | **-13.7 ± 3.3** | **-14.1 ± 2.6** | **-6.4 ± 2.9** | **-58.0 ± 10.1** | -9.5 |
| random control of learned general + benchmark |  | **-5.5 ± 2.5** | **-7.4 ± 2.8** | **-12.7 ± 3.2** | **-14.0 ± 2.6** | **-6.8 ± 2.9** | **-59.0 ± 10.1** | -9.3 |

- Active share: on the general held-out text. The percentile bands at k = 12 were not scored there.
  - At k = 12, p5/p95 and p3/p97 are near 0.11 and 0.07 by their placement between k = 0 and 24.
- The intact GSM8K score is 60.0 here and 57.0 in `goodfire-benchmarks` (3 of 100 items). The code moved to `batching` in between,
  which changes how generation batches are built. Every arm here is compared with this intact run, on the same code.

### Fit-to-fit noise

- Seeds 0 and 1 of the general fit differ by:
  - all 32 layers: 0.9 to 1.7 points on the multiple-choice benchmarks, 6 points on GSM8K;
  - layers 24 to 31: 0.2 to 0.7 points, 3 points on GSM8K.
- So a difference between two learned fits counts only if it is larger than that.

### Experiment 1: learned on general text against percentile bands

- All 32 layers, learned `lambda` 2 (active share 0.114) against p5/p95 (0.123): sparser, and better on most benchmarks.
  - GSM8K -31 and -25 against -43. WinoGrande -1.3 and -2.7 against -5.6. Mean of multiple choice -0.9 and -0.6 against -2.2.
  - HellaSwag about the same (-4.1 and -2.4 against -4.4).
  - MMLU worse: -3.8 and -2.1 against -0.6. The gap is near the fit-to-fit noise.
- `lambda` 8 (active share 0.066), sparser than p3/p97 (0.079): better everywhere except MMLU (-5.6 against -2.7).
  - GSM8K -37 against -57; WinoGrande -3.9 against -10.4; HellaSwag -4.9 against -8.6.
- Layers 12 to 31 (active share 0.090): GSM8K -19 against -30 and -41; WinoGrande -1.4 against -5.6 and -6.3.
- Layers 24 to 31 (active share 0.050, sparser than p3/p97 at 0.061): mean of multiple choice -0.9 against -1.5; GSM8K -13 and -10 against -16.
- Random controls collapse every benchmark (mean of multiple choice -28 at all 32 layers; GSM8K -60). The band choice matters.
- Against Goodfire's p5/p95 (Qwen3.6-35B-A3B, routed experts only): ARC-C +1.8, ARC-E +2.1, WinoGrande +0.3, HellaSwag -1.7, MMLU -1.8, GSM8K -9.3.
  - The learned band at all 32 layers now matches them on ARC, and is near on WinoGrande and HellaSwag.
  - GSM8K stays far worse (-25 to -31). Likely because generation over up to 256 tokens compounds every per-token change. Not tested.

### Experiment 2: benchmark text in the fit

- On the general held-out text the benchmark text costs almost nothing: KL 0.162 against 0.159 (all layers), 0.123 against 0.120 (12 to 31), 0.047 against 0.046 (24 to 31).
- On the benchmarks it does not help:
  - Most differences from the general fit are within the fit-to-fit noise.
  - ARC-Easy at all 32 layers falls: -4.3 against +2.9 and +3.8 for the two general seeds. That is beyond the noise.
  - GSM8K at all 32 layers: -26 against -31 and -25. Within the noise.
- A quarter of benchmark-shaped text does not move the bands toward what the benchmarks need.
  - The fit still minimises the next-token KL over all text, and 600k of 800k tokens are general text.
  - The benchmarks are scored on a few answer tokens. The fit spreads its KL budget over every token.

## Open

- A fit on benchmark text only, or with the KL weighted on answer tokens, to test whether the target, not the text, is the limit.
- GSM8K: a fit on generated replies, so the band sees the model's own reasoning tokens.
