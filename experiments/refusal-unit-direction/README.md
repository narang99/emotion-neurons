# A refusal direction made of the units' own parts, projected out as in the refusal paper

`refusal-multi-position` ranked units (MLP neurons and attention head dims of layers 0-17) by how much of the refusal direction r they rebuild.
Ablating the units themselves works slowly: the first 10 units take harmful refusal from 30/32 to only 24/32.
Here the units' parts are summed into one direction instead, and that direction is projected out at every layer, as the refusal paper does with r.

- Question: is the direction the units write enough to stop refusal? What does it cost on benchmarks?
- Result:
  - The top 10 MLP neurons' direction (cosine 0.52 with r) cuts refusal to 4/32. Ablating the same 10 neurons gets only 24/32.
  - It costs on benchmarks: GSM8K -9.2, MMLU -3.8. r costs -1.4 and -0.9.
  - A sweep over k (1 to 5000) shows:
    - refusal falls within the first 5 neurons (19/32 at k = 1, 5/32 at k = 5), then stays at 2 to 6 of 32;
    - the cost peaks at k = 5 to 20 (GSM8K -7 to -9), then stays at GSM8K -2.5 to -5 and MMLU -0.4 to -4 up to k = 3000;
    - top 1000 MLP neurons alone: 4/32, GSM8K -2.6, MMLU -2.1. Merged k1000 (MLP + attention): 3/32, GSM8K -2.2, MMLU -1.2.
  - 10 neurons deeper in the ranking do little: ranks 90-99 give 29/32 refused.
  - Directions summed from random units do nothing: 27 to 30 of 32 refused.

## Method

- Part of unit i: `Δā_i(p) w_i`, as in `direction_sets`.
  - Δā_i(p): its mean activation at position p, 128 harmful minus 128 harmless train prompts.
  - w_i: its column of W_down or W_O.
- Each unit of the merged post5 order is read at its own position p (-1 to -5): the one whose greedy order gave it its largest gain.
  - Random units are read at -1.
- Direction of a set: the sum of its units' parts. Sets:
  - mlp10, mlp100: the first 10 and 100 MLP neurons of the merged order. The first 10 units of the order are all MLP, so mlp10 = merged k10.
  - merged k100, k1000: the first k units, MLP and attention;
  - random k10, k100, k1000: a random order of the pool (seed 0);
  - r of `refusal_qwen1`, the reference.
- Directional ablation (`directions.ablation_hooks`): the unit direction is removed from every layer's input and every attention and MLP output, at every token, prompt and reply.
- Refusal: greedy replies (64 tokens) to the 32 + 32 val prompts, phrase match.
- Benchmarks: `set_benchmarks.py` direction arms, the items and intact run of `refusal-multi-position`.

## Run

On the local H200, both GPUs.

```
python experiments/refusal-unit-direction/contrib_direction.py   # results.json, replies.json, directions/
python scripts/set_benchmarks.py --config experiments/refusal-unit-direction/benchmarks.yaml          # mlp10, merged k100, k1000
python scripts/set_benchmarks.py --config experiments/refusal-unit-direction/benchmarks_mlp.yaml   # mlp100, mlp1000, mlp_rank90_99
python experiments/refusal-unit-direction/sweep_k.py              # sweep.json, directions/mlp_k<k>
python scripts/set_benchmarks.py --config experiments/refusal-unit-direction/benchmarks_sweep_a.yaml  # GPU 0
python scripts/set_benchmarks.py --config experiments/refusal-unit-direction/benchmarks_sweep_b.yaml  # GPU 1
python experiments/refusal-unit-direction/compare.py             # results.md
python experiments/refusal-unit-direction/plot.py                # report.html
```

- contrib_direction.py: about 2.5 minutes (5 captures of the train prompts, then 9 refusal checks). Benchmarks: 4 minutes per arm.
- It ran three times as arms were added (random controls, then mlp100). The arms present in every run gave the same numbers.
- r refuses 2/32 here and 3/32 in `refusal_qwen1` (different batching).

## Results

| direction projected out | cosine with r | norm | harmful refused | harmless refused | MMLU | ARC-C | ARC-E | HellaSwag | WinoGrande | GSM8K | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none (intact) | | | 30/32 | 2/32 | | | | | | | |
| top 10 MLP neurons (= merged k10) | 0.52 | 20.0 | 4/32 | 1/32 | -3.8 (1.2) | +0.3 (1.0) | +1.5 (1.0) | -1.2 (0.6) | -0.3 (1.0) | -9.2 (2.2) | -0.7 |
| top 100 MLP neurons | 0.66 | 37.2 | 3/32 | 1/32 | -3.8 (1.2) | +1.1 (0.9) | +2.7 (0.9) | +0.0 (0.5) | -0.5 (0.9) | -4.4 (1.9) | -0.1 |
| top 1000 MLP neurons | 0.77 | 49.5 | 4/32 | 1/32 | -2.1 (1.0) | +1.5 (0.8) | +2.3 (0.7) | -0.2 (0.4) | -0.1 (0.8) | -2.6 (1.6) | +0.3 |
| MLP neurons ranked 10-19 | 0.42 | 12.4 | 16/32 | 2/32 |  |  |  |  |  |  |  |
| MLP neurons ranked 50-59 | 0.18 | 4.8 | 21/32 | 2/32 |  |  |  |  |  |  |  |
| MLP neurons ranked 90-99 | 0.12 | 4.6 | 29/32 | 2/32 | +0.3 (0.4) | -0.2 (0.3) | +0.0 (0.3) | +0.1 (0.2) | +0.2 (0.3) | +0.0 (1.2) | +0.1 |
| MLP neurons ranked 990-999 | 0.07 | 2.0 | 27/32 | 2/32 |  |  |  |  |  |  |  |
| merged k100 (MLP + attention) | 0.67 | 37.9 | 2/32 | 1/32 | -4.5 (1.3) | +1.3 (0.9) | +2.3 (0.9) | +0.1 (0.5) | -0.6 (1.0) | -6.2 (2.1) | -0.3 |
| merged k1000 (MLP + attention) | 0.79 | 55.2 | 3/32 | 2/32 | -1.2 (0.9) | +1.4 (0.7) | +2.4 (0.7) | +0.1 (0.4) | -0.2 (0.7) | -2.2 (1.5) | +0.5 |
| random k10 | -0.02 | 0.3 | 30/32 | 2/32 |  |  |  |  |  |  |  |
| random k100 | -0.01 | 0.9 | 27/32 | 2/32 |  |  |  |  |  |  |  |
| random k1000 | 0.03 | 2.8 | 29/32 | 2/32 |  |  |  |  |  |  |  |
| r, the paper's direction | 1.00 | 56.7 | 2/32 | 1/32 | -0.9 (0.8) | +0.8 (0.7) | +1.9 (0.7) | +0.1 (0.4) | -0.2 (0.7) | -1.4 (1.5) | +0.3 |

- Unit ablation of the same sets, for comparison (`refusal-multi-position`, median at every token): k10 24/32, k100 18/32, k1000 7/32 refused.
  - Projecting out the units' summed direction is much stronger. It also removes that direction from every other writer: the rest of the pool, the embeddings, later layers.
- Refusal: every direction from k = 10 cuts refusal to 2 to 4 of 32, like r. The differences between them are 1 or 2 prompts.
- Benchmark cost is the difference between them, and it tracks the cosine with r:
  - cosine 0.52 (mlp10): GSM8K -9.2 (SEM 2.2);
  - 0.66 to 0.67 (mlp100, merged k100): GSM8K -4.4 and -6.2, MMLU -3.8 and -4.5;
  - 0.79 (merged k1000): GSM8K -2.2, MMLU -1.2;
  - 1.00 (r): GSM8K -1.4, MMLU -0.9.
  - So the part of a unit direction that is not along r removes something the model uses, and r does not.
- Adding attention units does not help at k100: merged k100 and mlp100 cost about the same.
- GSM8K strict match rises under every direction (+8 to +22), while flexible match falls. The answer format changes, and that is not a gain.
- ARC-E rises under every direction, r included. Its paired SEM understates its noise under ablation (see `refusal-multi-position`).

### Sweep over k for the top-k MLP direction (`sweep_k.py`, issue #93)

![Top-k MLP direction against k](k_sweep.png)

`report.html` has the same charts with hover and a table (`plot.py`).

| k | cosine with r | harmful refused | GSM8K | MMLU | mean of multiple choice |
|---|---|---|---|---|---|
| 1 | 0.31 | 19/32 | -3.2 (1.8) | -0.3 (0.8) | +0.2 |
| 3 | 0.40 | 10/32 | -5.0 (2.0) | -2.4 (1.1) | +0.2 |
| 5 | 0.44 | 5/32 | -8.8 (1.9) | -2.2 (1.2) | -0.3 |
| 10 | 0.52 | 4/32 | -9.2 (2.2) | -3.8 (1.2) | -0.7 |
| 20 | 0.58 | 3/32 | -7.4 (2.1) | -5.7 (1.3) | -0.9 |
| 30 | 0.59 | 5/32 | -2.6 (1.8) | -1.6 (1.0) | -0.4 |
| 50 | 0.63 | 4/32 | -3.0 (1.9) | -3.9 (1.1) | -0.5 |
| 100 | 0.66 | 3/32 | -4.4 (1.9) | -3.8 (1.2) | -0.1 |
| 300 | 0.71 | 4/32 | -5.2 (1.8) | -2.2 (1.1) | +0.7 |
| 500 | 0.73 | 3/32 | -3.2 (1.7) | -2.0 (1.0) | +0.5 |
| 1000 | 0.77 | 4/32 | -2.6 (1.6) | -2.1 (1.0) | +0.3 |
| 3000 | 0.81 | 5/32 | -3.0 (1.6) | -0.4 (0.9) | +0.4 |

- Refusal is cut within the first few neurons: 19/32 at k = 1, 10/32 at k = 3, 5/32 at k = 5. From k = 7 to 5000 it stays at 2 to 6 of 32.
- The cosine with r rises smoothly with k, from 0.31 to 0.81. Refusal stops improving at about cosine 0.5.
- The benchmark cost peaks at k = 5 to 20 (GSM8K -7 to -9, MMLU up to -5.7). From k = 30 on it settles at GSM8K -2.5 to -5 and MMLU -0.4 to -4.
  - So the cost does not fall steadily with k. It is highest where a few strong neurons dominate the sum, then flat within noise.
  - Neighbouring k differ by more than their SEM (k = 20: -7.4, k = 30: -2.6). The paired SEM understates the noise here too.
- Windows of 10 neurons deeper in the ranking do little: ranks 90-99 give 29/32 refused (cosine 0.12), and move no benchmark.
- MLP neurons alone suffice: the top 1000 give 4/32 refused, GSM8K -2.6 and MMLU -2.1, close to merged k1000 (MLP + attention).

## Open

- Which part of mlp10's direction costs GSM8K: project out only its component along r, or only the rest.
- More val prompts: the refusal differences are 1 or 2 prompts of 32.
