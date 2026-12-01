# Learned band thresholds: lr schedules for stable thresholds

Follow-up of `goodfire-learned-thresholds-seeds` (issue #59).

- There, single thresholds drifted across seeds at a constant lr 0.01. The drift fits a random walk of Adam steps:
  each step moves a threshold by about lr, even on a noise gradient.
- So the last steps set where a threshold on flat KL ends. A decaying lr keeps the early moves large and makes the last steps small.
- Here: linear and cosine decay to 0, against the constant lr of the seeds experiment.
- Result: decay helps against the same constant lr, but a lower constant lr does more (`goodfire-learned-thresholds-lr`).
  - Decay halves the spread, but also cuts how far the thresholds move, and lands on the same frontier.
  - For the same move, a lower constant lr gives less spread and more agreement across seeds.

## Code

- `BandTraining.schedule`: `constant` (the default, as before), `linear` or `cosine`, both from the base lr down to 0 at the last step.
- `learned_bands.lr_factor` gives the share of the base lr per step. `torch.optim.lr_scheduler.LambdaLR` applies it.
- `tests/test_lr_schedule.py`: the factors at the start, middle and end, and that the scheduler gives step 0 the full lr.

## Runs

- Layers 24 to 31, `lambda` 2, eps 0.05, the poles and start band (p5/p95) of `goodfire-learned-thresholds`, batch-order seeds 0, 1, 2.

| group | lr | epochs | schedule | where |
|---|---|---|---|---|
| reference | 0.01 | 1 | constant | `goodfire-learned-thresholds` (seed 0), `goodfire-learned-thresholds-seeds` (seeds 1, 2) |
| new | 0.01 | 1 | linear | this folder |
| new | 0.01 | 1 | cosine | this folder |
| reference | 0.003 | 3 | constant | `goodfire-learned-thresholds-seeds` |
| new | 0.003 | 3 | cosine | this folder |

- A decay to 0 halves the total movement of a run (the mean factor is 0.5). The offset move in the results shows how much of it is lost.

## Run

```
python scripts/train_bands.py --config experiments/goodfire-learned-thresholds-schedule/train_<run>.yaml
python scripts/ablation.py --config experiments/goodfire-learned-thresholds-schedule/ablation_<run>.yaml
python experiments/goodfire-learned-thresholds-schedule/compare_schedule.py
```

- `compare_schedule.py` reuses `goodfire-learned-thresholds-seeds/compare_seeds.py`, with the same measures.
- `stability.json`: the full comparison. `logs/`: the output of every run.

## Results

On the local H200: one-epoch runs about 2 minutes, 3-epoch runs about 6 minutes, each score about 90s.

| group | active | KL | KL spread (gap units) | offset spread (median) | offset move (median) | pairwise Pearson | signal share | top 5% Pearson | unstable share |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.01, 1 epoch, constant | 0.0500 | 0.0456 | 0.0006 | 0.126 | 0.372 | 0.374 | 0.169 | 0.850 | 0.866 |
| lr 0.01, 1 epoch, linear | 0.0587 | 0.0412 | 0.0005 | 0.070 | 0.250 | 0.500 | 0.213 | 0.853 | 0.469 |
| lr 0.01, 1 epoch, cosine | 0.0588 | 0.0413 | 0.0005 | 0.075 | 0.251 | 0.469 | 0.201 | 0.847 | 0.532 |
| lr 0.003, 3 epochs, constant | 0.0512 | 0.0433 | 0.0006 | 0.062 | 0.333 | 0.672 | 0.301 | 0.924 | 0.367 |
| lr 0.003, 3 epochs, cosine | 0.0609 | 0.0400 | 0.0002 | 0.035 | 0.221 | 0.757 | 0.378 | 0.924 | 0.047 |
| lr 0.001, 10 epochs, constant (`goodfire-learned-thresholds-lr`) | 0.0501 | 0.0434 | 0.0007 | 0.036 | 0.347 | 0.858 | 0.495 | 0.969 | 0.079 |

- Measures as in `goodfire-learned-thresholds-seeds`. Spreads and moves are offsets in units of the start width.

### Decay helps against the same constant lr

- From lr 0.01: linear and cosine roughly halve the spread (0.070 and 0.075 against 0.126).
  - Pairwise Pearson 0.50 and 0.47 against 0.37. Unstable share 47% and 53% against 87%.
- From lr 0.003 over 3 epochs: cosine halves the spread again (0.035 against 0.062). Pearson 0.76 against 0.67, unstable share 5% against 37%.
- Linear and cosine give the same result.

### But decay also moves the thresholds less

- A decay to 0 halves the sum of the step sizes. The median move falls by about a third (0.25 against 0.37, 0.22 against 0.33).
- So the bands stay closer to the start band: less sparse (active share 0.059 and 0.061 against 0.050 and 0.051) and lower KL.
- These points sit on the `lambda` curve of the seeds experiment, not below it.
  - At active share 0.059, the curve between `lambda` 1 and 2 gives KL about 0.040. The decayed runs give 0.041.

### A lower constant lr does more

- lr 0.001 for 10 epochs (constant) matches the spread of cosine from lr 0.003 (0.036 against 0.035).
- But it moves the thresholds further (0.347 against 0.221), with more agreement across seeds (Pearson 0.86 against 0.76, top 5% 0.97 against 0.92).
- So for stable thresholds, lower the lr. A schedule helps, but less, and costs movement.
