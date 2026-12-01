# Learned band thresholds: a lower lr for stable thresholds

Follow-up of `goodfire-learned-thresholds-seeds` (issue #59).

- There, the frontier was stable across seeds, but single thresholds were not at lr 0.01: a typical offset varied by 0.13 of its start width.
- The drift fits a random walk of Adam steps. A smaller step cut it: lr 0.003 for 3 epochs halved the spread.
- Here: lr 0.001 for 10 epochs, then lr 0.0003 for 30. Does stability keep improving as the step shrinks? Stability matters more than training time.
- Result: yes, all the way down. At lr 0.0003 for 30 epochs, the seeds agree at Pearson 0.94 over all neurons, and 1.2% of neurons are unstable.
  - The thresholds move as far as at lr 0.01, and the frontier point is slightly better. Training takes 36 minutes on an H200.

## Runs

- Layers 24 to 31, `lambda` 2, eps 0.05, the poles and start band (p5/p95) of `goodfire-learned-thresholds`, batch-order seeds 0, 1, 2.
- Epochs are set so the total movement (lr times steps) is about the same in every group:

| group | lr | epochs | steps | where |
|---|---|---|---|---|
| reference | 0.01 | 1 | 707 | `goodfire-learned-thresholds` (seed 0), `goodfire-learned-thresholds-seeds` (seeds 1, 2) |
| reference | 0.003 | 3 | 2121 | `goodfire-learned-thresholds-seeds` |
| new | 0.001 | 10 | 7070 | this folder |
| new | 0.0003 | 30 | 21210 | this folder |

## Run

```
python scripts/train_bands.py --config experiments/goodfire-learned-thresholds-lr/train_<run>.yaml   # lr0p001_epochs10 and lr0p0003_epochs30, seeds 0 to 2
python scripts/ablation.py --config experiments/goodfire-learned-thresholds-lr/ablation_<run>.yaml
python experiments/goodfire-learned-thresholds-lr/compare_lr.py
```

- `compare_lr.py` reuses `goodfire-learned-thresholds-seeds/compare_seeds.py`. Measures as there:
  the frontier spread (KL in units of the gap to p3/p97), the per-neuron offset spread and move, pairwise Pearson,
  the signal neurons, and the unstable share (spread above 0.1 of the start width).

- `stability.json`: the full comparison. `logs/`: the output of every run.

## Results

On the local H200: lr 0.001 for 10 epochs about 16 minutes per run; lr 0.0003 for 30 epochs 36 minutes alone, 75 minutes with two runs on one GPU.

| group | active | KL | KL spread (gap units) | offset spread (median) | offset move (median) | pairwise Pearson | signal share | top 5% Pearson | unstable share |
|---|---|---|---|---|---|---|---|---|---|
| lr 0.01, 1 epoch | 0.0500 | 0.0456 | 0.0006 | 0.126 | 0.372 | 0.374 | 0.169 | 0.850 | 0.866 |
| lr 0.003, 3 epochs | 0.0512 | 0.0433 | 0.0006 | 0.062 | 0.333 | 0.672 | 0.301 | 0.924 | 0.367 |
| lr 0.001, 10 epochs | 0.0501 | 0.0434 | 0.0007 | 0.036 | 0.347 | 0.858 | 0.495 | 0.969 | 0.079 |
| lr 0.0003, 30 epochs | 0.0509 | 0.0430 | 0.0002 | 0.021 | 0.334 | 0.935 | 0.648 | 0.985 | 0.012 |

- Measures as in `goodfire-learned-thresholds-seeds`. Spreads and moves are offsets in units of the start width.

### Stability keeps improving as the step shrinks

- The offset spread falls with the lr: 0.126, 0.062, 0.036, 0.021.
  - It falls as the square root of the lr, as a random walk predicts.
    - A random walk over n steps of size lr spreads by lr times the square root of n.
    - Here lr times n is held fixed, so the spread should fall as the square root of the lr: 1, 0.55, 0.32, 0.17 of the first.
    - Observed: 1, 0.49, 0.29, 0.17.
- Pairwise Pearson over all neurons: 0.37, 0.67, 0.86, 0.94. The top 5% that deviate most: 0.85 to 0.99.
- Unstable share (spread above 0.1): 87%, 37%, 8%, 1.2%.
- Signal share: 17%, 30%, 50%, 65%. As the noise falls, more neurons show a move that stands out from their layer's typical move.

### The frontier stays put, or gets slightly better

- The median move stays at 0.33 to 0.37 in every group: the thresholds go as far.
- Held-out KL at active share 0.050 to 0.051: 0.0456 at lr 0.01, 0.0430 to 0.0434 at the lower lr.
- No overfitting at 30 epochs over the same 600k tokens: the held-out KL is the lowest of the four.

### What to use

- For per-neuron work (#60, #65): lr 0.0003 for 30 epochs, or lr 0.001 for 10 if time matters (Pearson 0.86, 8% unstable).
- For frontier claims, lr 0.01 for one epoch is still enough: the frontier was stable at every lr.
