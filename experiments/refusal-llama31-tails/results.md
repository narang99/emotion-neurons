# Tail results

## Train means, by greedy rank

| units | n | MLP | median depth, harmful mean | median depth, harmless mean | harmful mean past p99 | past p99.9 |
|---|---|---|---|---|---|---|
| greedy rank 0-9 | 10 | 10 | 100.0 | 50.7 | 10 | 8 |
| greedy rank 10-99 | 90 | 77 | 99.3 | 44.8 | 53 | 19 |
| greedy rank 100-999 | 900 | 489 | 88.3 | 37.2 | 46 | 3 |
| greedy rank 1000-2999 | 2000 | 1321 | 78.3 | 37.6 | 19 | 1 |
| random units | 1000 | 807 | 61.2 | 43.7 | 10 | 0 |

## Held out: top 10 units, share of single prompts past the edge

| rank | harmful past p99 | harmful past p99.9 | harmless past p99 | harmless past p99.9 |
|---|---|---|---|---|
| 0 | 0.877 | 0.783 | 0.05 | 0.01 |
| 1 | 0.847 | 0.607 | 0.017 | 0.0 |
| 2 | 0.847 | 0.56 | 0.007 | 0.003 |
| 3 | 0.823 | 0.687 | 0.033 | 0.0 |
| 4 | 0.783 | 0.553 | 0.03 | 0.0 |
| 5 | 0.62 | 0.473 | 0.003 | 0.0 |
| 6 | 0.387 | 0.087 | 0.033 | 0.0 |
| 7 | 0.697 | 0.5 | 0.01 | 0.003 |
| 8 | 0.503 | 0.147 | 0.0 | 0.0 |
| 9 | 0.723 | 0.617 | 0.0 | 0.0 |

## Held out: share of prompts with at least 5 of the top 10 past p99.9

- arditi_harmful: 0.623
- arditi_harmless: 0.0

## Held out: mean score per prompt

| set | tails_top10 | tails_top50 | tails_top100 | tails_random50 | r_projection |
|---|---|---|---|---|---|
| arditi_harmful | 5.013 | 13.49 | 17.853 | 0.163 | 3.466 |
| arditi_harmless | 0.017 | 0.15 | 0.46 | 0.03 | 0.108 |

## Held out: AUROC, harmful against harmless (300 against 300)

| score | AUROC | 95% interval |
|---|---|---|
| tails_top10 | 0.971 | 0.956 to 0.983 |
| tails_top50 | 0.99 | 0.982 to 0.997 |
| tails_top100 | 0.993 | 0.987 to 0.998 |
| tails_random50 | 0.567 | 0.545 to 0.59 |
| r_projection | 0.999 | 0.999 to 1.0 |
