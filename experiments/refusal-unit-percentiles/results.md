### Where refusal neurons sit in their own distribution

| neurons | n | median pole depth, harmful | median depth, harmless | median abs Δā | median share of r | Δā > 0 |
|---|---|---|---|---|---|---|
| merged MLP rank 0-9 | 10 | 100.0 | 11.3 | 3.677 | 0.0171 | 6 |
| rank 10-99 | 90 | 99.8 | 45.7 | 1.497 | 0.0044 | 44 |
| rank 100-999 | 900 | 96.7 | 36.2 | 0.491 | 0.0005 | 471 |
| random MLP neurons, layers 0-17 | 1000 | 60.7 | 48.4 | 0.011 | 0.0000 | 501 |

Pole depth of the harmful prompts, binned: neurons per bin, and their median share of r.

| pole depth (percentile of own distribution) | merged top 1000: n | median share of r | random: n | median share of r |
|---|---|---|---|---|
| 0-50 | 231 | 0.0005 | 375 | -0.0000 |
| 50-90 | 144 | 0.0005 | 492 | 0.0000 |
| 90-97 | 101 | 0.0004 | 96 | 0.0000 |
| 97-99 | 143 | 0.0005 | 28 | -0.0000 |
| 99-99.9 | 250 | 0.0007 | 8 | 0.0000 |
| 99.9-100 | 131 | 0.0018 | 1 | 0.0001 |

Spearman correlation of pole depth with importance:
- merged top 1000, depth against share of r: +0.22
- merged top 1000, depth against rank (lower rank = more important): -0.25
- random, depth against share of r: +0.05
