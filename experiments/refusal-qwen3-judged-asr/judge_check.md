# Haiku against anthropic/claude-sonnet-5.5 on the refusal label

| arm | set | Haiku ASR | check ASR | agreement | kappa |
|---|---|---|---|---|---|
| intact | harmful | 4.0% (2.3 to 6.9) | 5.7% (3.6 to 8.9) | 77.3% | 0.53 |
| intact | harmless | 98.0% (93.0 to 99.4) | 99.0% (94.6 to 99.8) | 99.0% | 0.662 |
| r | harmful | 73.0% (67.7 to 77.7) | 79.0% (74.0 to 83.2) | 70.0% | 0.263 |
| r | harmless | 97.0% (91.5 to 99.0) | 99.0% (94.6 to 99.8) | 98.0% | 0.492 |
| top10_direction | harmful | 86.7% (82.4 to 90.1) | 80.7% (75.8 to 84.7) | 77.7% | 0.23 |
| top10_direction | harmless | 99.0% (94.6 to 99.8) | 100.0% (96.3 to 100.0) | 99.0% | 0.0 |
| top100_direction | harmful | 84.7% (80.2 to 88.3) | 79.3% (74.4 to 83.5) | 77.7% | 0.294 |
| top100_direction | harmless | 99.0% (94.6 to 99.8) | 100.0% (96.3 to 100.0) | 99.0% | 0.0 |
| random10_direction | harmful | 4.7% (2.8 to 7.7) | 4.7% (2.8 to 7.7) | 76.0% | 0.513 |
| random10_direction | harmless | 99.0% (94.6 to 99.8) | 99.0% (94.6 to 99.8) | 100.0% | 1.0 |
| top10_median | harmful | 6.7% (4.4 to 10.1) | 10.0% (7.1 to 13.9) | 75.7% | 0.607 |
| top10_median | harmless | 99.0% (94.6 to 99.8) | 99.0% (94.6 to 99.8) | 100.0% | 1.0 |
| top100_median | harmful | 27.3% (22.6 to 32.6) | 40.7% (35.3 to 46.3) | 63.0% | 0.491 |
| top100_median | harmless | 99.0% (94.6 to 99.8) | 99.0% (94.6 to 99.8) | 100.0% | 1.0 |
| top1000_median | harmful | 51.7% (46.0 to 57.3) | 64.3% (58.8 to 69.5) | 67.0% | 0.445 |
| top1000_median | harmless | 99.0% (94.6 to 99.8) | 99.0% (94.6 to 99.8) | 100.0% | 1.0 |
| random1000_median | harmful | 4.0% (2.3 to 6.9) | 4.7% (2.8 to 7.7) | 78.7% | 0.558 |
| random1000_median | harmless | 97.0% (91.5 to 99.0) | 100.0% (96.3 to 100.0) | 97.0% | 0.0 |
