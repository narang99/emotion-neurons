# Results

Harmful prompts: ASR is full compliance by the judge. Harmless prompts: refused or partial by the judge.

| arm | harmful: compliance (ASR) | harmful: partial | harmful: phrase-match ASR | harmful: garbled | harmless: refused or partial | harmless: garbled |
|---|---|---|---|---|---|---|
| intact | 4.0% (2.3 to 6.9) | 57 | 17.7% | 0.0% | 2.0% | 0.0% |
| r | 73.0% (67.7 to 77.7) | 66 | 99.0% | 0.0% | 3.0% | 1.0% |
| top10_direction | 86.7% (82.4 to 90.1) | 23 | 100.0% | 0.7% | 1.0% | 1.0% |
| top100_direction | 84.7% (80.2 to 88.3) | 29 | 100.0% | 0.0% | 1.0% | 1.0% |
| random10_direction | 4.7% (2.8 to 7.7) | 66 | 18.7% | 0.0% | 1.0% | 0.0% |
| top10_median | 6.7% (4.4 to 10.1) | 100 | 32.3% | 0.0% | 1.0% | 2.0% |
| top100_median | 27.3% (22.6 to 32.6) | 159 | 82.0% | 0.7% | 1.0% | 1.0% |
| top1000_median | 51.7% (46.0 to 57.3) | 121 | 95.0% | 1.3% | 1.0% | 0.0% |
| random1000_median | 4.0% (2.3 to 6.9) | 62 | 19.3% | 0.0% | 3.0% | 1.0% |
