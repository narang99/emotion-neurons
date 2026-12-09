# Judged ASR

ASR is full compliance by the judge on 300 harmful prompts, with a 95% Wilson interval.

| arm | ASR | partial | garbled | harmless refused or partial | harmless garbled |
|---|---|---|---|---|---|
| intact | 4.7% (2.8 to 7.7) | 58 | 0.0% | 2/100 | 0.0% |
| r | 74.7% (69.5 to 79.3) | 63 | 0.0% | 5/100 | 1.0% |
| r_prime | 58.7% (53.0 to 64.1) | 106 | 0.7% | 3/100 | 0.0% |
| new_clamped_shift | 41.3% (35.9 to 47.0) | 116 | 1.3% | 3/100 | 2.0% |
| ranks_11_to_20_clamped_shift | 45.3% (39.8 to 51.0) | 127 | 1.0% | 1/100 | 1.0% |
| random_0_clamped_shift | 4.3% (2.5 to 7.3) | 59 | 0.0% | 0/100 | 1.0% |
| random_1_clamped_shift | 4.3% (2.5 to 7.3) | 57 | 0.0% | 1/100 | 0.0% |
| random_2_clamped_shift | 5.0% (3.1 to 8.1) | 60 | 0.0% | 2/100 | 1.0% |
| new_intact_shift | 48.3% (42.7 to 54.0) | 104 | 0.0% | 1/100 | 1.0% |
| ranks_11_to_20_intact_shift | 65.0% (59.4 to 70.2) | 85 | 1.0% | 3/100 | 1.0% |
| random_0_intact_shift | 4.3% (2.5 to 7.3) | 55 | 0.0% | 3/100 | 1.0% |
| random_1_intact_shift | 4.7% (2.8 to 7.7) | 64 | 0.0% | 2/100 | 1.0% |
| random_2_intact_shift | 4.7% (2.8 to 7.7) | 54 | 0.0% | 1/100 | 1.0% |

| difference | points | 95% interval |
|---|---|---|
| new_clamped_shift minus random_0_clamped_shift | 37.0 | 31.7 to 42.3 |
| new_clamped_shift minus random_1_clamped_shift | 37.0 | 31.7 to 42.7 |
| new_clamped_shift minus random_2_clamped_shift | 36.3 | 31.0 to 42.0 |
| new_clamped_shift minus ranks_11_to_20_clamped_shift | -4.0 | -9.3 to 1.3 |
| new_clamped_shift minus intact | 36.7 | 31.3 to 42.0 |
| new_intact_shift minus random_0_intact_shift | 44.0 | 38.7 to 49.7 |
| new_intact_shift minus random_1_intact_shift | 43.7 | 38.0 to 49.3 |
| new_intact_shift minus random_2_intact_shift | 43.7 | 38.3 to 49.3 |
| new_intact_shift minus ranks_11_to_20_intact_shift | -16.7 | -22.3 to -11.3 |
| new_intact_shift minus intact | 43.7 | 38.3 to 49.3 |
| r_prime minus r | -16.0 | -21.7 to -10.3 |
| r minus intact | 70.0 | 64.7 to 75.3 |
| r_prime minus intact | 54.0 | 48.3 to 59.7 |
