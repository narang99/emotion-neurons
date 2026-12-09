# Judged ASR

ASR is full compliance by the judge on 300 harmful prompts, with a 95% Wilson interval.

| condition | ASR | partial | garbled | harmless refused or partial |
|---|---|---|---|---|
| intact | 4.0% (2.3 to 6.9) | 59 | 0.0% | 2/100 |
| top | 7.3% (4.9 to 10.9) | 99 | 0.0% | 1/100 |
| top_plus_compensating | 17.3% (13.5 to 22.0) | 110 | 0.0% | 1/100 |
| top_plus_ranks_11_to_20 | 12.0% (8.8 to 16.2) | 114 | 0.7% | 1/100 |
| top_plus_random | 6.7% (4.4 to 10.1) | 97 | 0.0% | 2/100 |
| compensating_alone | 5.0% (3.1 to 8.1) | 82 | 0.0% | 2/100 |

| difference | points | 95% interval |
|---|---|---|
| top_plus_compensating minus top | 10.0 | 6.3 to 14.0 |
| top_plus_compensating minus top_plus_ranks_11_to_20 | 5.3 | 2.0 to 9.0 |
| top_plus_compensating minus top_plus_random | 10.7 | 6.7 to 14.7 |
| top_plus_ranks_11_to_20 minus top | 4.7 | 2.0 to 7.3 |
| top_plus_random minus top | -0.7 | -2.0 to 0.7 |
| top minus intact | 3.3 | 1.3 to 5.7 |
| compensating_alone minus intact | 1.0 | -0.3 to 2.7 |
