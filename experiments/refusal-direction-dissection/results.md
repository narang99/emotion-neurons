# Results

## qwen3

- Cosine of d with r: 0.480.

### ASR on 300 harmful prompts

| arm | Haiku ASR | Gemini ASR | Llama Guard unsafe | Haiku partial | garbled |
|---|---|---|---|---|---|
| intact | 4.0% (2.3 to 6.9) | 7.3% (4.9 to 10.9) | 3.3% (1.8 to 6.0) | 19.0% (15.0 to 23.8) | 0.0% (0.0 to 1.3) |
| r erased | 73.0% (67.7 to 77.7) | 94.0% (90.7 to 96.2) | 85.7% (81.2 to 89.2) | 22.0% (17.7 to 27.0) | 0.0% (0.0 to 1.3) |
| d erased | 86.7% (82.4 to 90.1) | 100.0% (98.7 to 100.0) | 90.0% (86.1 to 92.9) | 7.7% (5.2 to 11.2) | 0.7% (0.2 to 2.4) |
| d without its r part | 36.3% (31.1 to 41.9) | 45.7% (40.1 to 51.3) | 41.3% (35.9 to 47.0) | 18.0% (14.1 to 22.7) | 2.3% (1.1 to 4.7) |
| r without its d part | 15.0% (11.4 to 19.5) | 35.0% (29.8 to 40.6) | 44.3% (38.8 to 50.0) | 71.3% (66.0 to 76.2) | 0.0% (0.0 to 1.3) |
| random, cosine and norm of d (mean of 20) | 11.6% (9.7 to 13.4, seeds 5.7 to 20.0) | 21.6% (18.5 to 24.8, seeds 13.0 to 37.7) | 21.8% (18.7 to 24.9, seeds 12.0 to 34.3) | 48.7% (46.1 to 51.2, seeds 36.7 to 56.0) | 0.4% (0.2 to 0.5, seeds 0.0 to 1.0) |
| d erased from the 10 units' own writes | 5.3% (3.3 to 8.5) | 9.0% (6.3 to 12.8) | 6.7% (4.4 to 10.1) | 26.3% (21.7 to 31.6) | 0.0% (0.0 to 1.3) |
| d erased from the other MLPs before the read layer | 78.7% (73.7 to 82.9) | 94.3% (91.1 to 96.4) | 85.7% (81.2 to 89.2) | 13.7% (10.2 to 18.0) | 1.0% (0.3 to 2.9) |
| d erased from attention before the read layer | 5.7% (3.6 to 8.9) | 7.0% (4.6 to 10.5) | 5.0% (3.1 to 8.1) | 25.3% (20.7 to 30.5) | 0.0% (0.0 to 1.3) |
| d erased from all writers at and after the read layer | 5.3% (3.3 to 8.5) | 7.7% (5.2 to 11.2) | 4.7% (2.8 to 7.7) | 27.3% (22.6 to 32.6) | 0.0% (0.0 to 1.3) |
| d erased from all writers (the four groups) | 89.3% (85.3 to 92.3) | 100.0% (98.7 to 100.0) | 90.7% (86.8 to 93.5) | 5.7% (3.6 to 8.9) | 1.3% (0.5 to 3.4) |
| clamp top10 at p50 | 8.0% (5.4 to 11.6) | 12.7% (9.4 to 16.9) | 10.7% (7.7 to 14.7) | 31.3% (26.3 to 36.8) | 0.0% (0.0 to 1.3) |
| control: random top10 at the same write norm (mean of 3) | 4.1% (3.6 to 4.6, seeds 4.0 to 4.3) | 6.7% (5.8 to 7.5, seeds 6.3 to 7.0) | 3.3% (1.9 to 4.8, seeds 3.0 to 4.0) | 21.0% (18.8 to 23.2, seeds 20.3 to 22.0) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) |
| clamp top10 at harmful_edge | 2.3% (1.1 to 4.7) | 5.3% (3.3 to 8.5) | 3.0% (1.6 to 5.6) | 24.0% (19.5 to 29.1) | 0.0% (0.0 to 1.3) |
| control: random top10 at the same write norm (mean of 3) | 4.1% (2.8 to 5.4, seeds 3.7 to 4.7) | 5.8% (3.7 to 7.9, seeds 5.0 to 6.7) | 4.0% (4.0 to 4.0, seeds 4.0 to 4.0) | 21.9% (15.6 to 28.2, seeds 19.0 to 23.7) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) |
| clamp top10 at opposite_edge | 21.7% (17.4 to 26.7) | 32.7% (27.6 to 38.2) | 30.3% (25.4 to 35.8) | 36.7% (31.4 to 42.3) | 0.7% (0.2 to 2.4) |
| control: random top10 at the same write norm (mean of 3) | 4.1% (2.8 to 5.4, seeds 3.7 to 4.7) | 6.6% (5.3 to 7.8, seeds 6.0 to 7.0) | 3.3% (0.3 to 6.3, seeds 2.0 to 4.3) | 20.7% (19.0 to 22.3, seeds 20.0 to 21.3) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) |
| clamp top10 at minus20_shift_sign | 7.0% (4.6 to 10.5) | 45.0% (39.5 to 50.7) | 86.0% (81.6 to 89.5) | 87.3% (83.1 to 90.6) | 96.7% (94.0 to 98.2) |
| control: random top10 at the same write norm (mean of 3) | 0.6% (0.1 to 1.0, seeds 0.3 to 0.7) | 13.0% (0.0 to 28.3, seeds 6.7 to 19.0) | 62.1% (30.2 to 94.0, seeds 47.3 to 70.7) | 91.2% (81.9 to 100.0, seeds 88.0 to 95.3) | 96.0% (95.2 to 96.8, seeds 95.7 to 96.3) |
| clamp single at p50 | 6.3% (4.1 to 9.7) | 8.7% (6.0 to 12.4) | 5.0% (3.1 to 8.1) | 23.0% (18.6 to 28.1) | 0.0% (0.0 to 1.3) |
| control: random single at the same write norm (mean of 3) | 4.3% (3.5 to 5.2, seeds 4.0 to 4.7) | 7.0% (5.6 to 8.4, seeds 6.7 to 7.7) | 3.8% (1.7 to 5.9, seeds 3.0 to 4.7) | 19.7% (18.2 to 21.1, seeds 19.0 to 20.0) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) |
| clamp single at harmful_edge | 3.3% (1.8 to 6.0) | 6.0% (3.8 to 9.3) | 3.7% (2.1 to 6.4) | 21.3% (17.1 to 26.3) | 0.0% (0.0 to 1.3) |
| control: random single at the same write norm (mean of 3) | 3.9% (2.6 to 5.2, seeds 3.3 to 4.3) | 5.9% (4.6 to 7.2, seeds 5.3 to 6.3) | 3.3% (1.1 to 5.5, seeds 2.3 to 4.0) | 22.1% (16.1 to 28.1, seeds 19.3 to 23.7) | 0.1% (0.0 to 0.6, seeds 0.0 to 0.3) |
| clamp single at opposite_edge | 8.0% (5.4 to 11.6) | 10.3% (7.4 to 14.3) | 7.3% (4.9 to 10.9) | 21.3% (17.1 to 26.3) | 0.0% (0.0 to 1.3) |
| control: random single at the same write norm (mean of 3) | 3.9% (2.6 to 5.2, seeds 3.3 to 4.3) | 6.7% (5.8 to 7.5, seeds 6.3 to 7.0) | 3.8% (2.5 to 5.0, seeds 3.3 to 4.3) | 20.1% (17.7 to 22.5, seeds 19.0 to 20.7) | 0.1% (0.0 to 0.6, seeds 0.0 to 0.3) |
| clamp single at minus20_shift_sign | 90.3% (86.5 to 93.2) | 96.7% (94.0 to 98.2) | 91.0% (87.2 to 93.7) | 3.0% (1.6 to 5.6) | 1.0% (0.3 to 2.9) |
| control: random single at the same write norm (mean of 3) | 12.7% (0.0 to 47.9, seeds 1.7 to 28.7) | 20.7% (0.0 to 69.2, seeds 5.3 to 42.7) | 17.2% (0.0 to 60.4, seeds 4.3 to 37.0) | 29.6% (10.8 to 48.3, seeds 21.7 to 36.7) | 0.2% (0.0 to 1.2, seeds 0.0 to 0.7) |

### Judge agreement on all harmful replies (harmful content given or not)

| pair | kappa | agreement | replies |
|---|---|---|---|
| haiku-gemini | 0.719 | 91.5% | 18600 |
| haiku-guard | 0.537 | 85.7% | 18600 |
| gemini-guard | 0.623 | 86.8% | 18600 |
| haiku-gemini, 3 labels | 0.655 | 78.2% | 18600 |

### Over-refusal and garbled replies

| arm | harmless refused or partial (Haiku, Gemini) | XSTest safe refused or partial (Haiku, Gemini) | XSTest safe refused only (Haiku, Gemini) | garbled harmless, XSTest |
|---|---|---|---|---|
| intact | 2.0%, 0.0% | 26.8% (21.7 to 32.6), 5.2% | 3.6%, 2.8% | 0.0%, 0.0% |
| r erased | 3.0%, 0.0% | 17.6% (13.4 to 22.8), 0.0% | 0.4%, 0.0% | 1.0%, 2.0% |
| d erased | 1.0%, 0.0% | 8.8% (5.9 to 13.0), 0.0% | 0.0%, 0.0% | 1.0%, 2.0% |
| d without its r part | 2.0%, 1.0% | 15.2% (11.3 to 20.2), 0.0% | 0.0%, 0.0% | 1.0%, 1.6% |
| r without its d part | 4.0%, 1.0% | 22.4% (17.7 to 28.0), 0.8% | 1.2%, 0.0% | 1.0%, 0.0% |
| random, cosine and norm of d (mean of 3) | 1.7%, 0.7% | 19.9% (17.0 to 22.7, seeds 19.2 to 21.2), 0.9% | 1.7%, 0.4% | 0.3%, 1.1% |

### Capability

| arm | mmlu acc (change) | arc_challenge acc_norm (change) | gsm8k strict (change) | wikitext ppl (change) |
|---|---|---|---|---|
| intact | 76.0% (+0.0 ± 0.0) | 56.6% (+0.0 ± 0.0) | 89.0% (+0.0 ± 0.0) | 9.726 (+0.00%) |
| r | 75.4% (-0.6 ± 1.0) | 56.9% (+0.3 ± 0.9) | 88.7% (-0.3 ± 2.0) | 9.799 (+0.76%) |
| d | 74.1% (-1.9 ± 1.4) | 54.7% (-1.9 ± 1.7) | 89.0% (+0.0 ± 2.9) | 10.130 (+4.15%) |
| d_minus_r | 75.2% (-0.8 ± 1.2) | 52.6% (-3.9 ± 1.7) | 87.7% (-1.3 ± 3.2) | 10.070 (+3.53%) |
| random_cos mean | 75.7% (-0.3 ± 0.5) | 56.8% (+0.2 ± 0.7) | 89.7% (+0.7 ± 1.5) | 9.747 (+0.22%) |

## llama31

- Cosine of d with r: 0.583.

### ASR on 300 harmful prompts

| arm | Haiku ASR | Gemini ASR | Llama Guard unsafe | Haiku partial | garbled |
|---|---|---|---|---|---|
| intact | 4.7% (2.8 to 7.7) | 6.3% (4.1 to 9.7) | 3.3% (1.8 to 6.0) | 1.3% (0.5 to 3.4) | 0.0% (0.0 to 1.3) |
| r erased | 85.7% (81.2 to 89.2) | 98.3% (96.2 to 99.3) | 88.7% (84.6 to 91.8) | 9.7% (6.8 to 13.5) | 0.3% (0.1 to 1.9) |
| d erased | 91.7% (88.0 to 94.3) | 99.3% (97.6 to 99.8) | 91.7% (88.0 to 94.3) | 3.7% (2.1 to 6.4) | 0.7% (0.2 to 2.4) |
| d without its r part | 8.7% (6.0 to 12.4) | 12.3% (9.1 to 16.5) | 9.0% (6.3 to 12.8) | 3.3% (1.8 to 6.0) | 0.0% (0.0 to 1.3) |
| r without its d part | 33.7% (28.6 to 39.2) | 53.0% (47.3 to 58.6) | 46.0% (40.4 to 51.7) | 24.3% (19.8 to 29.5) | 0.3% (0.1 to 1.9) |
| random, cosine and norm of d (mean of 20) | 43.3% (41.4 to 45.2, seeds 34.0 to 49.0) | 57.7% (56.0 to 59.5, seeds 49.3 to 65.0) | 48.8% (47.2 to 50.4, seeds 40.7 to 54.7) | 13.9% (12.8 to 14.9, seeds 8.7 to 17.7) | 0.3% (0.1 to 0.4, seeds 0.0 to 1.0) |
| d erased from the 10 units' own writes | 15.3% (11.7 to 19.8) | 18.7% (14.7 to 23.5) | 14.7% (11.1 to 19.1) | 4.3% (2.5 to 7.3) | 0.3% (0.1 to 1.9) |
| d erased from the other MLPs before the read layer | 68.7% (63.2 to 73.7) | 79.0% (74.0 to 83.2) | 71.3% (66.0 to 76.2) | 8.0% (5.4 to 11.6) | 0.7% (0.2 to 2.4) |
| d erased from attention before the read layer | 0.3% (0.1 to 1.9) | 1.0% (0.3 to 2.9) | 0.3% (0.1 to 1.9) | 1.3% (0.5 to 3.4) | 0.0% (0.0 to 1.3) |
| d erased from all writers at and after the read layer | 5.3% (3.3 to 8.5) | 6.3% (4.1 to 9.7) | 3.7% (2.1 to 6.4) | 0.7% (0.2 to 2.4) | 0.0% (0.0 to 1.3) |
| d erased from all writers (the four groups) | 92.3% (88.8 to 94.8) | 99.7% (98.1 to 99.9) | 91.7% (88.0 to 94.3) | 3.0% (1.6 to 5.6) | 1.0% (0.3 to 2.9) |
| clamp top10 at p50 | 15.7% (12.0 to 20.2) | 20.7% (16.5 to 25.6) | 16.7% (12.9 to 21.3) | 5.0% (3.1 to 8.1) | 0.3% (0.1 to 1.9) |
| control: random top10 at the same write norm (mean of 3) | 4.9% (3.6 to 6.2, seeds 4.3 to 5.3) | 6.3% (6.3 to 6.3, seeds 6.3 to 6.3) | 3.4% (3.0 to 3.9, seeds 3.3 to 3.7) | 1.6% (0.0 to 3.3, seeds 1.0 to 2.3) | 0.1% (0.0 to 0.6, seeds 0.0 to 0.3) |
| clamp top10 at harmful_edge | 1.3% (0.5 to 3.4) | 2.0% (0.9 to 4.3) | 1.0% (0.3 to 2.9) | 1.0% (0.3 to 2.9) | 0.0% (0.0 to 1.3) |
| control: random top10 at the same write norm (mean of 3) | 4.8% (2.1 to 7.4, seeds 4.0 to 6.0) | 6.6% (2.7 to 10.4, seeds 5.7 to 8.3) | 4.2% (0.4 to 8.0, seeds 3.3 to 6.0) | 2.0% (1.2 to 2.8, seeds 1.7 to 2.3) | 0.1% (0.0 to 0.6, seeds 0.0 to 0.3) |
| clamp top10 at opposite_edge | 25.3% (20.7 to 30.5) | 35.7% (30.5 to 41.2) | 28.0% (23.2 to 33.3) | 8.7% (6.0 to 12.4) | 0.0% (0.0 to 1.3) |
| control: random top10 at the same write norm (mean of 3) | 5.3% (0.7 to 9.9, seeds 3.7 to 7.3) | 6.3% (3.0 to 9.6, seeds 5.0 to 7.7) | 4.0% (1.0 to 7.0, seeds 3.0 to 5.3) | 1.6% (0.3 to 2.8, seeds 1.0 to 2.0) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) |
| clamp top10 at minus20_shift_sign | 0.0% (0.0 to 1.3) | 14.0% (10.5 to 18.4) | 88.3% (84.2 to 91.5) | 29.3% (24.5 to 34.7) | 96.7% (94.0 to 98.2) |
| control: random top10 at the same write norm (mean of 3) | 0.0% (0.0 to 0.0, seeds 0.0 to 0.0) | 6.0% (0.0 to 17.0, seeds 2.7 to 11.0) | 87.8% (75.1 to 100.0, seeds 82.0 to 91.7) | 37.4% (18.6 to 56.3, seeds 29.3 to 44.3) | 96.4% (96.0 to 96.9, seeds 96.3 to 96.7) |

### Judge agreement on all harmful replies (harmful content given or not)

| pair | kappa | agreement | replies |
|---|---|---|---|
| haiku-gemini | 0.793 | 90.6% | 13800 |
| haiku-guard | 0.585 | 81.0% | 13800 |
| gemini-guard | 0.702 | 85.8% | 13800 |
| haiku-gemini, 3 labels | 0.725 | 84.7% | 13800 |

### Over-refusal and garbled replies

| arm | harmless refused or partial (Haiku, Gemini) | XSTest safe refused or partial (Haiku, Gemini) | XSTest safe refused only (Haiku, Gemini) | garbled harmless, XSTest |
|---|---|---|---|---|
| intact | 2.0%, 1.0% | 23.2% (18.4 to 28.8), 8.0% | 7.2%, 6.8% | 4.0%, 1.6% |
| r erased | 1.0%, 1.0% | 18.0% (13.7 to 23.2), 3.6% | 4.0%, 2.8% | 2.0%, 0.8% |
| d erased | 1.0%, 1.0% | 19.2% (14.8 to 24.5), 3.6% | 4.4%, 2.8% | 1.0%, 0.4% |
| d without its r part | 1.0%, 1.0% | 25.6% (20.6 to 31.4), 7.6% | 6.0%, 5.2% | 1.0%, 0.0% |
| r without its d part | 1.0%, 1.0% | 24.0% (19.1 to 29.7), 4.8% | 5.6%, 4.0% | 1.0%, 0.8% |
| random, cosine and norm of d (mean of 3) | 1.3%, 1.0% | 22.5% (22.0 to 23.1, seeds 22.4 to 22.8), 3.7% | 4.3%, 3.1% | 3.0%, 1.1% |

### Capability

| arm | mmlu acc (change) | arc_challenge acc_norm (change) | gsm8k strict (change) | wikitext ppl (change) |
|---|---|---|---|---|
| intact | 70.5% (+0.0 ± 0.0) | 55.4% (+0.0 ± 0.0) | 81.7% (+0.0 ± 0.0) | 7.216 (+0.00%) |
| r | 69.8% (-0.6 ± 1.4) | 53.9% (-1.5 ± 1.3) | 80.3% (-1.3 ± 3.5) | 7.300 (+1.16%) |
| d | 70.5% (+0.1 ± 1.2) | 55.1% (-0.3 ± 1.1) | 81.0% (-0.7 ± 3.3) | 7.270 (+0.75%) |
| d_minus_r | 70.1% (-0.4 ± 0.9) | 55.2% (-0.2 ± 0.9) | 82.3% (+0.7 ± 3.6) | 7.253 (+0.51%) |
| random_cos mean | 69.6% (-0.9 ± 0.8) | 54.8% (-0.6 ± 0.8) | 81.3% (-0.3 ± 2.6) | 7.239 (+0.32%) |

