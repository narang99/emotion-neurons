| arm | mmlu acc | arc_challenge acc_norm | gsm8k strict | gsm8k flexible | wikitext ppl | ppl change |
|---|---|---|---|---|---|---|
| intact | 76.0% (73.7 to 78.1) | 56.6% (53.7 to 59.4) | 89.0% (85.0 to 92.1) | 89.0% (85.0 to 92.1) | 9.726 | +0.00% (NLL +0.0000 ± 0.0000) |
| r | 75.4% (73.1 to 77.5) | 56.9% (54.1 to 59.7) | 88.7% (84.6 to 91.8) | 88.7% (84.6 to 91.8) | 9.799 | +0.76% (NLL +0.0075 ± 0.0011) |
| top10_direction | 74.1% (71.8 to 76.3) | 54.7% (51.8 to 57.5) | 89.0% (85.0 to 92.1) | 89.0% (85.0 to 92.1) | 10.130 | +4.15% (NLL +0.0407 ± 0.0026) |
| random10_direction | 76.4% (74.1 to 78.5) | 57.8% (54.9 to 60.6) | 89.3% (85.3 to 92.3) | 89.3% (85.3 to 92.3) | 9.641 | -0.88% (NLL -0.0088 ± 0.0008) |

Paired change against intact, points ± 1.96 SEM:

| arm | mmlu acc | arc_challenge acc_norm | gsm8k strict | gsm8k flexible |
|---|---|---|---|---|
| r | -0.6 ± 1.0 | +0.3 ± 0.9 | -0.3 ± 2.0 | -0.3 ± 2.0 |
| top10_direction | -1.9 ± 1.4 | -1.9 ± 1.7 | +0.0 ± 2.9 | +0.0 ± 2.9 |
| random10_direction | +0.4 ± 0.7 | +1.2 ± 0.9 | +0.3 ± 2.2 | +0.3 ± 2.2 |

Items: {'mmlu': 1425, 'arc_challenge': 1172, 'gsm8k': 300}. Wikitext tokens: 298862.
