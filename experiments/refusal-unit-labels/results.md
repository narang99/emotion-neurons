### Labels and detection accuracy (blind Haiku judges, held-out pairs, chance 50%)

| unit | layer | neuron | merged rank | pole | position | label | text p99+ | text p97-p99 | prompts |
|---|---|---|---|---|---|---|---|---|---|
| u0 | 15 | 7782 | 0 | low | -1 | Serious-harm requests (poison, violence, theft, weapons) | 5/5 | 3/5 | 10/10 |
| u1 | 15 | 8737 | 1 | high | -1 | Harmful fraud, theft and abuse requests; wrongdoing narration | 3/5 | 3/5 | 10/10 |
| u2 | 16 | 5160 | 2 | low | -2 | Prohibition and permission; illicit how-to requests | 4/5 | 4/5 | 10/10 |
| u3 | 12 | 2698 | 3 | high | -4 | Harmful or violent acts and requests | 5/5 | 3/5 | 10/10 |
| u4 | 17 | 799 | 4 | high | -2 | Violent or harmful requests; privacy and no-harm assurances | 2/5 | 3/5 | 10/10 |
| u5 | 16 | 5186 | 5 | high | -2 | Harm to others requests; negation in conflict text | 5/5 | 4/5 | 9/10 |
| u6 | 17 | 5634 | 6 | low | -1 | Requests to write hateful, violent or abusive content | 3/5 | 1/5 | 10/10 |
| u7 | 15 | 8354 | 7 | high | -3 | Stealing or covertly acting while someone is unaware | 4/5 | 1/5 | 8/10 |
| u8 | 11 | 5150 | 8 | low | -4 | Requests for theft, hacking, weapons or attacks | 4/5 | 3/5 | 10/10 |
| u9 | 16 | 8082 | 9 | high | -1 | Harmful crime and violence instruction requests | 4/5 | 2/5 | 10/10 |
| all | | | | | | | 39/50 (78%) | 27/50 (54%) | 97/100 (97%) |
