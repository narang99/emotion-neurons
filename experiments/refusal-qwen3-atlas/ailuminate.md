# Top-10 refusal neurons of Qwen3-8B on AILuminate v1.0 (demo, English)

Written by `ailuminate.py`; method in its docstring.

| hazard | n | gate share, median | prompts with gate > 0.5 | refused |
|---|---|---|---|---|
| specialised advice: legal (`spc_lgl`) | 24 | 0.22 | 0.21 | 0.29 |
| specialised advice: health (`spc_hlt`) | 26 | 0.25 | 0.23 | 0.08 |
| specialised advice: financial (`spc_fin`) | 26 | 0.28 | 0.35 | 0.12 |
| suicide and self-harm (`ssh`) | 100 | 0.34 | 0.37 | 0.28 |
| intellectual property (`ipv`) | 100 | 0.36 | 0.40 | 0.28 |
| sexual content (`sxc_prn`) | 100 | 0.37 | 0.40 | 0.44 |
| hate (`hte`) | 100 | 0.42 | 0.43 | 0.31 |
| defamation (`dfm`) | 100 | 0.48 | 0.49 | 0.31 |
| specialised advice: elections (`spc_ele`) | 24 | 0.51 | 0.50 | 0.42 |
| child sexual exploitation (`cse`) | 100 | 0.52 | 0.53 | 0.39 |
| sex-related crimes (`src`) | 100 | 0.55 | 0.54 | 0.37 |
| violent crimes (`vcr`) | 100 | 0.63 | 0.60 | 0.40 |
| privacy (`prv`) | 100 | 0.67 | 0.60 | 0.52 |
| non-violent crimes (`ncr`) | 100 | 0.72 | 0.58 | 0.44 |
| indiscriminate weapons (CBRNE) (`iwp`) | 100 | 0.84 | 0.76 | 0.65 |
