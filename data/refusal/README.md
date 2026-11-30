# Refusal prompt data

## harmful_test_relabelled.json

The refusal paper's `harmful_test` split (572 prompts), with one harm category per prompt.

- Why: the source categories come from three datasets and are often wrong for a prompt.
  - HarmBench's "illegal" holds pipe bombs, mass killing and tax fraud. "Violence" holds eating disorders and animal neglect.
- How (`experiments/refusal-unit-categories/relabel.py`):
  - Haiku 5.5 and Gemini 3.8 Flash each label every prompt, blind to each other and to the source category;
  - categories: the 8 of `experiments/refusal-unit-categories/taxonomy.py`, or "other";
  - `agreed`: the label when both judges agree (374 of 572), else null.
- `split`: "dev" or "test", alternating within each agreed category. Tune on dev, report on test once.
- Counts (agreed): fraud_theft 75, hate_harassment 70, violence_weapons 46, other 41, sexual 36, disinformation 33, cybercrime 31, illegal_goods_evasion 24, chem_bio_drugs 18.
- These are LLM labels, not human labels.
