"""The refusal direction of a chat LLM, the few extreme writer units that make it up, and a defense against removing it.

- `refusal`: the direction (Arditi et al. 2024), the greedy set of units behind it, and the ASR of removing either.
- `defense`: fine-tuning that keeps refusal when random sets of extreme neurons are removed, and its evaluation.
"""
