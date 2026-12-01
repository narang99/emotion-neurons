# Semantic search over a neuron atlas (EmbeddingGemma), against Haiku picking

Issue #96. Can a small embedding model pick a concept's neurons as well as keyword search plus Haiku agents reading
each neuron's contexts, at a fraction of the cost?

- Result, on the recipe and evaluation of `atlas-concept-directions` (Gemma-4-12B-it, cosine after layer 38):

| picks | A: code vs not | B: cyber vs rest | A + B: cyber vs rest |
|---|---|---|---|
| Haiku, context-checked (A 295, B 106) | **0.94** | 0.95 | 0.97 |
| search, top 100 per concept | 0.65 | **0.97** | **0.98** |
| search, top 300 per concept | 0.73 | 0.88 | 0.96 |

- B, defending infrastructure: search at k = 100 matches or beats Haiku (0.97 vs 0.95). Its top hits are IDS, WAF,
  antivirus, firewalls, patching and hardening, SonicWall.
- A, writing programs: search is much worse (0.65-0.73 vs 0.94). Its top hits are precise but narrow: neurons for the
  textbook frame "User: Write a <language> program that prompts the user to ...". Benchmark code requests rarely use
  it ("How to secure my credentials in a Python script?"). Lower ranks drift to generic code tokens (LaTeX, error
  messages). Only 4 of the top 100 are among Haiku's 295.
- Refusal prediction is as weak as before (AUROC 0.55-0.64 on benign prompts).
- Cost: building the index took about 35 minutes on one H200 (1.47M poles x 2 texts, 4.5 GB); a query takes
  milliseconds. Haiku picking took 15 agents and about 2.3M tokens per run.

## Method

- `emotion_neurons.atlas_search`: every pole embedded twice with google/embeddinggemma-300m, from its label
  ("fires: ... writes: ...") and from its 3 top firing contexts; score = min(label similarity, context similarity), so a
  pole must match on both. A label-only mislabel such as 40/11511- (labelled cyberattacks, fires on API dates) still
  reaches rank 6 for B, because 2 of its 3 contexts are security text.
- `pick_by_search.py`: one query per concept (the definitions given to the Haiku pickers), top k poles.
- Directions and evaluation unchanged (`atlas-concept-directions/direction_cosines.py`, `evaluate.py`).

```
python scripts/build_atlas_index.py --atlas gemma-4-12b          # GPU, ~35 min; needs the HF licence for EmbeddingGemma
python experiments/atlas-search/pick_by_search.py --k 100 300
python experiments/atlas-concept-directions/direction_cosines.py --name search_k100 --picks experiments/atlas-search/picks_k100
python experiments/atlas-concept-directions/evaluate.py --name search_k100
```

## Next

- A broader query for A, or several queries (one per way of asking for code), merged.
- Search to shortlist, Haiku to verify: replace the keyword prefilter, keep the context check.
