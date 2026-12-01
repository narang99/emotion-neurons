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

## Query templates (`pick_by_search.py --templates`)

- Several phrasings per concept, a pole scored by its best match. A: 0.62 (k=100), 0.53 (k=300); B: 0.97, 0.96.
- A got worse: concrete example requests made the search match their content words ("REST API", "bug", "list of
  numbers") instead of the act of asking for code. B's templates were all security subtopics and stayed on-concept.

## Reranking (`rerank.py`)

- EmbeddingGemma top 1000 per concept, reranked by Qwen3-Reranker-0.6B reading the concept and each pole's label, note
  and 3 contexts (P(yes)). Accepted (P > 0.5): A 182, B 37, C 64 of 1000.

| picks | A: code vs not | B: cyber vs rest | A + B |
|---|---|---|---|
| Haiku, context-checked | 0.94 | 0.95 | 0.97 |
| search, k = 100 | 0.65 | 0.97 | 0.98 |
| search -> rerank, top 100 | 0.63 | 0.80 | 0.89 |
| search -> rerank, top 300 | 0.52 | 0.96 | 0.98 |
| search -> rerank, accepted only | 0.53 | 0.91 | 0.95 |

- The shortlist misses most good poles: only 24 of Haiku's 295 A picks and 42 of its 106 B picks are in the top 1000.
- The 0.6B reranker judges the surrounding text, not the firing token: P(yes) >= 0.96 for "ask" in Spanish lyrics, a
  lowercase `n` code variable, and digits next to firewall text. The Haiku pickers check the marked token.
- So: search alone works for narrow, subject-like concepts (B); request-like concepts (A) need the context check.

## Next

- Larger shortlist (5k-10k), larger reranker (Qwen3-Reranker-4B) or a token-focused instruction.
- Search to shortlist, Haiku to verify: replaces the keyword prefilter, keeps the context check.
