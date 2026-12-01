# Semantic search over a neuron atlas (EmbeddingGemma), against Haiku picking

Issue #96. Can a small embedding model pick a concept's neurons as well as keyword search plus Haiku agents reading
each neuron's contexts, at a fraction of the cost?

- The code (`emotion_neurons.atlas_search`, `emotion_neurons.atlas`, `scripts/build_atlas_index.py`,
  `scripts/search_atlas.py` and this folder's scripts) was removed after the experiment. It is at the tag
  `exp/atlas-search`. This folder keeps the README, the queries, the picks and the logs.
- Verdict: no. Keyword search plus Haiku judges stays. The RAG code is removed after this experiment; it is kept at
  the tag `exp/atlas-search`.
  - Nothing we tried finds A's poles: a bigger embedder (Qwen3-Embedding-4B), an instruction, HyDE, templates, a
    reranker, firing-token windows.
  - An embedding of a context is about its topic. Haiku judges the marked firing token, which no embedding sees.
  - Label-only search could replace the keyword prefilter, but it needs a ~70k shortlist for 80% of A's picks.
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

## HyDE (`hyde.py`)

- Search with 16 hypothetical atlas records per concept (fake label and contexts, `hyde_records.json`), instead of
  the description. Each fake record is encoded as a document; a pole's score is its best min(label, context).
- Haiku picks in the top 1000: A 7 (description query 24), B 22 (42).

| picks | A: code vs not | B: cyber vs rest | A + B |
|---|---|---|---|
| HyDE, k = 100 | 0.51 | 0.66 | 0.56 |
| HyDE, k = 300 | 0.74 | 0.83 | 0.91 |

- Worse. Record-to-record matching matches the surface of code: the top A hits are code syntax (`func(s string)`, code
  fences, generic brackets), not requests for code.

## Qwen3-Embedding-4B on a sample (`sample_compare.py`)

- Pool: the 401 Haiku picks of A and B plus 100k random poles. Haiku picks in the top 100 / 300 / 1000 of the pool,
  and their median rank. Top 1000 of the pool is about the top 15k of the atlas.

| model | concept | label only | contexts only | min(label, contexts) |
|---|---|---|---|---|
| EmbeddingGemma-300m | A | 42 / 77 / 138, med 1118 | 15 / 27 / 59, med 4920 | 24 / 43 / 82, med 3902 |
| Qwen3-Emb-4B | A | 43 / 76 / 123, med 2047 | 3 / 6 / 14, med 12504 | 7 / 11 / 30, med 10890 |
| Qwen3-Emb-4B + instruction | A | 35 / 68 / 109, med 2504 | 5 / 9 / 24, med 12635 | 7 / 15 / 29, med 12002 |
| EmbeddingGemma-300m | B | 38 / 59 / 82, med 190 | 22 / 35 / 53, med 844 | 37 / 57 / 65, med 222 |
| Qwen3-Emb-4B | B | 28 / 52 / 68, med 308 | 14 / 22 / 35, med 2808 | 21 / 31 / 44, med 2083 |
| Qwen3-Emb-4B + instruction | B | 42 / 62 / 79, med 176 | 22 / 34 / 56, med 840 | 33 / 51 / 60, med 462 |

- The bigger embedder is not better. The instruction helps B a little and does not help A.
- For A, the contexts hurt in both models: label only finds 138 picks in the top 1000, min(label, contexts) 82.
  - A context is a whole passage. Its embedding is about the passage's topic, not about the firing token, which is
    what the Haiku pickers judged.
- So the embedder size is not the bottleneck. The firing token is. A shortlist by label, and a judge that reads the
  marked token, is the next step.

## Firing windows (`window_search.py`)

- Context vectors about the firing token: each of a pole's 5 contexts cut to the firing token and up to 8 words
  before it (`atlas.firing_window`; left side only, the model is causal). Windows with fewer than 3 letters dropped.
- Queries: ~20 natural-text snippets per concept ending where a neuron should fire (`window_queries.json`), encoded
  as documents. Walk the windows from best to worst; add a pole when its m-th window comes up, until K poles.
- On the sample pool of `sample_compare.py` (Haiku picks of A, B, C plus 100k random poles).

| windows | A: code vs not | B: cyber vs rest |
|---|---|---|
| 1 of 5, k = 100 / 300 | 0.51 / 0.51 | 0.65 / 0.73 |
| 2 of 5, k = 100 / 300 | 0.44 / 0.53 | 0.78 / 0.64 |
| 3 of 5, k = 100 / 300 | 0.48 / 0.49 | 0.90 / 0.92 |

- Fails on A. Early-layer token poles dominate the direction: 0/8779+ fires on "Ruby" (the gem, the name) and took
  22% of it; with 1 of 5, polysemantic poles got in on one coding window.
- First run had a bug: empty windows (firing on <bos>) scored high against every snippet; 0/6951+ took 44% of A.

## Shortlist coverage (`coverage.py`)

- For "search a large shortlist, then Haiku judges": share of Haiku picks within the first K poles of the pool. Atlas
  shortlist = K scaled to the full atlas (pool is 1/14.7 of it).

| method | concept | 4k | 14k | 29k | 73k | 146k | 293k |
|---|---|---|---|---|---|---|---|
| label, description | A | 26% | 46% | 60% | 78% | 92% | 97% |
| windows, 2 of 5 | A | 9% | 23% | 32% | 48% | 64% | 81% |
| min(label, contexts) | A | 14% | 28% | 38% | 56% | 72% | 87% |
| label, description | B | 54% | 75% | 81% | 87% | 91% | 94% |
| windows, 2 of 5 | B | 41% | 62% | 73% | 78% | 82% | 89% |
| label, description | C | 75% | 80% | 82% | 86% | 87% | 93% |
| min(label, contexts) | C | 80% | 88% | 90% | 90% | 90% | 91% |

- Label-only search covers most. Partly circular: the Haiku picks came from a keyword search over labels.
- Merging label and window shortlists does not beat label alone.
