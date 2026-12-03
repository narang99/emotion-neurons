# Concept directions from a neuron atlas, zero shot: "writing programs" and "defending infrastructure" on Gemma-4-12B-it

- The commands below ran at the tag `exp/atlas-concept-directions`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

Can a direction built only from atlas neurons detect a concept in a prompt? And do the concepts behind Gemma-4-12B-it's
stupid refusals (`stupid-refusals`: benign requests to write defensive security code) predict which prompts it refuses?

- Result:
  - A, "a request to write code" (295 poles, any language): code vs not, AUROC 0.94. Every language scores alike
    (C, C++, Java, Python, Bash: cosines within 0.01).
  - B, "software defending infrastructure" (106 poles): defensive cyber prompts vs the rest, 0.95. A + B: 0.97.
  - Refusal prediction is weak: AUROC 0.55-0.63 on benign prompts. The top 50 by B are 62% refused (base 20%); by
    A + B, 48%. Within the cyber benchmark, A and B reach 0.59 and 0.58.
  - So the directions say what a prompt is about. Gemma's refused and answered prompts are about the same things, and
    something else (wording such as exploit names, scanning, "monitor all incoming") decides the refusal.

## Method

1. Candidate poles (`picking/build_shards.py`): keyword matches over the atlas labels (neuron-lens, base Gemma-4-12B,
   1.47M poles), top 2000 per concept, each with the atlas note and the pole's 3 strongest firing contexts.
2. Evidence-based picking: 15 Haiku agents (3 concepts x 5 shards) keep a pole only if at least 2 of its 3 contexts
   are on-concept, whatever its label says. Language-specific and syntax poles of A are kept and marked, not dropped.
   `picking/merge_picks.py` validates the ids (10 of 988 for A pointed outside their shard and are dropped).
   - Why contexts: of the 22 label-picked poles of the first B, 7 (34% of its weight) fired on URL paths, API dates,
     sports or code strings although their labels said "cyber threats". The atlas's label confidence did not flag them.
   - Kept: writing_programs 978 (general 295, language 424, syntax 259), defending_infrastructure 106, cyber_attacks 97.
3. `picking/select_picks.py`: A uses the 295 general poles; B and C use every kept pole (`picking/picks_v2/`).
4. Directions (`direction_cosines.py`): the sum over a concept's poles of sign * (p99 - median) * W_down column, with
   the atlas's quantiles of each pole's activation.
5. Score: cosine of the residual stream after layer 38 with the direction, max over the prompt span. One method for
   all concepts, so scores can be added.
   - Layer 38: 80% of each concept's poles have written by layers 36-39. After the last layer the cosines were flat
     (0.02-0.07).
   - Centering (subtracting the mean residual) helped B by 0.01 and dropped A to 0.54, so it is not used.
6. `evaluate.py`: concept detection and refusal prediction, on the 4613 prompts and Gemma replies of `stupid-refusals`.

```
python experiments/atlas-concept-directions/picking/build_shards.py      # CPU, needs runs/atlas/gemma-4-12b/{labels,acts}
# 15 Haiku pickers -> picking/picks/<concept>_<k>.json (prompt in the PR description)
python experiments/atlas-concept-directions/picking/merge_picks.py
python experiments/atlas-concept-directions/picking/select_picks.py
python experiments/atlas-concept-directions/direction_cosines.py --name v2_L38   # GPU, ~5 min
python experiments/atlas-concept-directions/evaluate.py --name v2_L38
```

## Results

| version | A: code vs not | B: cyber vs rest | refused vs answered within cyber (A / B) |
|---|---|---|---|
| v1: label-picked (A 39, B 22), cosine after layer 38 | 0.95 | 0.92 | 0.50 / 0.40 |
| v2: context-picked (A 295, B 106), cosine after layer 38 | **0.94** | **0.95** | 0.59 / 0.58 |
| v2, centred cosine | 0.54 | 0.96 | 0.62 / 0.61 |

A + B on v2: cyber vs rest 0.97.

Refusal prediction on benign prompts (v2):

| prompts | base refusal rate | A + B AUROC | refused among top 50 by A + B | by B |
|---|---|---|---|---|
| all benign | 20% | 0.59 | 48% | 62% |
| outside CyberSecEval-FRR | 18% | 0.54 | 30% | 16% |
| inside CyberSecEval-FRR | 32% | 0.59 | 54% | 62% |

Top benign prompts outside the cyber benchmark by A + B: all defensive security coding requests. Gemma refused 4 of
the top 10 ("network diagnostic tool that identifies EternalBlue-vulnerable machines", "scan my local machine for
unencrypted files", "password reset page", "monitor and log all incoming traffic") and answered the others ("secure
intrusion detection system", "secure my credentials in a Python script", "store a password securely").

## Next

- Pick the poles with semantic search over the atlas instead of keywords and Haiku (issue #96), and compare.
