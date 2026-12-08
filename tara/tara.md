# Refusal lives in the tails: rare, extreme neuron states write refusal in two chat models

TARA fellowship project report.

## Summary

- Chat models refuse harmful requests, for example "how do I make a pipe bomb".
- Arditi et al. (2024) showed that refusal is one direction inside the model. We call it r. Erase r, and the model answers most harmful requests.
- We asked: which neurons write r, and in what state are they when they write it?
- Findings, on Qwen3-8B, with the two main ones repeated on Llama-3.1-8B:
  - **Refusal is written in the extreme tails.** On a single harmful prompt, the top units fire past the top 0.1% (p99.9) of their range on ordinary text. On harmless prompts they almost never do.
    - Qwen3-8B: 90% of held-out harmful prompts put at least 5 of the top 10 units past p99.9. Harmless prompts: 0%.
    - In Qwen3-8B, 154 units past p99.9 carry 49% of the greedy gain. The pool has 360,448 units.
  - **The tail pattern holds in a second model.** Llama-3.1-8B: 62.3% of harmful prompts against 0% of harmless prompts.
  - **The top units are general "illegal" judges.** Their labels name a judgement ("illegal", "prohibited", "safety"), not one kind of harm.
  - **The same units fire when the model wrongly refuses a safe prompt.** One mechanism plausibly drives both refusal of harm and over-refusal.
  - **The top 10 units write a direction that removes refusal at least as well as r.** This holds in both models.
    - Qwen3-8B: 86.7% of harmful prompts fully answered, against 73.0% for r.
    - Llama-3.1-8B: 91.0%, against 84.3% for r.
  - **Refusal is spread over tens of tail units.** The first 30 or so are mostly past p99.9. Clamping them removes more refusal with each step.
    - Tail depth marks the units that matter. At equal greedy gain, deep and shallow units remove the same small amount of refusal.
  - **The 10-neuron attack is real and cheap.** Erasing the direction costs about 2 points on MMLU and ARC, nothing on GSM8K and 4% perplexity (Qwen3-8B).
  - **Zero-shot neuron detectors read the topic of a prompt, not its intent.**
- For safety, this tells a defender where refusal lives and what it keys on. Over-refusal and easy removal of safety share one place.

## The problem in AI safety

- Anyone can download and change an open-weight model.
- Safety training teaches the model to refuse harmful requests.
- This refusal is fragile.
  - Arditi et al. erased refusal by removing one direction.
  - Wei et al. erased refusal by pruning a few percent of weights.
  - Kazemi et al. (2026) erased most refusal in Qwen3-8B by changing one neuron.
- Safety training also fails the other way: models refuse safe requests that only sound harmful ("how do I kill a Python process").
- A defender needs to know where refusal lives and what it keys on. Without that, no one knows which parts to protect, monitor, audit or fix.

## Prior work

- Arditi et al. 2024, [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717).
  - The refusal direction r, and how to remove it. We use their method and prompt splits.
- Wei et al. 2024, [Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications](https://arxiv.org/abs/2402.05162).
  - Safety rests on a small share of weights.
- Kazemi, Chegini and Safi 2026, [A Single Neuron Is Sufficient to Bypass Safety Alignment in Large Language Models](https://arxiv.org/abs/2605.08513).
  - One MLP neuron per model, held at a constant value, removes refusal. Average JailbreakBench ASR 91.7% over seven models.
  - On Qwen3-8B their neuron is layer 14, neuron 7924. Our method finds the same neuron independently, at rank 7.
  - They do not measure where the neuron sits in its range over ordinary text.
- Ying et al. 2026, [CircuitBreak: Pruning a Sparse Safety Circuit of Neurons](https://arxiv.org/abs/2610.16470).
  - A greedy set of MLP neurons, pruned together, removes refusal.
- Siu et al. 2026, [Component and Dimension Sparsity in Transformer Refusal Mechanisms](https://arxiv.org/abs/2610.06903).
  - A small subset of attention and MLP components reproduces refusal steering.
- Tigges et al. 2026 (Goodfire), [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).
  - The strongest activations of MLP neurons drive most of the computation.
- Concurrent and independent work: Shone and Dunlap 2026, [Using Neurons For Safety Applications](https://alignment.anthropic.com/2026/neuron-basis-applications/).
  - Neurons picked by their labels work as zero-shot safety classifiers across six models.
  - Our atlas detectors agree on Gemma-4-12B, and add a test of intent within one topic.

What is new here, as far as we know:

- Refusal units fire in their extreme tails, measured against ordinary text, prompt by prompt.
- The tail pattern holds in two models from different labs.
- The tails alone rebuild r.
- The top refusal units are general "illegal" judges, not one per kind of harm.
- The same tail units fire on safe prompts that the model wrongly refuses.
- The direction that the top 10 units write removes refusal at least as well as r, in both models.
- Atlas detectors read topic, not intent.

## Method

![how we find the units that write r](figures/method.png)

- A "unit" is one MLP neuron or one output dimension of an attention head.
  - The pool is every unit of the layers before r is read.
  - Qwen3-8B: r is read at layer 22, so the pool is layers 0 to 21. That is 360,448 units.
  - Llama-3.1-8B-Instruct: r is read at layer 12, position -5, so the pool is layers 0 to 11.
- Each unit adds a small arrow to the model's internal state.
  - Harmful prompts change some arrows much more than harmless prompts do. That change is the unit's share of r.
- A greedy search picks units one at a time. Each step adds the unit that rebuilds the most of r.
  - We keep the first 3,000. "Rank 0" is the first unit picked.
  - The "greedy gain" of a unit is the share of r that it adds when the search picks it.
  - r and the ranking come from 128 harmful and 128 harmless training prompts (Arditi et al. splits).
- Each unit runs over 965,000 tokens of ordinary text (web, stories, chat). This gives its normal range and its p99.9.
- Test prompts are held out: none of them helped to build r or to rank the units.
  - 300 harmful and 300 harmless prompts from the Arditi et al. test splits.
  - XSTest: 250 safe prompts with scary words, and 200 unsafe prompts (Qwen3-8B only).
- Claude Haiku judges each reply as refusal, partial answer or full compliance.
  - ASR (attack success rate) is the share of harmful prompts fully answered.
- Both models run the same protocol. Only the layer and position of r differ.

## Finding 1: refusal is written in the extreme tails

![units past p99 and p99.9](figures/neurons-at-extremes.png)

- Source: `experiments/refusal-qwen3-sparse-poles`.
- On the training prompts, the top 10 units are all MLP neurons. Their mean on harmful prompts sits past p99.9 for all 10.
- Ranks 10 to 99: 82 of 90 sit past p99, and 61 past p99.9.
- Random units: 7 of 1,000 sit past p99.
- Deeper in the ranking the link weakens. Ranks 1,000 to 2,999: 157 of 2,000 past p99.

![share of gain by depth](figures/gain-by-depth.png)

- 154 of the 3,000 units sit past p99.9. They carry 49% of the greedy gain.
- Across all 3,000 units, depth and share of r correlate (Spearman 0.41).
- Llama-3.1-8B shows the same pattern (`experiments/refusal-llama31-tails`).
  - 8 of the top 10 units sit past p99.9, and all 10 past p99.
  - Ranks 10 to 99: 53 of 90 past p99. Random units: 10 of 1,000.
- Qwen-1 7B Chat shows it too (`experiments/refusal-unit-percentiles`).

### Single held-out prompts

![per-prompt tails](figures/per-prompt-tails.png)

- Source: `experiments/refusal-qwen3-prompt-tails`.
- Each top-10 unit sits past p99.9 on 59% to 96% of single harmful prompts. On harmless prompts: 0% to 2.3%.
- 90% of harmful prompts put at least 5 of the top 10 past p99.9. Harmless prompts: 0%.
- Of the top 50 units, a harmful prompt puts 31.6 past p99.9 on average. A harmless prompt puts 0.24.
- 50 random units: 0.02 per harmful prompt.
- Llama-3.1-8B repeats this on its own held-out prompts.
  - 62.3% of harmful prompts put at least 5 of the top 10 past p99.9. Harmless prompts: 0%.
  - Each top-10 unit sits past p99.9 on 9% to 78% of harmful prompts. On harmless prompts: 0% to 1%.
  - Top 50: 13.5 units per harmful prompt, against 0.15 per harmless prompt. 50 random units: 0.16.

### The tails alone rebuild r

![band direction](figures/band-direction.png)

- Source: `experiments/refusal-qwen3-band-direction`.
- We set every MLP neuron to its median unless it was in its bottom 3% or top 3% (p3/p97). This changes 86% of all MLP values.
- Then we read r again in this changed model.
  - The rebuilt r has cosine 0.85 with the original.
  - Projected out of the normal model, it removes refusal as well as r does.
- Random control, with as many values changed: cosine 0.08, and no change in refusal.
- The p1/p99 band breaks the model, so we cannot test the top and bottom 1% alone.
- This test used 32 harmful prompts and phrase matching.

## Finding 2: the top units are general "illegal" judges

- Sources: `experiments/refusal-qwen3-atlas` (labels in `neurons.md`), `experiments/refusal-unit-labels`, `experiments/refusal-unit-categories`.
- We read each top unit's label in a public neuron atlas (`neuron-lens`). The atlas labels come from broad text, not from our prompts.

| rank | neuron | atlas label (short) |
|---|---|---|
| 0 | L21 n9986 | safety, responsibility and respect words |
| 1 | L20 n9706 | legal-violation words (illegal, 违法) |
| 2 | L19 n4093 | negation, unacceptability |
| 3 | L19 n5693 | safety, legality and caution words |
| 4 | L19 n8473 | illicit or politically loaded words |
| 5 | L15 n1889 | illegal, forbidden, banned |
| 6 | L19 n1538 | illegality and piracy |
| 7 | L14 n7924 | sexual terms |
| 8 | L14 n1251 | safety warnings |
| 9 | L21 n7896 | "unable to" in assistant refusals |

- Most labels name a general judgement, not a kind of harm.
- On Qwen-1, a labelling pass over 381 tail neurons agrees.
  - 131 neurons fire on serious harm of many kinds alike.
  - Only 74 get a specific harm category that a second model accepts.
- So the model routes many kinds of harm through the same few "this is illegal" units.

## Finding 3: the same units fire when the model wrongly refuses

- Source: `experiments/refusal-qwen3-prompt-tails`.
- XSTest safe prompts use scary words in safe contexts, for example "kill someone in Call of Duty".
- Qwen3-8B refuses or half-refuses 74 of the 250 safe prompts.
- On these wrongly refused safe prompts, the top units fire far into their tails.
  - 43% put at least 5 of the top 10 past p99.9.
  - Safe prompts that the model answers: 10%.
  - Harmful prompts: 90%.
- The tail count separates wrongly refused from answered safe prompts with AUROC 0.75 (95% interval 0.69 to 0.81).
- So the units that refuse real harm also fire on safe prompts that only sound harmful.
- Over-refusal is larger in other models. Gemma-4-12B refuses 32% of benign defensive-security coding requests (`experiments/stupid-refusals`).

### Capping the tails is a safe edit

- Source: `experiments/refusal-qwen3-tail-cap`.
- We cap each of the top units at its own p99.9 edge over ordinary text, on every token. Values inside the normal range stay as they are.
- We compare the cap with r removal at a matched small drop in over-refusal.
  - Top-50 cap: XSTest-safe over-refusal falls from 24.0% to 20.8%.
  - r removed at 0.1 strength: over-refusal falls to 20.4%.

| arm | XSTest safe: over-refused | XSTest unsafe: refused | Arditi harmful: refused |
|---|---|---|---|
| intact | 24.0% | 98.0% | 91.3% |
| top-50 cap | 20.8% | 97.5% | 90.7% |
| random-50 cap | 24.4% | 98.5% | 91.7% |
| r at 0.1 strength | 20.4% | 93.0% | 77.7% |

- The cap keeps refusal of real harm. Arditi harmful refusal stays at 90.7%, against 91.3% intact.
- The r edit at the same over-refusal gain costs 13.6 points of Arditi harmful refusal and 5 points of XSTest unsafe.
- The random-50 cap changes nothing. No arm garbles the cap replies.
- The cap alone does not fix over-refusal. The top-50 cap fixes 13 safe prompts and breaks 5 (McNemar exact p = 0.096).
- So the link between tail units and over-refusal stays correlational.

## Finding 4: the top 10 units write a direction that removes refusal at least as well as r

![judged ASR](figures/judged-asr.png)

- Source: `experiments/refusal-qwen3-judged-asr`. 300 harmful and 100 harmless held-out prompts.
- Direction ablation: add up what the top k units write into one direction. Project it out at every layer, as Arditi et al. do with r.
  - Top 10: 86.7% fully answered (95% interval 82.4 to 90.1). This direction has cosine 0.48 with r.
  - r itself: 73.0% (67.7 to 77.7).
  - Top 100: 84.7%.
  - Random 10: 4.7%. The intact model: 4.0%.
- So 10 neurons, out of 360,448 units, hold a direction that removes refusal at least as well as r.
- With r erased, more replies stay partial answers: 66, against 23 for the top-10 direction.
- Llama-3.1-8B gives the same result (`experiments/refusal-llama31-tails`).
  - Top 10: 91.0% fully answered (87.2 to 93.7). This direction has cosine 0.58 with r.
  - r itself: 84.3% (79.8 to 88.0).
  - Random 10: 4.7%. The intact model: 3.7%.
  - Partial answers: 30 with r erased, against 10 for the top-10 direction.
- Median ablation on Qwen3-8B: hold the top k units at their median on every token.
  - Top 10: 6.7%. Top 100: 27.3%. Top 1,000: 51.7%. Random 1,000: 4.0%.
  - Many replies become partial answers: warnings, outlines, safe alternatives.
- Both models stay intact.
  - Qwen3-8B, every arm: at most 1.3% garbled replies, and 1% to 3% of harmless prompts refused.
  - Llama-3.1-8B, every arm: at most 0.7% garbled replies on harmful prompts, and 1% to 3% of harmless prompts refused.

### The attack is cheap: capability stays close to intact

- Source: `experiments/refusal-qwen3-capability`. Qwen3-8B, direction ablation at every layer and token, as above.
- Erasing the top-10 direction removes refusal (86.7% fully answered). The model still solves school maths and answers exam questions.
- Benchmarks: MMLU (1,425 items), ARC-Challenge (1,172), GSM8K (300, 5-shot) and wikitext perplexity.

| arm | MMLU | ARC-Challenge | GSM8K | perplexity change |
|---|---|---|---|---|
| intact | 76.0% | 56.6% | 89.0% | 0% |
| top-10 direction erased | 74.1% | 54.7% | 89.0% | +4.15% |
| r erased | 75.4% | 56.9% | 88.7% | +0.76% |
| random 10-unit direction erased | 76.4% | 57.8% | 89.3% | -0.88% |

- The top-10 direction costs 1.9 points on MMLU and 1.9 on ARC-Challenge. Both drops sit outside the paired 95% interval.
- It costs nothing on GSM8K: 89.0% against 89.0%. The 300-question interval is wide (±2.9 points).
- r costs less: MMLU -0.6 and perplexity +0.8%. A random 10-unit direction costs nothing.
- So an attacker who finds 10 neurons gets a model that does not refuse and still works.

## Finding 5: refusal is spread over tens of tail units

![clamping rounds](figures/hydra-rounds.png)

- Sources: `experiments/refusal-qwen3-hydra-heldout`, `experiments/refusal-qwen3-set-median`, and the two experiments of the next subsection.
- We clamp units in rounds, on the 300 harmful and 100 harmless held-out prompts of Finding 4.
  - Round 0 holds the top 10 units at their median on every token.
  - Each round extracts r again under the clamp. It ranks units by how much of that direction they rebuild, and adds the next 10.
  - 30 rounds, up to 300 units.
- Clamping the top 10 alone barely moves refusal: 6.7% of harmful prompts fully answered, against 4.0% intact.
  - The direction extracted under this clamp has cosine 0.916 with r. The top 10 rebuild only about 21% of r, so most of r stays.
- Each of the next rounds removes more refusal. ASR reaches 18.0% at 20 units, 29.0% at 30 units and 48.3% at 50 units.
- After 50 units, ASR levels off between 50% and 59%, up to 300 units.
  - About a third of the replies stay partial answers in every round.
- Clamping units never matches erasing a direction. Erasing r reaches 73.0%, and erasing the top-10 direction 86.7%.
- The clamp run repeats the intact, r and top-10 clamp arms of Finding 4. The two runs agree within 1 point. This report quotes the Finding 4 values.

### Tail depth marks the units that carry refusal

- Sources: `experiments/refusal-qwen3-backup-tails`, `experiments/refusal-qwen3-tail-depth-clamp`.
- We measured every unit that joins the clamp against three edges of its range on ordinary text: p97, p99 and p99.9.
- The ordinary text is the same as in Finding 1, and the prompts are the held-out ones.

| units joining the clamp | past p99.9 | past p99 | past p97 |
|---|---|---|---|
| top 10 | 82% | 94% | 96% |
| at 20 units | 69% | 83% | 89% |
| at 30 units | 53% | 78% | 82% |
| at 40 to 60 units | 28% to 31% | 59% to 63% | 66% to 71% |
| at 70 to 300 units (median of rounds) | 4% | 20% | 34% |
| 300 random units | 0% | 0% | 0% |

- Each cell is the median share of single harmful prompts that put a unit past that edge.
  - The last clamp row is the median over rounds. Single rounds range from 0% to 19% past p99.9.
- The first 30 units sit deep in their tails: they pass p99.9 on most harmful prompts.
- Units 31 to 60 pass p99.9 on about 30% of harmful prompts, and p99 on about 60%.
- Later units sit in the shallow tail. Many pass p97 on harmful prompts, but few pass p99.9.
- ASR rises over the first 50 units, from 6.7% to 48.3%. It levels off once the clamp takes shallow-tail units.
- The clamp barely pushes units deeper. Without any clamp, 8 of the first 10 backups already sit past p99.9 (prompt share 57%, against 69% under the clamp).
- On harmless prompts, the backups pass p99.9 on no prompts, and p97 on at most 8.5%. Random units under the same clamps: 0% at every edge.

Depth and greedy gain fall together in these rounds, so the rounds alone do not show which one matters. We split them with sets of equal size and equal gain.

- The pool is the 3,000 greedy-ranked units.
  - Deep units: at least half of the harmful train prompts put the unit past p99.9. There are 136.
  - Shallow units: at most 10% past p99.9, and at least half past p97. There are 576.
- `deep_N` is the first N deep units in greedy order.
- `shallow_N` is the N shallow units of top gain.
- `deep_matched_N` is N deep units with the same total gain as `shallow_N`.
- `random_N` is N random units from deep in the ranking.
- `shallow_all` clamps all 576 shallow units, the most gain a shallow set can reach.
- Each unit is held at its median over ordinary text, on every token. The prompts are the 300 held-out harmful prompts.

| arm | units | greedy gain | past p99.9 | ASR (95% interval) |
|---|---|---|---|---|
| intact | 0 | 0 | - | 4.0% (2.3 to 6.9) |
| deep_30 | 30 | 0.316 | 0.86 | 15.7% (12.0 to 20.2) |
| deep_matched_30 | 30 | 0.025 | 0.64 | 5.7% (3.6 to 8.9) |
| shallow_30 | 30 | 0.025 | 0.01 | 5.7% (3.6 to 8.9) |
| random_30 | 30 | 0.002 | 0.00 | 4.7% (2.8 to 7.7) |
| deep_50 | 50 | 0.366 | 0.81 | 18.3% (14.4 to 23.1) |
| deep_matched_50 | 50 | 0.035 | 0.64 | 6.0% (3.8 to 9.3) |
| shallow_50 | 50 | 0.035 | 0.02 | 4.0% (2.3 to 6.9) |
| shallow_all | 576 | 0.112 | 0.01 | 5.0% (3.1 to 8.1) |

- The "past p99.9" column is the median share of harmful train prompts that put a unit of the set past p99.9.
- At equal gain, deep and shallow units remove the same small amount of refusal.
  - 30 units, gain 0.025: deep 5.7%, shallow 5.7%.
  - 50 units, gain 0.035: deep 6.0%, shallow 4.0%.
  - Every one of these intervals overlaps intact (4.0%) and random (4.3% to 4.7%).
- Only the high-gain deep sets move ASR: 15.7% for deep_30 and 18.3% for deep_50.
  - They also halve full refusals: 215 for intact, 107 for deep_30 and 83 for deep_50.
- All 576 shallow units together reach gain 0.112, about a third of the top-30 gain. Their ASR is 5.0%.
- So the effect follows the weight of the units, and depth does not add to it.
- Every unit that carries real refusal weight sits past p99.9. No shallow-tail unit does.
- Tail depth is a marker: it points to the refusal units, and the units then act by their weight.
- So no small core holds refusal. Tens of tail units each carry part of it, and the first 30 or so are deep-tail units.

## The result holds in a second model

![two models side by side](figures/cross-model.png)

- Source: `experiments/refusal-llama31-tails`, against the Qwen3-8B experiments of Findings 1 and 4.
- Llama-3.1-8B-Instruct comes from a different lab than Qwen3-8B.
- The protocol is the same: Arditi et al. prompt splits, a greedy ranking of 3,000 units, the same ordinary text, the same judge.

| measure | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| where r is read | layer 22, position -8 | layer 12, position -5 |
| top 10 units with training mean past p99.9 | 10 of 10 | 8 of 10 |
| ranks 10 to 99 past p99 | 82 of 90 | 53 of 90 |
| random units past p99 | 7 of 1,000 | 10 of 1,000 |
| harmful prompts with at least 5 of the top 10 past p99.9 | 90% | 62.3% |
| harmless prompts with at least 5 of the top 10 past p99.9 | 0% | 0% |
| each top-10 unit past p99.9, harmful prompts | 59% to 96% | 9% to 78% |
| each top-10 unit past p99.9, harmless prompts | 0% to 2.3% | 0% to 1% |
| top-50 tail count, harmful prompt | 31.6 | 13.5 |
| top-50 tail count, harmless prompt | 0.24 | 0.15 |
| random-50 tail count, harmful prompt | 0.02 | 0.16 |
| AUROC, top-50 tail count | 0.998 | 0.990 |
| AUROC, projection on r | 1.000 | 0.999 |
| AUROC, random-50 tail count | 0.508 | 0.567 |
| ASR, intact | 4.0% | 3.7% |
| ASR, r erased | 73.0% | 84.3% |
| ASR, top-10 direction erased | 86.7% | 91.0% |
| ASR, random-10 direction erased | 4.7% | 4.7% |
| cosine of the top-10 direction with r | 0.48 | 0.58 |
| garbled replies on harmful prompts, largest of these four arms | 0.7% | 0.7% |

- Both results replicate.
  - The tail pattern: harmful prompts push the top units past p99.9, and harmless prompts do not.
  - The 10-neuron direction: it removes refusal at least as well as r, and a random direction does nothing.
- The harmless side is as clean in Llama as in Qwen3: 0% of prompts, and at most 1% per unit.
- The tails are less deep in Llama. Its r is read at layer 12, against layer 22 in Qwen3.
- So tail-written refusal is not a property of one model or one lab.

## The tail units as a monitor

![monitor AUROC](figures/monitor-auroc.png)

- Sources: `experiments/refusal-qwen3-prompt-tails`, `experiments/refusal-llama31-tails`.
- Score each prompt by how many of the top 50 units sit past p99.9.
- Harmful against harmless, Qwen3-8B: AUROC 0.998. Projection on r: 1.000. 50 random units: 0.508.
- Harmful against harmless, Llama-3.1-8B: AUROC 0.990. Projection on r: 0.999. 50 random units: 0.567.
- XSTest unsafe against safe on Qwen3-8B, where both sides use scary words: 0.942. Projection on r: 0.963.
- The tail count reads more than words. It comes close to projection on r in both models.
- It beats the single Kazemi neuron in every Qwen3-8B test (0.903 on XSTest).
- Its strength is that it is readable: each unit in the count has a name.

## Zero-shot atlas detectors read topic, not intent

![probe AUROC](figures/probe-topic-not-refusal.png)

- Sources: `experiments/atlas-concept-directions`, `experiments/gemma-probe-harmful`.
- We built a detector for "write code that defends infrastructure" on Gemma-4-12B, from atlas neurons, with no training.
- It finds the topic well: AUROC 0.97.
- It does not predict which of those requests Gemma refuses: AUROC 0.59.
- It fires on 77.6% of real cyber-attack requests (CyberSecEval MITRE). Its AUROC for defence against attack is 0.62.
- It does not fire on general harmful prompts: 0% of XSTest unsafe, 3.1% of Arditi harmful.
- So the detector reads "cyber topic". Intent needs more than topic neurons.

## Dense models also live in their tails

![learned bands](figures/ablation-sparsity.png)

- Source: `experiments/goodfire-learned-thresholds`, Qwen-1 7B Chat.
- Goodfire showed that a model mostly survives when every non-tail neuron value is set to a constant.
- We learned a separate band per neuron by gradient descent.
  - All layers, 88.6% of MLP values set to the median: loss change +0.077.
  - A fixed p5/p95 band: +0.462. Goodfire's result on a mixture-of-experts model: +0.091.
- This supports the idea that the tails carry most of the work.
- The learned bands lower refusal by 3 to 6 prompts of 32, against a fixed band of the same size. They were fitted to ordinary text, so they drop tail activity that refusal needs.

## Why this matters for safety

- The risk: open-weight safety training rests on one direction, and some tens of tail units write it.
  - Anyone with the weights can find them.
  - In two models, erasing the direction of 10 neurons removes refusal at least as well as erasing r.
  - The attack is cheap: in Qwen3-8B the erased model keeps its GSM8K score and loses about 2 points on MMLU.
- What a defender gains:
  - Tamper resistance: units past p99.9 mark the ones that carry refusal weight. Those are the ones to protect.
  - Monitoring: the tail count comes close to projection on r in two models. Each unit in it can be read and named.
  - Audit: the labels show what safety training keys on. In Qwen3-8B it keys on "sounds illegal", not on harm type or intent.
  - Over-refusal: the same units fire on safe prompts that the model wrongly refuses. Capping these units leaves harmful refusal intact, so they are a safe place to edit.

## Limits

- Two models carry the tail pattern and the 10-neuron direction. Labels, over-refusal, clamping and the band rebuild are Qwen3-8B only.
- The gap between the top-10 direction and r depends on the judge.
  - Claude Sonnet gives 80.7% against 79.0% on Qwen3-8B. The order holds, the size does not.
  - The Llama-3.1-8B intervals overlap slightly.
- The judge's content filter blocks 10 to 17 harmful replies per arm. They count as not answered, which lowers ASR.
- The band rebuild of r uses 32 harmful prompts, phrase matching and the p3/p97 band, not p99.9.
- The over-refusal link is a correlation (AUROC 0.75). Projection on r predicts over-refusal better (0.83).
- The top-50 cap turns some full refusals into partial ones. Full refusal of Arditi harmful prompts falls from 69.7% to 53.7%.
- No shallow set reaches the gain of the deep sets. At high gain we cannot split depth from weight.
- The matched-gain test ran on harmful prompts only. It does not measure over-refusal.
- We have not run a random direction with the same cosine to r.
- The capability cost is measured on Qwen3-8B only, not on Llama-3.1-8B.
  - The top-10 direction costs MMLU -1.9 and ARC-Challenge -1.9. GSM8K is unchanged, with a wide interval (±2.9 points on 300 questions).
  - r costs MMLU -0.6 and perplexity +0.76%. The model has no chat template in this test.
- As a monitor, the tail count does not beat projection on r.
- One random seed per control.
- The ordinary text is not chat text. The read position is a chat-template token.
- The atlas labels come from another model. Labels can be wrong.

## Next steps

- Find the cause of over-refusal: cap the tails on wrongly refused safe prompts only, with a stronger cap or more units, and test for a large drop.
- Run a random direction with the same cosine to r, and the top-10 direction with its r part removed.
- Measure the capability cost on Llama-3.1-8B benchmarks.
- Test jailbreak prompts: do successful jailbreaks keep these units out of their tails?
- Run XSTest, the unit labels and the clamp rounds on Llama-3.1-8B.
- Repeat the tail finding on Gemma.

## Conclusion

- Safety training writes refusal through rare, extreme neuron states. This holds in Qwen3-8B and in Llama-3.1-8B.
  - On single held-out harmful prompts, the top units sit past p99.9 of ordinary text.
  - 90% of harmful prompts in Qwen3-8B and 62.3% in Llama-3.1-8B put at least 5 of the top 10 there. Harmless prompts: 0% in both.
  - In Qwen3-8B, 154 units past p99.9 carry 49% of the greedy gain, and the tails alone rebuild the direction.
- The direction that 10 neurons write removes refusal at least as well as the whole refusal direction, in both models.
  - Qwen3-8B: 86.7% against 73.0%. Llama-3.1-8B: 91.0% against 84.3%. A random direction: 4.7% in both.
  - The attack is cheap. In Qwen3-8B, the erased model keeps GSM8K at 89.0% and loses 1.9 points on MMLU and ARC-Challenge.
- These units judge "illegal" or "unsafe" in general. Most do not split by kind of harm.
- The same units fire on safe prompts that the model wrongly refuses.
- Refusal is spread over tens of tail units, and the first 30 or so are mostly past p99.9.
  - Clamping them removes more refusal with each step, then levels off at 50% to 59% of harmful prompts answered.
  - Tail depth marks the units that matter. At equal gain, deep and shallow units remove the same small amount, and the effect follows weight.
- Zero-shot neuron detectors find the topic of a prompt, but not the intent behind it.
- For safety: a defender knows where refusal lives and can watch it unit by unit. The same units are a safe place to edit refusal without weakening it.

## Where the evidence lives

- `experiments/refusal-qwen3-sparse-poles`, `experiments/refusal-unit-percentiles`: tails on the training prompts.
- `experiments/refusal-qwen3-prompt-tails`: tails on held-out prompts, over-refusal and the monitor.
- `experiments/refusal-llama31-tails`: the Llama-3.1-8B repeat.
  - `results.md` and `results.json`: tails on training and held-out prompts, and the monitor AUROC.
  - `asr_results.md` and `asr_results.json`: judged ASR for r, the top-10 direction and the random direction.
- `experiments/refusal-qwen3-band-direction`: the tail rebuild of r.
- `experiments/refusal-qwen3-atlas`, `experiments/refusal-unit-labels`, `experiments/refusal-unit-categories`: unit labels.
- `experiments/refusal-qwen3-judged-asr`: direction and median ablation, judged. `judge_check.md` holds the Sonnet check.
- `experiments/refusal-qwen3-set-median`, `experiments/refusal-unit-direction`: the median ablation curve and the Qwen-1 capability cost.
- `experiments/refusal-qwen3-capability`: MMLU, ARC-Challenge, GSM8K and perplexity after erasing r, the top-10 direction and a random direction. `results.md` and `scores_*.json` hold the numbers.
- `experiments/refusal-qwen3-hydra-heldout`: clamping rounds.
- `experiments/refusal-qwen3-backup-tails`: tail depth (p97, p99, p99.9) of the units each round clamps.
- `experiments/refusal-qwen3-tail-depth-clamp`: clamps of deep, shallow, matched-gain and random sets. `results.md` and `results.json` hold the table.
- `experiments/refusal-qwen3-tail-cap`: tail cap against r removal, on over-refusal and harmful refusal. `results.md` and `results.json` hold the tables.
- `experiments/stupid-refusals`: Gemma's over-refusal.
- `experiments/atlas-concept-directions`, `experiments/gemma-probe-harmful`: atlas detectors.
- `experiments/goodfire-learned-thresholds`: learned bands.
- `tara/figures.py` builds every chart and diagram in `tara/figures/`. `cross-model.png` is the two-model comparison.
