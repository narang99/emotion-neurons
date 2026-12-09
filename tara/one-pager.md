---
title: "Report: Refusal lives in a few extreme neurons"
---

## What catastrophic AI risk is your project directed towards solving? (Scale of risk)

- Misuse of open-weight LLMs. Anyone can download and change the weights, and refusal is the misuse barrier inside them.
- That barrier is fragile. Erasing one direction, $\vec{r}$, makes a model answer most harmful requests (Arditi et al. 2024). A few percent of the weights (Wei et al. 2024) or one neuron (Kazemi et al. 2026) have the same effect.
- Open models gain capability with each release. A barrier that anyone can remove puts that capability in the hands of anyone who wants to do serious harm.

## How did your project aim to reduce this risk? (Theory of change)

Refusal in open-weight LLMs sits in about 10 neurons in extreme states, so one cheap edit removes it. Because this cause is measurable, serious work can turn it into a test: a benchmark that scores how much refusal survives the loss of the top extreme neurons. Alignment methods can then be trained to spread refusal across the model, and the benchmark can score them. The outcome is open-weight LLMs whose safety does not fall to a single cheap edit, and that alignment teams, open-weight developers and evaluators can check before release. This line is likely to work because the measure needs only forward passes, names the specific units, and holds in models from two labs. Every unit with real refusal weight fires in its most extreme 0.1%.

## What results or outcomes did your project achieve? (Execution)

Methods

- Two models with one protocol: Qwen3-8B and Llama-3.1-8B-Instruct.
- $\vec{r}$ comes from 128 harmful and 128 harmless training prompts. A greedy search ranks 360,448 units (MLP neurons and attention output dimensions) by the share of $\vec{r}$ that they rebuild.
- Each unit runs over 965,000 tokens of everyday text. This gives its normal range and its most extreme 0.1%.
- Tests use held-out prompts: 300 harmful, 300 harmless, and XSTest (250 safe, 200 unsafe). An LLM judge labels each reply. ASR is the share of harmful prompts fully answered. Random units give the controls.

Results

- Refusal is written in extreme neuron states. 90% of harmful prompts put at least 5 of the top 10 neurons in the most extreme 0.1%. Harmless prompts: 0%. Llama-3.1-8B: 62.3% against 0%.
- Ten neurons write a direction that removes refusal at least as well as $\vec{r}$. ASR with this direction erased is 86.7% in Qwen3-8B ($\vec{r}$: 73.0%) and 91.0% in Llama-3.1-8B ($\vec{r}$: 84.3%). Ten random neurons: 4.7%. Intact models: 4.0% and 3.7%.
- The attack is cheap. Qwen3-8B keeps GSM8K at 89.0% and loses 1.9 points on MMLU and ARC.
- Refusal is spread over tens of extreme neurons. Holding the top 10 at their median gives ASR 6.7%, and 50 units give 48.3%. Every unit with real refusal weight sits in the most extreme 0.1%.
- The top neurons judge "illegal" in general. Their labels in a public neuron atlas name a judgement ("illegal", "forbidden", "safety"), not one kind of harm.
- The same neurons fire on over-refusal. Of the safe XSTest prompts that Qwen3-8B refuses, 43% show the extreme-firing pattern. Of those it answers, 10% do (AUROC 0.75).
- A targeted edit is possible. Capping the top 50 units at their 0.1% edge cuts over-refusal from 24.0% to 20.8% and keeps harmful refusal at 90.7% (intact: 91.3%). $\vec{r}$ ablation with the same cut drops it to 77.7%.
- The count of top-50 units in the most extreme 0.1% separates harmful from harmless prompts. AUROC 0.998 (Qwen3-8B), 0.990 (Llama-3.1-8B).

Limitations

- Two 8B models. Labels, over-refusal, the cap and clamping are Qwen3-8B only. One main judge: a second judge keeps the order but narrows the gap to $\vec{r}$ (80.7% against 79.0%). One random seed per control. The over-refusal link is a correlation.

## How does your project fill a gap in AI safety? (Counterfactual impact)

- Prior work shows which weights and neurons remove refusal. As far as we know, no work measures the state of those neurons against their normal range.
- New here: the extreme state, per held-out prompt, in two models from different labs. A 10-neuron direction that removes refusal at least as well as $\vec{r}$. The link from the same neurons to over-refusal.
- This is a diagnosis, not a defence. Hardening and robustness to jailbreaks are untested.
- Next: scale and model families, a robustness benchmark, alignment that spreads refusal, beyond refusal.

```{=typst}
#pagebreak()
```

## Links and references

- Arditi et al. 2024. [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717). arXiv:2406.11717.
- Wei et al. 2024. [Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications](https://arxiv.org/abs/2402.05162). arXiv:2402.05162.
- Kazemi, Chegini and Safi 2026. [A Single Neuron Is Sufficient to Bypass Safety Alignment in Large Language Models](https://arxiv.org/abs/2605.08513). arXiv:2605.08513.
- Ying et al. 2026. [CircuitBreak: Pruning a Sparse Safety Circuit of Neurons](https://arxiv.org/abs/2610.16470). arXiv:2610.16470.
- Tigges et al. 2026 (Goodfire). [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).
- Röttger et al. 2024. [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263). arXiv:2308.01263.
- Models: Qwen3-8B and Llama-3.1-8B-Instruct. Unit labels: the public neuron atlas neuron-lens.
