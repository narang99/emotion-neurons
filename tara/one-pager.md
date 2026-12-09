---
title: "Report: Refusal lives in a few extreme neurons"
---

## What catastrophic AI risk is your project directed towards solving? (Scale of risk)

The risk is misuse of open-weight LLMs. Refusal is the one safety barrier inside their weights, and it is thin: erasing one direction, $\vec{r}$, makes the model answer most harmful requests (Arditi et al. 2024). We show that what 10 neurons write is enough, and the model keeps its skills. Each release is more capable, so the harm grows while the edit stays cheap.

## How did your project aim to reduce this risk? (Theory of change)

The safety of an open-weight LLM rests on refusal, and refusal falls to a cheap edit. We found the cause. About 10 neurons write refusal, and they fire far outside their normal range on harmful prompts. Because so few neurons hold refusal, an attacker can erase what they write and lose nothing else. This points to a fix: make refusal costly to remove. A developer can remove refusal many times during post-training (abliteration), so the model must rebuild it in neurons that also do skills such as writing code. Our regrowth result suggests the model can do this: with the top neurons held still, other neurons carry refusal. After such training, an edit that removes refusal also breaks the skills. Our neuron test needs only forward passes and names the exact neurons. So developers and evaluators can measure this cost before release. The outcome is open-weight LLMs where removing refusal takes far more than a cheap edit.

## What results or outcomes did your project achieve? (Execution)

Methods

- We ran one protocol on two models: Qwen3-8B and Llama-3.1-8B-Instruct.
- We find $\vec{r}$ from 128 harmful and 128 harmless prompts. A greedy search then ranks 360,448 neurons by how much of $\vec{r}$ they write.
- "Neuron signal lives at extremes" (Tigges et al. 2026, Goodfire). So we check if a neuron fires far outside its normal range: its most extreme 0.1%. We say the neuron "lights up".
- We test on 300 harmful and 300 harmless prompts that the search never saw. An LLM judge labels each reply.
- Attack success rate (ASR) is the share of harmful prompts that the model fully answers.

Results

- Ten neurons light up on harmful prompts and stay in their normal range on harmless ones.
  - 90% of harmful prompts light up at least 5 of these 10 neurons. Harmless prompts: 0%.
- These ten neurons remove refusal at least as well as $\vec{r}$.
  - Erasing what they write gives ASR 86.7%. Erasing $\vec{r}$ gives 73.0%. Ten random neurons give 4.7%.
- The attack is cheap. The model keeps its maths score (GSM8K 89.0%) and loses 1.9 points on MMLU and on ARC.
- Both results hold in Llama-3.1-8B, a model from a different lab.
  - 62.3% of harmful prompts light up 5 of its top 10 neurons. Harmless prompts: 0%.
  - ASR is 91.0%, against 84.3% for $\vec{r}$.
- Refusal grows back. Hold 300 top neurons at their median, and a new direction still gives ASR 67.3%.

Limitations

- We tested two 8B models with one main judge. The regrowth test is on Qwen3-8B only.
- The plan defends against cheap edits, not fine-tuning attacks. A short repair fine-tune may restore skills.
- We did not test the training step, jailbreaks or adaptive attacks. That is the next work.

## How does your project fill a gap in AI safety? (Counterfactual impact)

Prior work finds the refusal direction and the neurons that remove it. Nobody measured how those neurons fire against their normal range. We did, and it explains why the edit is so cheap. It also names the neurons that a robust alignment method must protect. This is a diagnosis, not yet a defence.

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
- Models: Qwen3-8B and Llama-3.1-8B-Instruct. Neuron labels: the public neuron atlas neuron-lens.
