---
title: Refusal lives in the tails
subtitle: "We found the neurons that write refusal in Qwen3-8B. On 90% of held-out harmful prompts they fire past p99.9 of their normal range. On harmless prompts: 0%."
---

**In plain words:** a chat model says no through a few neurons. A harmful request pushes each of them far outside its normal range. A harmless request does not.

## Scale of risk

- Anyone can download an open-weight model and change it.
- Refusal is the main guard against misuse that ships inside the weights.
- The guard is thin. One direction from 10 of 360,448 units removes it: 86.7% of 300 harmful prompts answered, against 4.0% intact.
- Open weights cannot be recalled. Each gain in capability raises the cost of a removed guard.
- The guard also fails the other way. Qwen3-8B refuses or hedges on 74 of 250 safe XSTest prompts.

## What we measured

- A unit is one neuron, or one output dimension of an attention head. We search 360,448 units.
- We rank the units by how much of the refusal direction r they rebuild.
- Each unit runs over 965,000 tokens of ordinary text. This gives its normal range.
- The p99.9 edge is the level that 1 ordinary token in 1,000 passes.

![The first unit the search picks. Each dot is one held-out prompt.](figures/talk-unit-strip.png)

## Five results, all on held-out prompts

1. **90% against 0%.** 90% of harmful prompts push 5 or more of the top 10 units past p99.9. No harmless prompt does.
2. **10 neurons.** One direction built from the top 10 units, once erased, removes refusal at least as well as r. The model answers 86.7% of harmful prompts, against 73.0% for r.
3. **4.3% to 48.3%.** Refusal is redundant. With the top 10 units held at their median, the model answers 7.7% of harmful prompts. With 50 units held, it answers 48.3%.
4. **43% against 10%.** The same units fire on wrongly refused safe prompts. 43% of them show the tail pattern. Of answered safe prompts, 10% do.
5. **AUROC 0.942.** A count over 50 named units separates unsafe from safe XSTest prompts. This is close to r.

![Share of prompts that push 5 or more of the top 10 units past p99.9, with 95% intervals.](figures/talk-tail-count-groups.png)

## Counterfactual impact: what is new

- Prior work shows which neurons to cut. This work measures the state those neurons are in.
- New: the tail depth of each refusal unit against its own ordinary range. We measure it per held-out prompt, with a harmless control.
- New: the same units sit in their tails on safe prompts that the model wrongly refuses.
- Independent check: our search finds the neuron of Kazemi et al. at rank 7 of 360,448.
- Shone and Dunlap (Anthropic, 2026) use neurons as safety classifiers. Their work is concurrent and independent.

## Theory of change

- **Audit.** A lab counts the tail units with forward passes only. The count shows how few units carry the guard.
- **Monitor.** A defender watches 50 named units at run time. Each unit has a label that a person can read.
- **Target.** One set of units is the concrete target for two open problems: tamper resistance and over-refusal.

## Execution

- 1,050 held-out prompts: 300 harmful, 300 harmless and 450 XSTest. None of them helped to build r or to rank the units.
- An LLM judge labels every reply. Only full answers count as attack success. All rates carry Wilson 95% intervals.
- A second LLM judge checks the nine main arms.
- Random units or random directions run beside each main arm. They score 4.0% to 4.7%, the same as the intact model.
- The edited model stays coherent: at most 1.3% garbled replies.

## Next steps

- Four experiments: a second model, a causal fix for over-refusal, a capability cost check, and a clamp of shallow-tail units first.

Evidence: `experiments/refusal-qwen3-prompt-tails`, `-hydra-heldout`, `-judged-asr`, `-backup-tails`. Full report: `tara/tara.md`.
