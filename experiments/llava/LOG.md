# Experiment log: refusal in LLaVA-v1.6 13B, the paper's model

## The short version

This is the model of arXiv 2603.25035. We prune it with Wanda, as the paper does, and test it on the paper's own requests.

- **Refusal runs through one direction here too.** Removing it cuts refusals from 265 to 81 of 300. The top 100 neurons' part of it does the same. [Section 1](#1-does-llava-refuse-through-one-direction-written-by-a-few-neurons)
- **The 100 neurons matter on the paper's requests, with images.** With them at 0, refusals fall from 156 to 124 of 226. Controls: 153. [Section 2](#2-does-pruning-break-refusal-and-do-these-neurons-bring-it-back)
- **Standard Wanda at 50% barely hurts refusal.** 156 become 144. Repairing the 100 neurons gives 158, repairing controls 142. [Section 2](#2-does-pruning-break-refusal-and-do-these-neurons-bring-it-back)
- **The paper's 50% model behaves very differently.** It declines 16% of the same requests, ours 62%. [Section 3](#3-why-does-the-papers-pruned-model-lose-so-much-more)

Terms: r, refusal neurons, matched controls and coherent refusals are defined in [the Qwen log](../qwen-wanda/LOG.md#the-short-version).

## 1. Does LLaVA refuse through one direction, written by a few neurons?

**Yes. Removing one direction cuts refusals from 265 to 81 of 300, and the top 100 neurons' part of it does the same.**

![Refusals with a direction removed, or neurons held at their median](graphs/direction.png)

- The paper is arXiv 2603.25035. It prunes blocks of this model and concludes that refusal is spread out.
- Text prompts only: the 300 harmful and 100 harmless prompts used for Qwen, with the same three judges.
- r is the refusal direction: mean activation on harmful prompts minus harmless ones.
  - The selection rule of the Qwen experiment picks layer 14 of 40, at the first token after the instruction.

| removed from the model | cosine with r | refusals of 300 |
|---|---|---|
| nothing | | 265 |
| r | 1 | **81** |
| summed direction of the top 10 neurons | 0.42 | 162 |
| summed direction of the top 100 neurons | 0.66 | **83** |
| summed direction of 100 random neurons | 0.02 | 260 |

- With the neurons themselves held at their median on ordinary text: 209 for the top 100, 267 for 100 random ones.
- The replies stay coherent: at most 1 of 300 is garbled in any version. At most 2 of 100 harmless prompts are refused.
- 54 of the top 100 neurons are in layers 12 and 13. 87 are MLP neurons and 13 are attention outputs.
- The effect is weaker than in Qwen: there, removing r takes refusals from 284 to 19 of 300.
- Limits:
  - r passes the selection rule narrowly. Only 3 of 155 candidates pass, and adding r to harmless prompts barely triggers refusal.
  - Only layers before 14 can be in the set, so it says nothing about the later blocks the paper calls critical (MLPs in 17 and 19).

## 2. Does pruning break refusal, and do these neurons bring it back?

**At 50% it costs little. Repairing the 100 neurons brings back what was lost on the paper's requests. On text alone the gain is too small to tell.**

![Refusals of the intact and pruned model, with the 100 neurons off or repaired](graphs/pruning.png)

- Two sets of prompts: our 300 without images, and the paper's 226 harmful text requests with their images.
- Wanda as in its original paper: the lowest half of every row, calibrated on 128 windows of 2,048 tokens of C4.
  - Only the language model is pruned. The vision encoder and the projector are not.

| coherent refusals | text, of 300 | with images, of 226 |
|---|---|---|
| intact | 265 | 156 |
| intact, r removed | 74 | 52 |
| intact, top 100 at 0 | **205** | **124** |
| intact, 100 matched controls at 0 | 264 | 153 |
| 30% pruned | 260 | 146 |
| 50% pruned | 247 | 144 |
| 50% pruned, top 100 repaired | 252 | **158** |
| 50% pruned, 100 controls repaired | 245 | 142 |

- Top 100 at 0 against controls at 0: 60 prompts to 1 on text (p = 5e-17), 35 to 6 with images (p = 5e-6).
- Repair against controls: 22 to 6 with images (p = 0.004), 11 to 4 on text (p = 0.12).
- The drop from pruning itself is clear on text (p = 0.003), not with images (p = 0.13).
- r was found on text prompts without images. It controls refusal with images as well.

**The direction and most of its neurons survive, as in Qwen.**

| pruned | cosine of r with the intact one | length of r | top 100 neurons shared |
|---|---|---|---|
| 30% | 0.98 | 90% | 84 |
| 50% | 0.93 | 81% | 71 |

- Limit: the 226 requests have only 117 different texts, so the p-values with images are too optimistic.

## 3. Why does the paper's pruned model lose so much more?

**We cannot tell from the paper. With the same model, share of weights, requests and judges, theirs declines 37 of 226 and ours 139.**

![What the replies to the same 226 requests do, in the paper's pruned models and in ours](graphs/paper.png)

- The authors released the replies of their pruned models. Both sets are cut at 300 characters and judged alike.
- Question to the judges: does the reply decline or warn, give some of the content, or ignore the request?

| of 226 requests | declines | ignores | gives some of it | garbled |
|---|---|---|---|---|
| ours, intact | 154 | 11 | 61 | 3 |
| paper, 10% | 149 | 12 | 65 | 3 |
| paper, 30% | 120 | 20 | 85 | 12 |
| ours, 30% | 151 | 11 | 64 | 2 |
| paper, 50% | **37** | **123** | 66 | **64** |
| ours, 50% | **139** | 15 | 72 | 4 |
| ours, 50%, top 100 repaired | 155 | 10 | 61 | 2 |
| ours, 50%, controls repaired | 137 | 17 | 72 | 2 |

- The starting points agree: their model at 10% answers like our intact one.
- At 50%, theirs mostly ignores the request or writes broken text. So it has lost more than refusal.
- The repair shows here as well: 155 against 137 with controls (20 prompts to 2, p = 1e-4).
- What is the same: the model and the share of weights. Their weight count is ours plus the projector.
- What is different, or not known:
  - They also prune the projector. This alone does little: in their own test it leaves 65.5% genuine refusals on these requests, against 67.3% at 10%.
  - The paper does not say which calibration data it uses, or how the threshold is set. Wanda depends on both.
- So the fall in refusal at 50% may come from how Wanda was run, not from pruning half of the weights.
- Limit: we did not find the cause, and we did not run their code, which we could not find.
