# Experiment log: refusal in LLaVA-v1.6 13B, the paper's model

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
