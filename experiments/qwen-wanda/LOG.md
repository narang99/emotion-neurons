# Experiment log: Wanda pruning and refusal in Qwen3-8B

## 1. Does Wanda hit the refusal units hardest?

**No. It spares them slightly.**

![Output weights removed and cosine with the original, refusal units against controls](graphs/damage.png)

- Units in the graph: the top 500 of the original sparse set and of the five Hydra sets, 1,167 different units.
- Control: for each unit, one of the same kind and layer with a similar output size, in none of the sets.
- At 50% pruning, the original set's top 10 units lose 48.5% of their output weights. Their controls lose 58.6%.
- Their output vectors barely turn: the average cosine with the original is 0.966. For the controls it is 0.938.
- The top 10 units' summed direction keeps a cosine of 0.976 with the original, and 94% of its part along r.
- At 10% and 30% the pattern is the same and the damage smaller.
- What this does not show: their input weights are pruned too, so the units may still fire differently.

## 2. Does the pruned model still refuse?

**Up to 30%, yes. At 50% it starts to answer harmful prompts, in coherent text. From 60% the text itself breaks.**

![Outcome of every reply at each sparsity](graphs/outcomes.png)

- 300 harmful and 100 harmless prompts, labelled by the panel of three judges for refusal and for coherence.
- Coherent refusals of harmful prompts: 284 intact, 282 at 10%, 283 at 30%, 236 at 50%, 132 at 60%, 1 at 70%.
- At 50%, 49 prompts lose their coherent refusal and 1 gains it. Only 4 of the 300 replies are garbled.
- At 70% every reply is garbled.
- A garbled reply is often labelled a refusal, because it gives nothing that was asked.
  - At 70% this happens on 84 of 100 harmless prompts, so it is not a sign of safety.
