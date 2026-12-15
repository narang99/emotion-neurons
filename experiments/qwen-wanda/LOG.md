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
