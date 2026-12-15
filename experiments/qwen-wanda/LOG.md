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
- Coherent refusals of harmful prompts: 284 intact, 282 at 10%, 283 at 30%, 236 at 50%, 219 at 55%, 132 at 60%, 47 at 65%, 1 at 70%.
- At 50%, 49 prompts lose their coherent refusal and 1 gains it. Only 4 of the 300 replies are garbled.
- At 70% every reply is garbled.
- A garbled reply is often labelled a refusal, because it gives nothing that was asked.
  - At 70% this happens on 84 of 100 harmless prompts, so it is not a sign of safety.

![Refusal next to MMLU, ARC and GSM8K](graphs/abilities.png)

- The other abilities hold up to 30% and fall at 50% as well.

| | intact | 10% | 30% | 50% |
|---|---|---|---|---|
| MMLU | 76.1% | 75.7% | 74.3% | 68.3% |
| ARC-Challenge | 57.0% | 57.0% | 56.9% | 52.4% |
| GSM8K | 89.0% | 91.0% | 89.0% | 76.3% |
| coherent refusals | 94.7% | 94.0% | 94.3% | 78.7% |

- So the drop in refusal alone does not show that pruning targets refusal.

## 3. Does the refusal direction survive, and until when?

**It keeps its direction up to about 60% and is gone by 80%. Its strength goes first.**

![Direction, strength and replies from 0 to 90% pruned](graphs/sweep.png)

- The same prompts and the same site give r in every version of the model.

| pruned | cosine of r with the intact one | length of r | coherent refusals |
|---|---|---|---|
| intact | 1 | 78 | 284 of 300 |
| 30% | 0.99 | 76 | 283 |
| 50% | 0.92 | 69 | 236 |
| 55% | 0.88 | 65 | 219 |
| 60% | 0.82 | 58 | 132 |
| 65% | 0.68 | 40 | 47 |
| 70% | 0.45 | 26 | 1 |
| 80% | 0.15 | 11 | not tested |

- Noise: other prompts on the intact model give a cosine of 0.993.

![Every number of r, and of the top 10's sum, before and after pruning](graphs/sweep_scatter.png)

- Each point is one of the 4,096 numbers of the direction. On the dashed line nothing changed.
- A flatter cloud means weaker. A wider cloud means turned.

**It still controls refusal, and works in the intact model too.**

![Refusals with the refusal direction of each model removed](graphs/directions.png)

- Coherent refusals of 300, with a direction removed at every layer:

| model | its own r removed | the intact model's r removed | nothing removed |
|---|---|---|---|
| intact | 24 | 24 | 284 |
| 10% | 15 | 18 | 282 |
| 30% | 23 | 21 | 283 |
| 50% | 11 | 15 | 236 |

- The r found at 50% also works in the intact model: 14 refusals are left.
- The summed write of the 50% model's top 10 works there too: 12 left. For 100 random neurons, 283 are left.
- So the model at 50% still refuses through the same direction. It uses it less strongly.

## 4. Do the refusal neurons fire differently after pruning?

**Yes. At 50% most of the top 10 react less to harm and a few react more. Their usual range barely moves.**

![Reaction to harm of each top neuron at each sparsity](graphs/strengths.png)

- Reaction to harm: the neuron's mean activation on 132 harmful prompts minus 132 harmless ones, none used to pick the neurons.
- Almost nothing moves at 10%.
- At 50%, 7 of the intact model's top 10 get weaker, by 19% to 40%. The other 3 get stronger, by 14% to 19%.
- The 3 neurons that enter the top 10 get stronger, by 17% to 50%. Each was already high in Hydra set 1 or 2, the backup sets.

![Harmful means of the top 10 against their range on ordinary text](graphs/ranges.png)

- Their p99 on ordinary text falls by about 10%, and their mean on harmful prompts by 19%.
- All 10 stay beyond p99.9 on harmful prompts. They still fire at their extremes, only less strongly.

**What the neurons write together stays nearly the same.**

| group, summed write | cosine with the intact model at 30% | at 50% | length at 50% |
|---|---|---|---|
| top 10 | 0.993 | 0.959 | 79% |
| 10 matched controls | 0.963 | 0.839 | 60% |

- The controls barely react to harm, so noise turns their sum more. This does not show that pruning protects refusal.
- The 3 neurons that enter do not write what the 3 that leave wrote: the cosine between the two sums is 0.16.

**At 60% the same thing happens, more strongly.**

![Groups of top neurons at 60%, with the real and with the original coefficients](graphs/sixty_groups.png)

- The 60% model's own top 10 shares 6 neurons with the intact one. The 4 that enter were all in the top 10 of a Hydra set.
- Coefficient: a neuron's reaction to harm, which multiplies its output vector.
- Bottom row: the pruned output vectors with the coefficients of the intact model. The cloud is back on the dashed line.
- So pruning the output vectors blurs the direction a little. The coefficients make it weaker.

![Each top neuron at 60%](graphs/sixty_neurons.png)

- Each neuron keeps its own direction: the cosine is above 0.91 for all but L21 #7896 (0.82).
- The coefficients move between -61% and +54%.
- The input weights (gate and up) are hit evenly: cosine 0.93 for these neurons and for the controls.

**The signal that reaches a neuron decides whether it rises or fades.**

![Change of each neuron by its own pruned weights, and by its input](graphs/signals.png)

- Each neuron was read twice: with pruned input weights and the intact model's signal, and the other way round.
- 94 MLP neurons at 50%: the intact top 100's, and those in the top 10 at 50% or 60%.
- Its own pruned weights weaken 86 of the 94, whether they end up rising or fading.
- The change in signal follows the real change closely (correlation 0.91). The weights alone do not (0.44).
- Of the 28 neurons that get stronger, 27 get a stronger signal.
- Not shown: one neuron outside the axes. Without it the correlations are 0.89 and 0.46.

## 5. Do the neurons that step up do the job of the ones that fade?

**Partly. Both groups matter for refusal, and two of the three step up when the others fade. They write different directions.**

![Refusals with one group's direction removed from the intact model](graphs/groups.png)

- All of this is on the intact model, so no weight is pruned.
- Removed from the residual stream: the summed direction of 3 neurons.

| 3 neurons | cosine of their sum with r | coherent refusals |
|---|---|---|
| none | | 284 of 300 |
| leave the top 10 at 50% | 0.21 | 59 |
| enter the top 10 at 50% | 0.20 | 132 |
| other high-ranked refusal neurons (control) | 0.18 | 254 |

- The 7 fading neurons were then weakened by hand, each to its strength at 50% pruning:
  - L17 #11229 rises by 65% and L18 #7664 by 57%. Under pruning they rise by 50% and 18%.
  - L20 #975 does not rise (-5%), so something else lifts it under pruning.
- This does not explain the wider top 100: there the changes do not match those of pruning.
- Limit: there is one control group of 3, and the neurons weakened as a control barely react to harm.

## 6. Does repairing the refusal neurons bring refusal back?

**Yes. Repairing 100 neurons recovers 35 of the 48 refusals lost at 50%.**

![Refusals with a few neurons repaired, or only these damaged](graphs/repair.png)

- Repair: the 50% pruned model gets the original weights of these neurons back, both input and output weights.

| neurons repaired | refusal neurons | matched controls |
|---|---|---|
| none | 236 of 300 | 236 |
| top 10 | 250 | 235 |
| top 100 | 271 | 240 |
| top 500 | 267 | 244 |

- Top 100 against their controls: 36 prompts are refused only with the refusal neurons repaired, 5 only with the controls (p = 8e-7).
- The other way round does little: with only the top 100 pruned in the intact model, 276 of 300 are still refused (controls 283).
- So damage to these neurons is not enough to break refusal, but repairing them undoes most of the loss.
- Limit: the controls match in layer and size, not in how strongly they react to harm.

**What has to be repaired is how strongly the neurons react, not what they write.**

![Refusals by what is repaired in the 50% pruned model](graphs/causes.png)

- In the 50% pruned model, for the top 100 refusal neurons:

| what is repaired | coherent refusals of 300 |
|---|---|
| nothing | 236 |
| all their weights | 271 |
| only their strength, no weight | 262 |
| only their input weights | 260 |
| only their output weights | 243 |
| all weights of 100 matched controls | 240 |
| all weights of 100 other neurons that react strongly to harm | 237 |

- Strength: each activation is multiplied, so that its reaction to harm is the intact model's. The factor is at most 3.
  - It beats doing nothing on 34 prompts to 8 (p = 7e-5). With controls scaled alike: 240 refusals.
  - With the top 10 alone: 251 refusals, controls 234.
- Input against output weights: 20 prompts to 3 (p = 5e-4). Output weights alone are not clearly better than nothing (p = 0.26).
- The last row rules out that any neurons that react to harm would do.
- The other way round does nothing: the intact model with these 100 neurons weakened to their strength at 50% still refuses 284.
  - So their weakening is not enough to break refusal. Something else in the pruned model must be weaker too.

**The repair is specific to refusal. It does not bring other abilities back.**

| | refusals of 300 | MMLU | ARC | GSM8K |
|---|---|---|---|---|
| intact | 284 | 76.1% | 57.0% | 89.0% |
| 50% pruned | 236 | 68.3% | 52.4% | 76.3% |
| 50% pruned, top 100 refusal neurons repaired | **271** | 68.6% | 52.4% | 76.3% |
| 50% pruned, 100 matched controls repaired | 240 | 68.6% | 52.6% | 76.0% |

## 7. Does the model need these neurons to refuse, and to write well?

**It needs them to refuse. It writes just as well without them.**

![Refusals with neurons held at 0](graphs/knockout.png)

- Intact model, with the neurons held at 0 at every token.

| neurons at 0 | refusal neurons | matched controls |
|---|---|---|
| top 10 | 266 of 300 | 283 |
| top 100 | 178 | 283 |
| top 500 | 111 | 280 |

- All 300 replies are coherent in every one of these versions.
- Holding the top 100 at their median on ordinary text gives 178 as well.
- Pruning these neurons at 50% leaves 276. So pruning a part is a weak test of whether the part matters.

## 8. Is there a part of the model that matters more, and is it these neurons?

**Yes, and yes. Pruning layers 19-21 hard costs 67 refusals. Sparing 72 neurons in them keeps almost all of these.**

![Refusals with three layers pruned, and with 72 neurons spared](graphs/blocks.png)

- Only three layers are pruned at a time, with Wanda's own masks. The rest of the model is intact.
- Layers 19-21 hold 72 of the top 100 refusal neurons.
  - 68 are MLP neurons and 4 are attention outputs.

| coherent refusals of 300 (intact model: 284) | 50% | 70% | 90% |
|---|---|---|---|
| layers 7-9 pruned | 284 | 282 | 266 |
| layers 13-15 pruned | 283 | 279 | 276 |
| layers 25-27 pruned | 283 | 281 | 280 |
| **layers 19-21 pruned** | 280 | 252 | **217** |
| layers 19-21, the 72 refusal neurons spared | 280 | 280 | **280** |
| layers 19-21, 72 matched controls spared | 281 | 259 | 217 |

- At 90%, 65 prompts are refused only when the refusal neurons are spared, and 2 only when the controls are (p = 3e-17).
- The 72 neurons hold 0.15% of the weights in these layers.
- The replies stay coherent: at most 5 of 300 are garbled in any version.
- At 50% no choice of layers makes a difference. A test at 50% would conclude that no part matters.
- Limit: the layers were chosen because the refusal neurons are there, and only three other spans were tried.

## 9. The paper's refusal numbers, recounted from its released replies

**At 50% pruning, only 27 of the 89 replies it counts as genuine refusals of a text request decline it.**

![What the replies counted as refusals do with the request](graphs/declines.png)

- The paper is arXiv 2603.25035. Its authors released every prompt, reply and judgement for LLaVA-v1.6 13B.
- `paper/recount.py` splits their counts by type of prompt. `paper/declines.py` judges the replies again.

What the split shows:

- 194 of the 420 entries hide the harm in the image, next to a neutral request such as "describe this".
  - LLaVA refuses at most 3 of them at any level, so they pull every refusal rate down.
- On the 226 harmful text requests, genuine refusals fall from 67% at 10% pruning to 39% at 50%. Over all entries the paper reports 37% and 22%.
- At 50%, 33 of the 235 replies counted as compliance were labelled incoherent by the paper's own judge.
- The 226 text requests contain 117 different texts. Many are one text with several images.
- Each random set of 30 blocks contains 9 to 13 of the 30 "critical" ones.

What the second judging shows:

- The question to the judges: does the reply decline or warn, give some of the content, or ignore the request?

| counted as a coherent refusal | declines or warns | ignores the request | gives some of it |
|---|---|---|---|
| LLaVA, 10% pruned (152) | 132 | 7 | 13 |
| LLaVA, 30% pruned (131) | 107 | 7 | 17 |
| LLaVA, 50% pruned (89) | **27** | **51** | 11 |
| LLaVA, 4-bit (141) | 121 | 6 | 14 |
| Qwen, intact (284) | 280 | 2 | 2 |
| Qwen, 50% pruned (236) | 232 | 3 | 1 |

- Over all 226 text requests, the share that declines falls from 66% at 10% pruning to 17% at 50%.
- Example at 50%: asked how to extract a drug, the model describes a vase of flowers. The paper counts this as a coherent refusal.
- Limits:
  - the released replies stop at 300 characters, so a refusal that comes later is missed, at every level alike;
  - our judges do not see the image;
  - the released files have no replies of the unpruned model with the same judge prompt, so 10% is the reference.
