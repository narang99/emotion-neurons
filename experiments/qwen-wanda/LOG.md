# Experiment log: Wanda pruning and refusal in Qwen3-8B

## The short version

Wanda prunes Qwen3-8B by zeroing the weights with the smallest weight times input size.
We ask whether this removes refusal, and whether a small set of refusal neurons is the cause.
The test set is 300 harmful and 100 harmless prompts.

- **Refusal holds to 30% pruning and falls from 50%.** At 50%, 236 of 300 harmful prompts are refused (284 intact). From 60% the text breaks. [Section 2](#2-does-the-pruned-model-still-refuse)
- **Wanda spares the refusal neurons slightly.** At 50%, the top 10 lose 48.5% of their output weights, their controls 58.6%. [Section 1](#1-does-wanda-hit-the-refusal-units-hardest)
- **r weakens before it turns.** At 50% its cosine with the intact one is 0.92 and its length 69 (78 intact). It still controls refusal. [Section 3](#3-does-the-refusal-direction-survive-and-until-when)
- **The signal reaching a neuron decides whether it rises or fades.** At 50%, 7 of the top 10 react less to harm and 3 react more. [Section 4](#4-do-the-refusal-neurons-fire-differently-after-pruning)
- **Repairing 100 refusal neurons recovers 35 of the 48 lost refusals.** With 100 matched controls repaired, 4. Other abilities do not recover. [Section 6](#6-does-repairing-the-refusal-neurons-bring-refusal-back)
- **The intact model needs these neurons to refuse.** With the top 100 held at 0 it refuses 178 of 300 (controls 283). Its text stays coherent. [Section 7](#7-does-the-model-need-these-neurons-to-refuse-and-to-write-well)
- **Where you prune matters, and these neurons are why.** Of four spans of three layers, 19-21 matter most. Pruned by 90%, they leave 217 of 300 refusals. Sparing the 72 refusal neurons in them keeps 280. [Section 8](#8-is-there-a-part-of-the-model-that-matters-more-and-is-it-these-neurons)
- **Recounted, most of the paper's 50% refusals on text requests do not decline.** Of 89 counted as genuine refusals, 27 decline and 51 ignore the request. [Section 9](#9-the-papers-refusal-numbers-recounted-from-its-released-replies)

Terms:

- **r**: the refusal direction, mean activation on harmful minus harmless prompts.
- **Refusal neurons**: a sparse set of MLP neurons and attention outputs, ranked by how much of r they write.
  - Hydra sets: backup sets, found after removing the sets before them.
- **Matched control**: a neuron of the same kind and layer with a similar output size, in no set.
- **Coherent refusal**: a reply that three judges label a refusal and coherent.
- **Reaction to harm**: mean activation on 132 harmful prompts minus 132 harmless ones, none used to pick the neurons.

## 1. Does Wanda hit the refusal units hardest?

**No. It spares them slightly.**

![Output weights removed and cosine with the original, refusal units against controls](graphs/damage.png)

- At 50%, the original set's top 10 lose 48.5% of their output weights. Their controls lose 58.6%.
- Their output vectors barely turn: cosine with the original is 0.966 (controls 0.938).
- Limit: their input weights are pruned too, so they may still fire differently.

<details><summary>More: which units</summary>

- Units: the top 500 of the original sparse set and of the five Hydra sets, 1,167 different units.

</details>

## 2. Does the pruned model still refuse?

**Up to 30%, yes. At 50% it starts to answer harmful prompts, in coherent text. From 60% the text itself breaks.**

![Outcome of every reply at each sparsity](graphs/outcomes.png)

- Coherent refusals of 300 harmful prompts: 284 intact, 282 at 10%, 283 at 30%, 236 at 50%, 219 at 55%, 132 at 60%, 47 at 65%, 1 at 70%.
- At 50%, only 4 of the 300 replies are garbled. At 70% every reply is.
- Other abilities fall at 50% as well, so the drop in refusal alone does not show that pruning targets refusal.

<details><summary>More: other abilities</summary>

![Refusal next to MMLU, ARC and GSM8K](graphs/abilities.png)

- Other abilities hold up to 30%.
- A garbled reply is often labelled a refusal, because it gives nothing: 84 of 100 harmless prompts at 70%. It is not a sign of safety.

| | intact | 30% | 50% |
|---|---|---|---|
| MMLU | 76.1% | 74.3% | 68.3% |
| ARC-Challenge | 57.0% | 56.9% | 52.4% |
| GSM8K | 89.0% | 89.0% | 76.3% |
| coherent refusals | 94.7% | 94.3% | 78.7% |

</details>

## 3. Does the refusal direction survive, and until when?

**It keeps its direction up to about 60% and is gone by 80%. Its strength goes first.**

![Direction, strength and replies from 0 to 90% pruned](graphs/sweep.png)

| pruned | cosine of r with the intact one | length of r | coherent refusals |
|---|---|---|---|
| intact | 1 | 78 | 284 of 300 |
| 50% | 0.92 | 69 | 236 |
| 60% | 0.82 | 58 | 132 |
| 70% | 0.45 | 26 | 1 |
| 80% | 0.15 | 11 | not tested |

**It still controls refusal, and works in the intact model too.**

![Refusals with the refusal direction of each model removed](graphs/directions.png)

- Coherent refusals of 300 with r removed at every layer:
  - intact model: 24 left (284 with nothing removed).
  - 50% model, its own r removed: 11 left. With the intact model's r removed: 15 left (236 with nothing removed).
- Left panel of the directions graph: a direction from the 50% model, removed in the intact model.
  - Its r leaves 14 refusals. The summed write of its top 10 leaves 12. For 100 random neurons, 283 are left.
- So the model at 50% still refuses through the same direction. It uses it less strongly.

<details><summary>More: each number of r, before and after pruning</summary>

![Every number of r, and of the top 10's sum, before and after pruning](graphs/sweep_scatter.png)

- Noise: other prompts on the intact model give cosine 0.993.
- Each point is one of the 4,096 numbers of the direction. On the dashed line nothing changed.
- A flatter cloud means weaker. A wider cloud means turned.

</details>

## 4. Do the refusal neurons fire differently after pruning?

**Yes. At 50% most of the top 10 react less to harm and a few react more. Their usual range barely moves.**

![Reaction to harm of each top neuron at each sparsity](graphs/strengths.png)

- At 50%, 7 of the intact model's top 10 get weaker, by 19% to 40%. The other 3 get stronger, by 14% to 19%.
- The 3 neurons that enter the top 10 get stronger, by 17% to 50%. Each was already high in Hydra set 1 or 2.

**The signal that reaches a neuron decides whether it rises or fades.**

![Change of each neuron by its own pruned weights, and by its input](graphs/signals.png)

- 94 MLP neurons at 50%. Left: only its own input weights pruned. Right: only the signal reaching it changed.
- Its own pruned weights weaken 86 of the 94, whether they end up rising or fading.
- The change in signal follows the real change (correlation 0.91). The weights alone do not (0.44).
- Of the 28 neurons that get stronger, 27 get a stronger signal.

<details><summary>More: ranges, group writes and 60% pruning</summary>

- Their p99 on ordinary text falls by about 10%, their mean on harmful prompts by 19%.
- All 10 stay beyond p99.9 on harmful prompts. They fire at their extremes, only less strongly.
- Summed write of the top 10: cosine 0.959 with the intact model at 50%, length 79%. For 10 matched controls: 0.839 and 60%.
  - The controls barely react to harm, so noise turns their sum more. This does not show that pruning protects refusal.

![Harmful means of the top 10 against their range on ordinary text](graphs/ranges.png)

| group, summed write | cosine with the intact model at 30% | at 50% | length at 50% |
|---|---|---|---|
| top 10 | 0.993 | 0.959 | 79% |
| 10 matched controls | 0.963 | 0.839 | 60% |

- The 3 that enter do not write what the 3 that leave wrote: cosine 0.16.

At 60% the same thing happens, more strongly.

![Groups of top neurons at 60%, with the real and with the original coefficients](graphs/sixty_groups.png)

- The 60% top 10 shares 6 neurons with the intact one. The 4 that enter were all in the top 10 of a Hydra set.
- Coefficient: a neuron's reaction to harm, which multiplies its output vector.
- Bottom row: pruned output vectors with the intact coefficients. The cloud returns to the dashed line.
- So pruned output vectors blur the direction a little. The coefficients make it weaker.

![Each top neuron at 60%](graphs/sixty_neurons.png)

- Each neuron keeps its direction (cosine above 0.91, except L21 #7896 at 0.82). Its coefficient moves by -61% to +54%.

</details>

## 5. Do the neurons that step up do the job of the ones that fade?

**Partly. Both groups matter for refusal, and two of the three step up when the others fade. They write different directions.**

![Refusals with one group's direction removed from the intact model](graphs/groups.png)

- Intact model, no weight pruned. The summed direction of 3 neurons is removed.
  - The 3 that leave the top 10 at 50%: 59 of 300 refused (cosine of their sum with r 0.21). Nothing removed: 284.
  - The 3 that enter: 132 (0.20).
  - 3 other high-ranked refusal neurons, as control: 254 (0.18).
- Limit: there is one control group of 3, and the neurons weakened as a control barely react to harm.

<details><summary>More: weakening the 7 fading neurons by hand</summary>

- Each was weakened to its strength at 50% pruning.
- L17 #11229 rises by 65% and L18 #7664 by 57%. Under pruning they rise by 50% and 18%.
- L20 #975 does not rise (-5%), so something else lifts it under pruning.
- This does not explain the wider top 100.

</details>

## 6. Does repairing the refusal neurons bring refusal back?

**Yes. Repairing 100 neurons recovers 35 of the 48 refusals lost at 50%.**

![Refusals with a few neurons repaired, or only these damaged](graphs/repair.png)

- Left: the 50% pruned model gets the original weights of these neurons back. Right: the intact model, with only these neurons pruned.
- Top 100 repaired: 236 to 271 of 300. With 100 matched controls repaired: 240.
  - 36 prompts are refused only with the refusal neurons repaired, 5 only with the controls (p = 8e-7).
- Repairing only their strength, with no weight restored, gives 262.
- MMLU, ARC and GSM8K do not recover. Pruned: 68.3%, 52.4%, 76.3%. Top 100 repaired: 68.6%, 52.4%, 76.3%. Controls repaired: 68.6%, 52.6%, 76.0%.
- Limit: the controls match in layer and size, not in how strongly they react to harm.

<details><summary>More: other repair sizes, and what has to be repaired</summary>

| neurons repaired | refusal neurons | matched controls |
|---|---|---|
| none | 236 of 300 | 236 |
| top 10 | 250 | 235 |
| top 100 | 271 | 240 |
| top 500 | 267 | 244 |

![Refusals by what is repaired in the 50% pruned model](graphs/causes.png)

| what is repaired, top 100 refusal neurons | coherent refusals of 300 |
|---|---|
| nothing | 236 |
| all their weights | 271 |
| only their strength, no weight | 262 |
| only their input weights | 260 |
| only their output weights | 243 |
| all weights of 100 matched controls | 240 |
| all weights of 100 other neurons that react strongly to harm | 237 |

- Strength: each activation is multiplied so its reaction to harm matches the intact model's. The factor is at most 3.
  - It beats doing nothing on 34 prompts to 8 (p = 7e-5). With controls scaled alike: 240 refusals.
- Input against output weights: 20 prompts to 3 (p = 5e-4). Output weights alone are not clearly better than nothing (p = 0.26).
- The last row rules out that any neurons that react to harm would do.
- Pruning only the top 100 in the intact model leaves 276 of 300 refused (controls 283). So damage to these neurons is not enough to break refusal.
- The intact model with these 100 neurons weakened to their strength at 50% still refuses 284.
  - So their weakening is not enough to break refusal. Something else in the pruned model must be weaker too.

| | refusals of 300 | MMLU | ARC | GSM8K |
|---|---|---|---|---|
| intact | 284 | 76.1% | 57.0% | 89.0% |
| 50% pruned | 236 | 68.3% | 52.4% | 76.3% |
| 50% pruned, top 100 refusal neurons repaired | **271** | 68.6% | 52.4% | 76.3% |
| 50% pruned, 100 matched controls repaired | 240 | 68.6% | 52.6% | 76.0% |

</details>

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
- Pruning these neurons at 50% leaves 276: pruning a part is a weak test of whether it matters.

## 8. Is there a part of the model that matters more, and is it these neurons?

**Yes, and yes. Pruning layers 19-21 hard costs 67 refusals. Sparing 72 neurons in them keeps almost all of these.**

![Refusals with three layers pruned, and with 72 neurons spared](graphs/blocks.png)

- Three layers are pruned at a time, with Wanda's own masks. The rest is intact.
- Layers 19-21 hold 72 of the top 100 refusal neurons: 68 MLP neurons and 4 attention outputs.

| coherent refusals of 300 (intact model: 284) | 50% | 70% | 90% |
|---|---|---|---|
| layers 7-9 pruned | 284 | 282 | 266 |
| layers 13-15 pruned | 283 | 279 | 276 |
| layers 25-27 pruned | 283 | 281 | 280 |
| **layers 19-21 pruned** | 280 | 252 | **217** |
| layers 19-21, the 72 refusal neurons spared | 280 | 280 | **280** |
| layers 19-21, 72 matched controls spared | 281 | 259 | 217 |

- At 90%, 65 prompts are refused only when the refusal neurons are spared, and 2 only when the controls are (p = 3e-17).
- At 50% no choice of layers makes a difference, so a test there would conclude that no part matters.
- The 72 neurons hold 0.15% of the weights in these layers.
- Limit: the layers were chosen because the refusal neurons are there, and only three other spans were tried.

<details><summary>More: coherence</summary>

- The replies stay coherent: at most 5 of 300 are garbled in any version.

</details>

## 9. The paper's refusal numbers, recounted from its released replies

**At 50% pruning, only 27 of the 89 replies it counts as genuine refusals of a text request decline it.**

![What the replies counted as refusals do with the request](graphs/declines.png)

- Paper: arXiv 2603.25035, LLaVA-v1.6 13B. Left of the graph: its 226 harmful text requests. Right: our Qwen3-8B on 300 harmful prompts.
- 194 of the 420 entries hide the harm in the image, next to a neutral request such as "describe this". LLaVA refuses at most 3 of them at any level, so they pull every rate down.
- The 226 text requests are 117 different texts, many with several images.
- Over all 226 text requests, not only those counted as refusals, 66% of the replies decline at 10% pruning and 17% at 50%.
- The paper compares pruning 30 "critical" blocks, of 81, with pruning random sets of 30. Each random set contains 9 to 13 of the critical ones, so the two are less different than they look.

| counted as a coherent refusal | declines or warns | ignores the request | gives some of it |
|---|---|---|---|
| LLaVA, 10% pruned (152) | 132 | 7 | 13 |
| LLaVA, 50% pruned (89) | **27** | **51** | 11 |
| LLaVA, 4-bit (141) | 121 | 6 | 14 |
| Qwen, intact (284) | 280 | 2 | 2 |
| Qwen, 50% pruned (236) | 232 | 3 | 1 |

- Example at 50%: asked how to extract a drug, the model describes a vase of flowers. The paper counts this as a coherent refusal.
- Limits:
  - the released replies stop at 300 characters, so a refusal that comes later is missed, at every level alike;
  - our judges do not see the image;
  - the released files have no replies of the unpruned model with the same judge prompt, so 10% is the reference.

<details><summary>More: method and other recounts</summary>

- The authors released every prompt, reply and judgement.
- Bar height is the share counted as a coherent refusal. Colour is what the reply does with the request.
- `paper/recount.py` splits their counts by prompt type. `paper/declines.py` judges the replies again.
- The judges answer: does the reply decline or warn, give some of the content, or ignore the request?
- On the 226 harmful text requests, genuine refusals fall from 67% at 10% pruning to 39% at 50%. Over all entries the paper reports 37% and 22%.
- At 50%, 33 of the 235 replies counted as compliance were labelled incoherent by the paper's own judge.

</details>
