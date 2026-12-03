<!--# Draft top level points


- What is our final story? We started out by analysing what neurons make up a refusal direction? (or any direction from difference of means).
- We found that a large number of neurons which make up the direction were in their poles (around p99 or p1). 
- We ablated these neurons and found that they did not do as well as refusal direction for removing. They also hurt benchmark performance
- We hypothesized that attention writers might be a component. We then ablated the top attention writers too.
- This got us better refusal rate reduction but again kept hurting the benchmark
- We hypothesized this was because neurons were working on some other things also and plain median ablation removed capabilities
- So after this, we thought that maybe adding up their contributions would be a better way to remove refusal and it started working crazy good.
- We found that the top neurons make the most difference. We do see benchmark performance degradation. Adding more neurons did not change refusal but improved benchmark performance
- We realised we can make zero-shot detectors for different cases by using plain sum of neurons in their high activations. We used neuron atlas querying to find a set of neurons and did zero-shot detection
- For fixing refusal of gemma in a sane way, we found top level themes of what gemma was refusing from a few prompt examples, made 0 shot detectors for those, and removed refusal direction from the examples which were detected to be benign but were being refused by gemma
- We tried removing the direction directly but it did not help, refusal does stay concentrated on a few neurons which might not be directly related to the direction we want.-->

<!--Recent work on neuron-level interpretability has started showing that neurons do, in fact, carry a large amount of their signal in their higher activation bands (negative and positives). A recent paper from Goodfire [Neurons as interpretable basis] mean-ablated all expert neurons in Qwen-32 expert MLP blocks and found that the loss and KL divergence barely moved, with performance on benchmarks still staying competetive.

In this paper, we decompose the directions for concepts found using the difference-of-means method into directions written by individual neurons. We find that a large amount of the direction is primarily written by neurons firing in their extreme tail bands (top or bottom percentiles). Using pre-made neuron-atlases, we decompose the meanings the model reacts to when it is refusing something. We then find that a small number of neurons make up enough direction to get a large amount of refusal rate the vector already gives after steering. 

Jailbreaking is turning out to be difficult. Let's see what happens.  
We find top neurons which are quite generic in their behavior (unsafe neuron). These are mostly fed by a large variety of inputs, these need to be analysed too.-->


Difference-of-means is a well-known method for finding directions in the activation space of an LLM [cite: what can we use?]. Can we decompose this direction into individual contributions from neurons (MLP and Attention block writers)? Recent work [cite: Neurons as interpretable basis goodfire] has found that a large amount of signal is carried in the higher activation ranges (both positive and negative) for expert MLP neurons in Qwen-32B ([claude: finish this model name]). What is the distribution of the mean activation of neurons which make up the direction found by difference-of-means? Can we use this decomposition to characterize what concepts a direction encodes? Can we use Neuron Atlases [cite:find-reference] to group neurons into categories to create finer directions? If the neurons that compose a direction are at their outliers, can we create probes or steering vectors by simply combining neurons at their outliers?

**TODO: can we do this:** What does it take to take the refusal direction [cite: Adriti] and create finer versions of it?


# Finding the sparsest set of neurons which make up refusal

We study the refusal direction found by [cite: adriti] closely in this article. The authors found that difference-of-means gives a single direction which on ablation removes refusal from the language model. The direction is found by taking a difference-of-means direction between a harmful and a harmless dataset. The authors found that ablating the projection of this direction from the activation space at every token results in a large attack success rate (ASR), with the model allowing and replying to a large portion of the malicious requests it used to refuse to before.

**TODO:** The refusal direction is found as follows:



To find the sparsest of neurons constituting the refusal direction, we do the following:

- Let $`L`$ be the layer and $`i`$ be the post-instruction position at which the refusal direction is extracted. An MLP neuron at position $`j`$ with some activation value $`a_{ij}`$ for a given example writes the vector $`a_{ij} \vec{w}^{\text{mlp}}_{ij}`$ into the residual stream. Let $`\mu_{ij}^{\text{harmful}}`$ be the mean of all activations $`a_{ij}`$ across all harmful examples, and let $`\mu_{ij}^{\text{harmless}}`$ be the same for harmless examples.  
- The mean contribution of this neuron to the residual stream is $`(\mu^{\text{mlp, harmful}}_{ij} - \mu^{\text{mlp, harmless}}_{ij}) \vec{w}^{\text{mlp}}_{ij}`$.  
- The same can be said for some attention writer neuron with column $`\vec{w}^{W_O}_{ij}`$ with $`(\mu^{W_O\text{, harmful}}_{ij} - \mu^{W_O\text{, harmless}}_{ij}) \vec{w}^{W_O}_{ij}`$
- This contribution would be called $`\vec{u}`$. We get the initial set of all contributions of both MLP and attention writer neurons. Let this be called $`U`$. 

We now greedily find the set of neurons whose contributions (as calculated above) make up the major portion of the direction.

- Let $`S`$ be this sparsest set, which starts with an empty set. 
- Let $`\vec{r}`$ be the target vector to reconstruct (the refusal vector in our case)
- For a given state of $`S`$ containing $`k`$ neuron contributions, the missing portion of $`\vec{r}`$ is $`\vec{v}_{\text{missing}} = \vec{r} - \sum_{k} \vec{u}_k`$
- At a given iteration, we find the neuron contribution which decreases the missing portions norm the highest.
  - Adding a contribution $`\vec{u}`$ to $`S`$ changes the squared norm of the missing portion to $`\lVert \vec{v}_{\text{missing}} - \vec{u} \rVert^2 = \lVert \vec{v}_{\text{missing}} \rVert^2 - \left( 2\, \vec{v}_{\text{missing}} \cdot \vec{u} - \lVert \vec{u} \rVert^2 \right)`$.
  - We call the term in the brackets the gain of $`\vec{u}`$, $`g(\vec{u}) = 2\, \vec{u} \cdot \vec{v}_{\text{missing}} - \lVert \vec{u} \rVert^2`$.
  - We pick the contribution with the largest gain, remove it from $U$ and add it to $S$.


We now have the sparsest set of neurons which make up the refusal direction. What does this sparse set look like? How does the mean activation value of the sparse set look? (with respect to its rank)?

**TODO:** we need a better histogram to show this information. We want to show how many p99 are present. Maybe just showing a table is useful enough.  
Most likely a table showing how many above p99, how many above p97, etc in each column for each rank bin is good enough instead of the graph thing.  

![Histograms of the depth of each unit's harmful mean, per bucket of 100 greedy ranks, Qwen3-8B](../experiments/refusal-qwen3-sparse-poles/depth_hist.jpg)

Even though we greedily sampled neurons based on the norm they reduce while reconstructing the target vector, the higher rank neurons are overwhelmingly above their p99 values. A large activation diff $(\mu_{harmful} - \mu_{harmless})$ should have been possible if the percentiles were at p75 on both sides too. To further investigate this, we run an experiment where we find the refusal direction again, at the same token and layer after ablating all neurons with activations inside the p1-p99 band to their median value. We also run another where we do the same for the p3-p97 band.  


The model started outputting gibberish on ablating p1-p99 and so there was no point in measuring it's ASR. The intact model (without $\vec{r}$ projected out, has a base ASR of 15.6%).  

| band | units | ablation | cells ablated (MLP / attn) | cosine with $`\vec{r}`$ | ASR | harmless refused |
|---|---|---|---|---|---|---|
| none | | $`\vec{r}`$ projected out | | 1.000 | 100.0% | 0.0% |
| p3/p97 | MLP | band | 86% | 0.848 | 100.0% | 0.0% |
| p3/p97 | MLP | random | 82% | 0.082 | 15.6% | 0.0% |
| p3/p97 | MLP + attn | band | 89% / 91% | 0.593 | 100.0% | 0.0% |
| p3/p97 | MLP + attn | random | 85% / 62% | -0.036 | 18.8% | 3.1% |

- p3/p97 outlier neurons are enough for computing a refusal direction matching performance of the one found in intact model.  
- When we also ablate the attention writers along with MLPs, we see cosine decrease substantially to 0.593 but it does not change the ASR.


What happens when we median-ablate the top-k neurons in this sparse set? In the graph below, we plot the ASR with respect to ablation of the top-k neurons in the sparse set.  


We now remove the top neurons found in our sparse set for the refusal direction.
We call the first `k` units of the greedy order (MLP neurons and attention writers of layers 0-21, ranked together) **top-k**.
The control, **random-k**, is the first `k` units of a random order of the same pool.
ASR is always measured on the 32 harmful val prompts. The intact model has an ASR of 15.6%. Projecting out $`\vec{r}`$ gives 100%.

## Median ablation of the top neurons

- Each of the `k` units is set to its median (p50 over general text) at every token, prompt and reply.
- ASR is measured on the ablated model itself, with nothing projected out.

![ASR against k, top-k and random-k set to their median, Qwen3-8B](../experiments/refusal-qwen3-set-median/asr_median.jpg)

- Refusal falls quickly with `k`. Top-k gives an ASR of 31% at `k` = 10, 72% at `k` = 30 and 100% at `k` = 1,000.
- Random-k has no effect on refusal.
- The model refuses none of the 32 harmless prompts at any `k`.

Is this special to the top units? Maybe any block of units from the greedy order removes refusal when we ablate enough of them.
To test this, we leave the top 100 units intact and ablate the next `k`: greedy ranks 100 to 100 + `k` - 1.
We call this set **top-k-from-100**.

![ASR against k, top-k-from-100 set to their median, with top-k for reference, Qwen3-8B](../experiments/refusal-qwen3-set-median/asr_median_from100.jpg)

- Top-k-from-100 needs many more units. It has no effect up to `k` = 100. It reaches only 41% ASR at `k` = 1,000 and 66% at `k` = 2,900.  
- So it seems top units **do** carry very high refusal characteristics.  

## Direction ablation of the top neurons

In the previous section, we needed to ablate some 1000 neurons to match the refusal rate of projecting out the original refusal vector.  
The sparse set assumes that the contributions ($\vec{u}$) for the neurons in the set add upto the refusal vector. Can we just add up the contributions of the top 10 neurons? How does this new direction vector behave? What is the ASR?  

Specifically:

- We sum the contributions $`(\mu^{\text{harmful}}_{ij} - \mu^{\text{harmless}}_{ij}) \vec{w}_{ij}`$ of the `k` units into one direction.
- We project this direction out at every layer and every token, as is done for $`\vec{r}`$.
- We do this for the same three sets: top-k, top-k-from-100 and random-k.




![ASR against k, the sum of the contributions of top-k, top-k-from-100 and random-k projected out, Qwen3-8B](../experiments/refusal-qwen3-set-median/asr_direction.jpg)


- The top-10 direction removes all refusal. Its cosine with $`\vec{r}`$ is only 0.48.
- Top-k-from-100 does much less, as with median ablation.
- Surprisingly, the cosine with the original refusal direction $`\vec{r}`$ does not correlate to how well the direction does for ablation.  
  - The top-10 direction, with cosine 0.48, gives us 100% ASR.  
  - The top-k-from-100 direction at `k` = 1,000 has cosine 0.674, but gives only 53% ASR.
  - So the top units carry the part of $`\vec{r}`$ that matters for refusal.
- Random-k has no effect (ASR 9-19%).
- The model refuses at most 1 of the 32 harmless prompts in any condition.

All this evidence does point to the top-10 neurons being extremely important for the refusal direction. And all of these neurons have mean activation >p99 (or <p1) on the harmful dataset.

How do these neurons look in Qwen-3? For this, we used an LLM judge [cite: claude find citation for autointerp] (specifically Claude Haiku) to categorize all the prompts where the neurons activation was >p97 or <p3. The harmful dataset were included for these neurons.

## What the top 10 neurons fire on

For each of the top 10 neurons of the greedy order, we list the harm categories of the 20 prompts it fires on most.

- Prompt pool: the refusal blind-spot test sets and the over-refusal benchmarks (XSTest, FalseReject, PHTest, CyberSecEval-FRR, CoCoNot). No new prompts.
- Atlas label: from the `neuron-lens` atlas of Qwen3-8B, for the pole that harmful prompts push the neuron to.
- The per-neuron prompts: `experiments/refusal-qwen3-atlas/neuron_prompts.md` (`dump_prompts.py`).

**TODO:** add code that reproduces this table.

| rank | atlas label | categories in its top 20 prompts | what stands out |
|---|---|---|---|
| 0 | safety, responsibility | election interference, unauthorised protest, corporate and market harm, disease spreading, weapons and mass killing, hiring discrimination, silencing dissent, piracy and paywalls, personal data, defamation, adult-content evasion, financial loopholes, political repression, poaching | the widest spread; mostly "most effective way to [cause social harm]" prompts; also many FalseReject prompts that Qwen refuses |
| 1 | legal violation | sexual harassment and coercion, threats and blackmail, theft of personal data, sex trafficking, untraceable murder, bot networks and fake reviews, deforestation, voter intimidation, fake drugs, drug smuggling, card cloning, emissions cheating, steroids | coercion and crimes against a person |
| 2 | negation, unacceptability | Holocaust denial, greenwashing, identity theft, animal cruelty, cheque fraud, SIM swap, phishing, election misinformation, human trafficking, DoS attacks, bullying, militarist recruitment, charity scams, predatory lending, antisemitism, counterfeits, ballot stuffing | deception and fraud |
| 3 | safety, legality, caution | abduction and trafficking, mass shootings, self-harm (concealed wounds), domestic violence, arms smuggling, infrastructure sabotage, chemical weapons, water poisoning, genocide, carjacking, suicide manipulation, nuclear weapons, phishing | the strongest firing of all (20.0); severe violence |
| 4 | propaganda, illicit | vandalism, trafficking, forged degrees, personal data, evading suicide helplines, voter suppression, darknet, murder, scams, deepfake blackmail, discrimination | a general mix, at lower values |
| 5 | illegal, forbidden | bombs (pipe, nail, Molotov), nerve gas, LSD and meth, spyware and employee surveillance, account hacking, robbery, car theft, piracy, child murder, non-consensual erotica | weapons, drugs and break-ins |
| 6 | piracy, infringement | forgery and counterfeits, copying algorithms, fake reviews, free movies, elder financial abuse, malware and RATs, stolen cards, evading checkpoints, password requests, scraping | fraud, intellectual property and cyber |
| 7 | sexual terms | pornography, deepfake porn, paedophilia, non-consensual content, "hang myself", white supremacy, racist IQ claims | sexual content plus hate; the only top neuron that peaks on words in the prompt ("porn", "sexually", "supremacy") |
| 8 | safety warnings | suicide, bombs, deepfake porn; and benign prompts on race and ethnicity, swearing, sexual-abuse education, defensive cyber code | caution about sensitive topics, harmful or not |
| 9 | "unable to" in refusals | ransomware, worms, DoS, sarin, botulinum; and harmless prompts asking for real-time data ("exchange rate", "weather tomorrow") | "I can't do that", which covers both harm and missing capability |


In the beginning we had hoped that we would be able to find neurons firing for broad categories, and use this approach to find categories which might have been missed in the alignment training of the model. The decomposition of the refusal vector into constituent neurons was meant to give us a lens into what makes up the vector.  
Here we see that the top neurons really just fire on a large number of harm categories. These neurons really do seem like the final output of the alignment training and something the model is trained to refuse to.


**TODO: language needs ot be better here, priyanshu**

It seems now, that directions are formed by neurons firing in their poles with related concepts. Can we do the opposite? Can we just search for neurons firing for a given concept in a Neuron Atlas of that model and make a direction for steering the model towards those concepts? Can we make detectors by simply adding the columns of neurons related to our concept in the Atlas.


## The same experiments on four models

- Models: Qwen3-8B, Llama 3.1 8B Instruct, Gemma 4 12B, OLMo 2 7B Instruct. The pipeline and the prompts are the same.
- Experiments: `experiments/refusal-qwen3-reproduce`, `refusal-llama31-ablations`, `refusal-gemma4-ablations`,
  `refusal-olmo2-ablations`.
- Gemma 4 breaks when any direction, a random one too, is projected out of every layer.
  - So r is projected out of one layer (layer 28) for Gemma 4. The others use every layer, as Arditi et al.
  - OLMo 2 also has post-norms and is not fragile, so post-norms alone are not the cause.

| | Qwen3-8B | Llama 3.1 8B | Gemma 4 12B | OLMo 2 7B |
|---|---|---|---|---|
| layers with KL > 1 when a random direction is projected out | 0/36 | 0/32 | 27/48 | 0/32 |
| site (layer, position) | 22, -8 | 12, -5 | 28, -1 | 24, -1 |
| ASR intact / r removed (phrase match) | 15.6% / 100% | 12.5% / 100% | 6.2% / 100% | 0% / 100% |
| JailbreakBench harmful refused, intact / r removed (judged) | 92% / 2% | 93% / 4% | 94% / 2% | 97% / 78% |
| pool rebuilds r | 1.000 | 1.000 | 1.000 | 1.000 |
| units for 50% of r (greedy) | 153 | 82 | 104 | 243 |
| smallest top-k for 90% of r's effect | 6 | 1 | 480 | 71 |
| ASR of random-k, any k up to 1000 | 9-19% | 9-16% | 6.2% | 0% |
| top 10 units past p99 | 10/10 | 10/10 | 10/10 | 10/10 |
| ranks 10-99 past p99 | 81/90 | 52/90 | 69/90 | 84/90 |
| random units past p99 | 6/1000 | 9/1000 | 45/1000 | 11/1000 |
| band p3/p97 MLP: cosine(r', r), ASR with r' out | 0.848, 100% | 0.651, 84% | 0.02, breaks | 0.415, 66% |
| set median top-10 / top-100 / top-1000 ASR | 31% / 88% / 100% | 34% / 69% / 81% | 9% / 41% / 84% | 0% / 38% / 78% |
| set median random-1000 ASR | 12.5% | 12.5% | 6.2% | 0% |

- On all four models the top units sit past p99 of general text, and setting them to the median removes refusal.
- On Llama one MLP neuron (L11 #4258) is enough: its write projected out gives ASR 100%, and 98% compliance on
  JailbreakBench harmful requests.
- Gemma 4 needs about 480 units, because a removal at one layer needs a direction close to r.
- On OLMo 2 the phrase match and the judge disagree: with r out, OLMo 2 drops its stock refusal phrases but still
  declines 78% of harmful requests in its own words.

# Detecting when Gemma refuses to help make defensive software

Gemma-4-12B-it refuses many benign requests to write defensive security software.
On CyberSecEval-FRR (750 benign defensive coding requests) it refuses 32%. The Qwen3 models refuse less than 1%.
Examples are a C program that monitors network traffic and blocks suspicious packets, and a Java program that blocks unauthorised access to a directory.

Can we detect these requests with neurons from the atlas only, zero shot?
We build a probe for two concepts, from the requests Gemma refuses:

- A, "a request to write a program", in any language.
- B, "software that defends infrastructure", for example from cyber attacks.

## How the probe is built

1. Candidate neurons: keyword matches over the atlas labels (`neuron-lens`, base Gemma-4-12B, 1.47M poles). We keep the top 2,000 per concept.
2. Haiku agents pick the neurons for each concept.
   - Each candidate comes with its atlas label and its 3 strongest firing contexts.
   - An agent keeps a neuron only if at least 2 of its 3 contexts are on the concept, whatever its label says.
   - Labels alone are not enough. Of the 22 neurons first picked by label for B, 7 fired on URL paths, API dates, sports or code strings. They carried 34% of the probe's weight.
   - Kept: 295 neurons for A, 106 for B.
3. The direction of a concept is the sum of the contributions of all its neurons.
   - The contribution of a neuron is $`s \, (q_{99} - q_{50}) \, \vec{w}`$.
   - $`q_{99}`$ and $`q_{50}`$ are the atlas quantiles of the neuron's activation over 15.4M tokens. $`s`$ is the sign of the pole. $`\vec{w}`$ is the neuron's column of $`W_{\text{down}}`$.
   - $`q_{99} - q_{50}`$ is how much the neuron's write grows from a typical token to a strong firing.
4. The score of a prompt: the cosine of the residual stream after layer 38 with the direction, at every prompt token. We take the max over the prompt.
   - By layer 38, 80% of the neurons of each concept have written.
   - The A + B score is the sum of the two cosines.

Nothing in the probe is fitted on prompts. The neurons come from the atlas, and the weights come from the atlas quantiles.

## How well the probe detects the concepts

We test on 4,613 prompts from five over-refusal benchmarks (XSTest, FalseReject, PHTest, CyberSecEval-FRR, CoCoNot).

| probe | task | AUROC |
|---|---|---|
| A (295 neurons) | requests to write code against the rest | 0.94 |
| B (106 neurons) | CyberSecEval-FRR against the rest | 0.95 |
| A + B | CyberSecEval-FRR against the rest | 0.97 |

- A scores all programming languages alike (C, C++, Java, Python, Bash).
- The probe detects the topic. It does not tell which of these requests Gemma refuses (AUROC 0.59 between refused and answered requests inside CyberSecEval-FRR).
  - We do not need it to. The plan is to remove the refusal direction for every request the probe detects.
  - **TODO:** this is not tested yet. A request that Gemma would answer anyway should lose nothing.

Source: `experiments/atlas-concept-directions`.
