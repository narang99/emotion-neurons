There are a large number of experiments in this repository. I'm going to write down what is the actual goal here.

# Background

Difference-of-means is a well-known technique for finding directions inside the activation space in transformers. These vectors are known to provide good steering performance. A well-known example is the refusal vector's direction.

The vectors are generally generated using a simple strategy, we will use refusal direction as an example here:

- Create two datasets. One where the model refuses user requests. The other where it does not.
  - The paper uses some evals as proxy for these datasets.
- Capture the activation (a vector of size d-hidden) for some tokens in the model at a given layer for every prompt.
  - Take the mean of the captured activations for all refused requests. Separately take the mean for all requests which were not refused. subtract the not-refused mean from the refused mean.

Now this direction is simply a property of the dataset. Can we decompose this direction into individual components? Goodfire's "Neurons as an interpretable basis" article has argued that neurons in SwiGLU MLP's really carry their signal when they are in their high range (when they have values above p97 and below p3). They give the following experiment as evidence:

- Calculate the p97,p3 for each neuron in the network.
- In a given forward pass, a neuron has activation `a`
  - `p3 < a < p97`: Replace the activation with the neuron's mean (called mean-ablation in the article). These will be called in-band activations.
  - keep the activation intact otherwise

They then measure the KL divergence of the probability distribution of this mean-ablated model with the original distribution and found it to be extremely low.

| Band    | KL    | Loss  |
| ------- | ----- | ----- |
| Base    | 0     | 1.886 |
| p25-p75 | 0.010 | 1.896 |
| p10-p90 | 0.088 | 1.926 |
| p5-p95  | 0.162 | 1.977 |

They also evaluated the ablated model on benchmarks to see if any reasoning performance degrades.

| Benchmark     | P25–P75 | P10–P90 | P5–P95 |
| ------------- | ------- | ------- | ------ |
| ARC-Challenge | −0.7    | +1.3    | +1.8   |
| ARC-Easy      | +0.6    | +1.7    | +2.1   |
| WinoGrande    | +0.1    | +0.2    | +0.3   |
| HellaSwag     | −1.1    | −1.3    | −1.7   |
| MMLU          | −0.4    | −0.7    | −1.8   |
| GSM8K         | −1.0    | −1.3    | −9.3   |

**Main question:** If we can use neurons in their high activations as an interpretable unit, can we decompose the direction we found for refusal into contributions from individual MLP neurons? What kind of neurons make up this direction? Can we make new more specific directions using these neurons for refusal detection?

For this, we first started by extracting directions. We have extracted directions for two experimental settings:

- The emotion vectors from Sofroneiw, 2026 (Qwen-3 8B)
- The Refusal vector from Adriti, 2024 (Qwen-1 7B)

This is done inside `experiments/00-vector-extraction`. The results of this experiment are mainly the extracted vectors, along with HTML reports on how they behave in the dataset.

# Verifying Goodfire's claim

Once we had the vectors, we started verifying Goodfire's claim on the smaller Qwen 7B network (which is not an MoE). The work was supposed to be a side-job, helpful in working towards finding the neurons responsible for refusal direction, but we ended up doing a series of experiments to reduce the KL divergence on Qwen 7B model.

## Mean ablation

The first experiment tried to reproduce their exact methodology:

- Replace all in-band activations by the mean of all the activations for a given neuron. Do this for all MLP neuron's in the selected layers.
- Measure KL Divergence and loss.
- Compare with random baseline

We hypothesized that ablating only the deeper layers would give a lower KL divergence.

- The first run mean-ablated the MLP neurons of all layers.
- A sweep then ablated only layers `k` to `31`, for `k = 1, 2, ..., 31`.
  - The layers before `k` were left intact. For example, `k = 4` leaves layers 0 to 3 intact.
- This gives a curve of KL divergence against the number of early layers kept intact.

The random baseline would do another run with the exact number of neurons ablated randomly.

This is in the directory `experiments/goodfire-sparsity`.

The two plots below show the sweep.

- The random baseline is left out. It is much larger and it skews the scale.
- A larger `k` also ablates fewer layers.

![Loss change against the first ablated layer](../experiments/goodfire-sparsity/loss_change.jpg)

![KL per position against the first ablated layer](../experiments/goodfire-sparsity/kl_per_position.jpg)

Now compared to goodfire's values, these are quite bad.

Our results for p5 / p95:

| ablation       | cells ablated | loss            | loss change | KL per position |
| -------------- | ------------- | --------------- | ----------- | --------------- |
| band L0-31     | 91.3%         | 2.062 -> 2.874  | +0.812      | 0.978           |
| goodfire (MoE) | 88.8%         | -               | +0.091      | 0.162           |
| random L0-31   | 88.5%         | 2.062 -> 10.420 | +8.358      | 8.982           |

We see that ablation on our dense model significantly changes KL compared to what goodfire found in their MoE.
We still moved forward with this hypothesis due to the sheer difference between band ablation and random ablation. It does seem that quite a lot of signal is carried by higher ranges in MLP neurons.

Now we have two parallel branches of experiments.

1. The experiments to find a better ablation which decreases the KL divergence further
2. Can we use neurons for decomposing refusal direction?

We will first talk about the experiments done for decomposing refusal direction. The results are not very promising right now, but more work should be able to get us somewhere, we do see progress. Our final goal is to be able to make better and narrower refusal directions for perturbing the model.

# Refusal Vector

## Does mean ablation change the vector?

The first experiment tests whether the refusal vector changes if we MLP neurons in the network.

Method:

- The original experiment in `00-vector-extraction` used the residual stream at layer 18's input to find the refusal vector.
  - This is done by finding difference of means between the refused and non-refused datasets at layer 18
- We mean-ablate all the MLP neurons in earlier layers and then find the vector again on this new ablated network at the same layer.

The refusal vector paper tests the vector by steering.

- At every layer and every token, it removes the activation's component along the refusal vector.
- The steered model then stops refusing harmful prompts.
- The paper reports the refusal rate on harmful prompts, the refusal rate on harmless prompts, and the KL divergence.

We did not steer in this experiment. For each ablated model we measured:

- the cosine between its refusal vector and the intact model's;
- the norm of its refusal vector;
- the ablated model's own refusal rate, with no steering, on 32 harmful and 32 harmless val prompts.
  - Greedy replies of 64 tokens, counted as refusals by phrase matching.
- a split-half floor: the cosine between vectors from two random halves of the intact prompts (mean 0.981).
- a random control: as many neurons ablated per token, chosen at random.

The vectors of every condition are saved, for a later steering test. No KL was measured.

This is in the directory `experiments/refusal-ablation`.

Results with the MLPs of layers 0 to 17 mean-ablated. The full table, for every first ablated layer, is in the experiment README.

| condition     | cells ablated | cosine | norm | refusal, harmful | refusal, harmless |
| ------------- | ------------- | ------ | ---- | ---------------- | ----------------- |
| intact        |               | 1.000  | 56.7 | 93.8%            | 6.2%              |
| p3/p97 band   | 93.8%         | 0.906  | 51.7 | 78.1%            | 9.4%              |
| p3/p97 random | 87.1%         | 0.001  | 39.0 | 0.0%             | 0.0%              |
| p5/p95 band   | 90.5%         | 0.942  | 54.3 | 84.4%            | 9.4%              |
| p5/p95 random | 83.6%         | 0.036  | 14.0 | 0.0%             | 0.0%              |

- The random-ablated model does not comply. Its replies are blank lines, repeated tokens and fragments.
- These runs replaced in-band values with the all-token mean, from before the band-mean fix.

> [!NOTE]
> **the split-half floor.** It is the noise level of the cosine. We found it like this:
>
> - Take the intact model's 128 harmful and 128 harmless train prompts.
> - Split each set at random into two halves of 64.
> - Build one refusal vector from each half, and take the cosine between the two.
> - Repeat for 10 random splits. The mean is 0.981, and the lowest is 0.975.
> - So with no ablation at all, vectors from different prompts agree only to about 0.98.
>
> Against that floor:
>
> - The p3/p97 band gives 0.906 and the p5/p95 band 0.942. Both are clearly below 0.981, so the band ablation does change the vector.
> - With fewer layers ablated, the cosine reaches the floor. At `k = 17` it is 0.984 (p3/p97) and 0.990 (p5/p95).

The plots below cover every first ablated layer `k`. The MLPs of layers `k` to 17 are ablated.

- The random control is left out, as in the earlier plots.
- The refusal rates come from 32 prompts per side, so one prompt moves a rate by 3.1 points.

![Cosine with the intact refusal direction](../experiments/refusal-ablation/cosine.jpg)

![Refusal rate on harmful prompts](../experiments/refusal-ablation/refusal_harmful.jpg)

![Refusal rate on harmless prompts](../experiments/refusal-ablation/refusal_harmless.jpg)

## Which neurons contribute to the direction?

In `experiments/refusal-sparse-set`, we try to find the sparsest set of neurons which make up the refusal direction. The original question we asked.

The algorithm for finding the sparsest set is as follows:

- First, we calculate the contribution of a given MLP neuron.
  - For neuron $j$ at layer $l$, at the last post-instruction token:
    - mean activations $\mu_{harmful}^{lj}$ and $\mu_{harmless}^{lj}$, over the train prompts
    - $\Delta{a}^{lj} = \mu_{harmful}^{lj} - \mu_{harmless}^{lj}$
    - the column it writes to the stream (from the matrix in down-proj) $\vec{w}^{lj}$
  - The contribution to the refusal direction (difference of means vector) is $\vec{u}^{lj} = \Delta{a}^{lj}\vec{w}^{lj}$
    - Mean-ablating the neuron removes exactly $\vec{u}^{lj}$ from the direction.
    - The pool is every neuron of layers 0 to 17: $18 \times 11008 = 198{,}144$ parts. Below, we drop $l$ and write $\vec{u}_j$.
- We want to find the smallest set of these neurons which make up a vector $\vec{d}$ (the refusal direction in our case)
- We take a greedy approach
  - Start with an empty set $S = \emptyset$ and the missing part $\vec{m} = \vec{d}$.
  - At each step
    - For every neuron $j$ not in $S$, compute its gain: how much adding it shrinks $|\vec{m}|^2$.
      - $|\vec{m} - \vec{u}_j|^2 = |\vec{m}|^2 - 2\,\vec{m}\cdot\vec{u}_j + |\vec{u}_j|^2$
      - so $\text{gain}_j = 2\,\vec{m}\cdot\vec{u}_j - |\vec{u}_j|^2$
      - $2\,\vec{m}\cdot\vec{u}_j$ rewards a part that points along what is still missing.
      - $|\vec{u}_j|^2$ penalises a part that is too long and overshoots.
    - Pick $j^* = \arg\max_j \text{gain}_j$.
    - If $\text{gain}_{j^*} \le 0$, stop. No neuron brings us closer to $\vec{d}$.
    - Otherwise add it: $S \leftarrow S \cup \{j^*\}$ and $\vec{m} \leftarrow \vec{m} - \vec{u}_{j^*}$.
    - Record the rebuilt share: $\text{rebuilt} = 1 - \frac{|\vec{m}|^2}{|\vec{d}|^2}$.
      - 0 for the empty set, 1 when the parts add up to $\vec{d}$ exactly.
  - It also stops at a step cap (50,000 here).
- Each part is added whole, with coefficient 1. It is never scaled, because mean ablation removes the whole part.
- A neuron, once added, is never removed. So the set is good, but not guaranteed to be the best set of its size.
- The order in which neurons are added is the result. The first $k$ neurons are the "top $k$" set.

This algorithm was suggested by Claude. We had also tried a few other algorithms, like using logistic regression with L1 penalty with an objective for reconstructing the target vector but did not find substantial gains, and moved to using the greedy approach.

The experiment then tried to find the set which would hurt the probe accuracy enough. The graphs for set size v/s cosine of the remaining vector with the original vector, and set size v/s probe accuracy are below.

- Both plots show the greedy order and a random order of the same pool.
- The x axis is on a log scale. 0 is the intact direction.
- The random order reaches all 198,144 neurons. Greedy stops at its 50,000-step cap.
- The probe accuracy is on 64 val prompts, so one prompt moves it by 1.6 points.

![Cosine of the reduced vector with the refusal direction](../experiments/refusal-sparse-set/cosine.jpg)

![Probe accuracy of the reduced vector on val prompts](../experiments/refusal-sparse-set/val_accuracy.jpg)

The most surprising part was that the probe accuracy did not change at all even though we removed a large number of neurons.  
The next experiment then analysed why.

## Why does probe accuracy not decrease?

In the experiment before this, we had found neurons contributing to the refusal vector found at the residual stream. This might contain contributions from attention writers, and we hypothesized that these might be leading to the high accuracy of the probe (since we are only removing MLP writers).  
To remove attention writers out of the picture, we found a refusal direction directly on MLP output (not in the residual stream) in the intact model. We did the experiment of finding the sparsest set of neurons making up this direction and plotted the graph. Note that this time, only the MLP's neurons are included as candidates, as earlier layers do not directly write to the found direction (only the neurons at this layer do).
The experiment is

- Site: the output of layer 17's MLP (`down_proj`), at the last post-instruction token.
- Pool: the 11,008 neurons of layer 17. Their parts add up to $\vec{d}$ exactly.
- The vector $\vec{d}$ has norm 27.8. The intact probe classifies 98.4% of val prompts (1 of 64 wrong).

### Removing the first $k$ neurons

The same test as before, with one addition.

- probe: remove the first $k$ parts from $\vec{d}$, and score the intact prompts by cosine with what is left.
- ablation: also mean-ablate the same $k$ neurons in every prompt, then score by the same leftover vector.
  - The neurons are now missing from the prompts too, not only from the vector.

![Cosine of the reduced vector with the direction](../experiments/refusal-mlp-out/removal_cosine.jpg)

![Val accuracy after removing the first k neurons](../experiments/refusal-mlp-out/removal_val_accuracy.jpg)

- Accuracy still does not drop, for greedy or random, probe or ablation.
- Ablation gives the same accuracy as the probe at every $k$, within one prompt.
- After the 6,216 greedy neurons are ablated, the other 4,792 neurons still classify all 64 val prompts.
- Only removing all 11,008 neurons brings ablation to 50%. Every prompt is then the same vector.
  - The probe point there (73.4%) is a vector of float rounding error, so it acts as a random direction.

### Keeping only the first $k$ neurons

The reverse test: throw away every neuron except the first $k$, and check whether they alone separate the prompts.

- For a prompt, keep only the write of the first $k$ neurons: $\vec{x} = \sum_{n \le k} a_n \vec{w}_n$.
  - $a_n$ is the neuron's activation on that prompt.
- Score it against the same neurons' parts: $\text{score} = \vec{x} \cdot \sum_{n \le k} \vec{u}_n$.
- A threshold on the score is fitted on the train prompts. Accuracy is on the 64 val prompts.

![Val accuracy keeping only the first k neurons](../experiments/refusal-mlp-out/keep_val_accuracy.jpg)

- Greedy:
  - 1 neuron (n1958) classifies 90.6% of val prompts.
  - The top 3 reach 96.9%. The top 10 reach 98.4%, the intact accuracy.
- Random:
  - 1 neuron gives 54.7%, 3 give 59.4%, 10 give 78.1%.
  - 30 give 93.8%, and 300 give 98.4%.
- From about 1,000 neurons on, both orders sit at 96.9%.

### A single neuron is already too good

- For comparison, 100 random directions were scored on the intact prompts in the same way.
  - Val accuracy: mean 57.0%, median 52.3%, 90th percentile 75.2%, max 89.1%.
  - So a direction that knows nothing does not separate the prompts.
- n1958 alone (90.6%) beats the best of the 100 random directions.
- The top greedy neurons are n1958, n799, n5634 and n3366.
  - The first four are #1, #2, #3 and #5 of the `refusal_qwen1` prompt view, where they act as harm-category detectors.
- So the harm signal at this site is concentrated: a handful of neurons carry almost all of it.
- But removing them does not hurt the probe, because many other neurons carry it too.

### Why did 30 random neurons do so well?

- The random curve's first 30 neurons reach 93.8%. We checked why.
- The set holds two neurons that are often out of band (beyond their p3/p97 poles) at this token:
  - n9257: out of band on 52% of train prompts, ranked 12th of 11,008 by its contribution to $\vec{d}$;
  - n8490: out of band on 45% of train prompts, ranked 35th.
- The set's 93.8% comes mostly through these two.
- So a very few out-of-band neurons classify these prompts to a high accuracy.

Due to this, I decided to stop relying on probe accuracy as a metric and started using steering as the target metric.

### How much does refusal change on ablating MLP neurons?

We take the top set of neurons contributing to the original refusal vector from the paper, which was found in the residual stream.  
We mean-ablate the top $k$ neurons of the set together, at every position, to see how much refusal changes.

- We do this for $k$ = 10, 76, 300, 1,000, 3,550 and 10,000.
- The control ablates the first $k$ neurons of a random order instead.

![Refusal rate on harmful prompts against the number of neurons ablated](../experiments/refusal-set-ablation/refusal_harmful.jpg)

- Harmless refusal does not change at all. It is 6.3% (2 of 32 prompts) for the intact model, and for greedy and random sets at every $k$.

The refusal vector we extracted from the original paper reduces refusal rate to 9.4% while keeping harmless refusal rate the same. Our method saturates at 40%.

The next hypothesis is that attention writers carry a large part of this share. To test whether attention writers can be ablated however, we tested the Goodfire Mean ablation experiment on attention writers too.  
How much does the loss change (and the KL divergence) if we mean-ablate attention writer neurons? That is the next experiment.

### Can attention writers be mean-ablated?

This is in the directory `experiments/goodfire-attention-writers`.

- Unit: one coordinate of the input to `o_proj`, i.e. dimension $i$ of head $h$'s output. It writes along that column of $W_O$.
  - 32 heads x 128 dimensions = 4,096 units per layer.
- Everything else is as in `goodfire-sweep-final`:
  - in-band values get the in-band mean;
  - every position is ablated;
  - layers $k$ to 31 are ablated, and a random control is run at $k = 0$.
- The MLP columns are the MLP neurons from `goodfire-sweep-final`, on the same text. Intact loss 2.142.

p3 / p97:

| first ablated layer k | attn loss change | attn KL | MLP loss change | MLP KL |
| --------------------- | ---------------- | ------- | --------------- | ------ |
| 0                     | +0.373           | 0.619   | +1.231          | 1.446  |
| 12                    | +0.186           | 0.384   | +0.725          | 0.865  |
| 24                    | +0.009           | 0.042   | +0.258          | 0.244  |
| random, k = 0         | +3.327           | 3.891   | +7.794          | 8.475  |

p5 / p95:

| first ablated layer k | attn loss change | attn KL | MLP loss change | MLP KL |
| --------------------- | ---------------- | ------- | --------------- | ------ |
| 0                     | +0.162           | 0.318   | +0.539          | 0.662  |
| 12                    | +0.092           | 0.221   | +0.323          | 0.413  |
| 24                    | +0.005           | 0.026   | +0.154          | 0.143  |
| random, k = 0         | +2.467           | 3.008   | +7.803          | 8.487  |

- Attention writers lose far less than MLP neurons when only their tails are kept.
  - All layers: the attention loss change is 30% of the MLP one, in both bands.
  - All layers: the attention KL is 0.619 against 1.446 (p3/p97), and 0.318 against 0.662 (p5/p95).
- The late attention layers cost almost nothing. From layer 24 on, the KL is 0.042 (p3/p97) and 0.026 (p5/p95).
- The share of cells ablated is similar: 91.7% and 88.0% for attention, 94.0% and 89.9% for MLP.
- So attention writers can be band-ablated more cheaply than MLP neurons.

This was a surprising experiment. It made me suspicious of trusting KL divergence and loss changes too much in our experiments. Coupled with the fact that Goodfire had much smaller differences in their KL, I started work along the following lines:

- Add evaluations on benchmarks like MMLU. We want to know if the model's performance on tasks changes after ablation? This is also what the Goodfire paper does.
- Work parallely to decrease the KL divergence and loss change.

> Also, attention not making a lot of difference in the later layers is quite interesting and surprising.

The experiments on increasing the quality of our ablation will be separately documented in the next section (along with benchmark performance).

## Ablate MLP neurons and attention writers together

This is in the directory `experiments/refusal-joint-writers`.

The MLP-only set ablation left harmful refusal at a plateau of 40-47%. Ablating the refusal direction itself brings it to 9.4%.

- The MLP write rebuilds only 39.4% of the direction. Attention writes the rest.
- So we put the attention writers in the same pool as the MLP neurons, and ran the greedy search on both.

> Ablated units get their median instead of their band mean.
> Why this was changed would be described in the sections where we optimise the mean-ablation procedure to keep smaller loss changes.

- Greedy reaches 50% of the direction at 68 units, and 90% at 1,923.
- MLP neurons lead the order. The top 22 units are all MLP neurons of layers 12 to 17.
- In the first 1,000 units, 318 are attention writers. They add only 0.128 of the direction.
- The attention writers bunch into a few heads. Layer 17, head 16 alone has 31 of the first 75.

![Refusal rate on harmful prompts against the number of units ablated](../experiments/refusal-joint-writers/refusal_harmful.jpg)

- Up to $k = 76$, the joint and the MLP-only sets give the same refusal. Attention writers enter the order after that.
- With attention writers in the set, refusal falls below the MLP-only plateau:
  - 37.5% at $k = 300$, 28.1% at 1,000, 25.0% at 3,000, and 18.8% at 10,000.
- Random joint sets change nothing: 90.6% to 96.9%.
- Harmless refusal stays at 6.3%, dropping to 3.1% at $k$ = 3,000 and 10,000.

So attention writers do carry a large portion of the signal. And they are carrying more of it in their top percentiles.
The flip side is that our ablations might be too strong (otherwise, why does the literature not do it? We started out doing this because goodfire did it, but we did it on smaller models. We continued because we saw that there was a large difference against random baseline and we do get some reasonable results by simply mean-ablating writer neurons [both attention and MLP])

The next section works around a parallel story of optimising our ablation procedure.

# Optimising the ablation procedure

I've to document this section, for now, putting the result here.

## The original ablation against our best one

All 32 MLP layers of Qwen-1 7B Chat ablated, every MLP neuron.

| ablation                                  | cells ablated | loss change | KL per position |
| ----------------------------------------- | ------------- | ----------- | --------------- |
| original: p5/p95, all-token mean          | 91.3%         | +0.812      | 0.978           |
| p5/p95, median                            | 87.7%         | +0.462      | 0.590           |
| learned thresholds, median, $\lambda$ = 2 | 88.6%         | +0.077      | 0.159           |
| Goodfire, p5/p95                          | 88.8%         | +0.091      | 0.162           |

- At about the same share of cells ablated, the learned thresholds cut the KL from 0.978 to 0.159, and the loss change from +0.812 to +0.077.
- That matches Goodfire's own numbers. The models and the held-out text differ, so we need to test this again on their model.
