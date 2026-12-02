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
  - We call the term in the brackets the gain of $`\vec{u}`$: $`g(\vec{u}) = 2\, \vec{v}_{\text{missing}} \cdot \vec{u} - \lVert \vec{u} \rVert^2`$.
  - We add the contribution with the largest gain: $`\vec{u}^\ast = \arg\max_{\vec{u} \in U \setminus S} g(\vec{u})`$.
    - The gain of every contribution comes from one matrix product $`U^\top \vec{v}_{\text{missing}}`$, with the contributions as the columns of $`U`$. The norms $`\lVert \vec{u} \rVert^2`$ are computed once.
  - Then $`S \leftarrow S \cup \lbrace \vec{u}^\ast \rbrace`$ and $`\vec{v}_{\text{missing}} \leftarrow \vec{v}_{\text{missing}} - \vec{u}^\ast`$.
- We stop when no contribution has a positive gain, because then no neuron makes the missing portion smaller. We also stop after a fixed number of steps (3,000 for Qwen3-8B).
- The order in which the neurons are added ranks them by how much they help rebuild $`\vec{r}`$.
