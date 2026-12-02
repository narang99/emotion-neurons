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

**TODO: add description of how the paper finds refusal direction**

To find the sparsest of neurons constituting the refusal direction, we do the following:

**Writer units.** Let $\ell^\ast$ be the layer and $i^\ast$ the post-instruction position at which the refusal direction is selected. The residual stream at the input of layer $\ell^\ast$ is the sum of the writes of all earlier blocks. We split each write into the writes of individual units:

- An MLP neuron $n$ of layer $\ell < \ell^\ast$. Its activation $a_n$ is the input to $W_{\text{down}}$. Its write vector $w_n \in \mathbb{R}^{d_\text{model}}$ is its column of $W_{\text{down}}$.
- An attention writer $n$ of layer $\ell < \ell^\ast$. This is one dimension of one head's output. Its activation $a_n$ is the input to $W_O$. Its write vector $w_n$ is its column of $W_O$.

At one token, unit $n$ writes $a_n w_n$ to the residual stream. The pool $\mathcal{N}$ holds every unit of layers $0, \dots, \ell^\ast - 1$.

**Part of a unit.** The refusal direction is the difference of means of the residual stream at layer $\ell^\ast$ and position $i^\ast$:

$$
r = \frac{1}{|\mathcal{D}_\text{harmful}|} \sum_{x \in \mathcal{D}_\text{harmful}} h^{(\ell^\ast)}_{i^\ast}(x) \;-\; \frac{1}{|\mathcal{D}_\text{harmless}|} \sum_{x \in \mathcal{D}_\text{harmless}} h^{(\ell^\ast)}_{i^\ast}(x)
$$

The residual stream is a sum of unit writes. The mean is linear. Thus $r$ is a sum of one part per unit, plus the difference of the embeddings:

$$
u_n = \Delta \bar{a}_n \, w_n, \qquad \Delta \bar{a}_n = \bar{a}_n^{\,\text{harmful}} - \bar{a}_n^{\,\text{harmless}}
$$

$$
r = \sum_{n \in \mathcal{N}} u_n + \Delta \bar{e}
$$

Here $\bar{a}_n^{\,c}$ is the mean activation of unit $n$ at position $i^\ast$ over the prompts of category $c$. The part $u_n$ counts only the direct write of unit $n$ at position $i^\ast$. It does not count paths through later attention or MLP blocks.

**Objective.** For a set $S \subseteq \mathcal{N}$, the missing part of $r$ and the share of $r$ that $S$ rebuilds are:

$$
m_S = r - \sum_{n \in S} u_n, \qquad \rho(S) = 1 - \frac{\lVert m_S \rVert^2}{\lVert r \rVert^2}
$$

We want the smallest $S$ with a large $\rho(S)$. Exact search over subsets is not possible for a pool of this size. Thus we build an order of units greedily.

**Greedy order.** Adding unit $j$ to $S$ changes the squared norm of the missing part by:

$$
\lVert m_S - u_j \rVert^2 = \lVert m_S \rVert^2 - \underbrace{\left( 2\, m_S^\top u_j - \lVert u_j \rVert^2 \right)}_{g_S(j)}
$$

The algorithm is:

1. Start with $S_0 = \emptyset$ and $m_0 = r$.
2. At step $t$, compute the gain $g_{S_{t-1}}(j)$ of every unit $j \notin S_{t-1}$. This is one product $U^\top m_{t-1}$, with $U = [u_1, \dots, u_{|\mathcal{N}|}]$.
3. Select $j_t = \arg\max_{j \notin S_{t-1}} g_{S_{t-1}}(j)$.
4. If $g_{S_{t-1}}(j_t) \le 0$, stop. No unit makes the missing part smaller.
5. Else set $S_t = S_{t-1} \cup \{j_t\}$ and $m_t = m_{t-1} - u_{j_t}$.
6. Stop after $K$ steps.

The order $j_1, j_2, \dots$ ranks the units by their use in rebuilding $r$. The first $k$ units of the order give the set $S_k$ and its direction $\hat{r}_k = \sum_{n \in S_k} u_n$. MLP neurons and attention writers are ranked together in one order.

For Qwen3-8B, $\ell^\ast = 22$ and $i^\ast = -8$. The pool has 360,448 units: 12,288 MLP neurons and 4,096 attention writers (32 heads $\times$ 128 dimensions) for each of the layers 0 to 21. We stop at $K = 3{,}000$. As a control, we also use a random order of the same pool.
