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


Difference-of-means is a well-known method for finding directions in the activation space of an LLM [cite: what can we use?]. Can we decompose this direction into individual contributions from neurons (MLP and Attention block writers)? Recent work [cite: Neurons as interpretable basis goodfire] has found that a large amount of signal is carried in the higher activation ranges (both positive and negative) for expert MLP neurons in Qwen-32B ([claude: finish this model name]). What is the distribution of the mean activation of neurons which make up the direction found by difference-of-means? Can we use this decomposition to characterize what concepts a direction encodes? Can we use Neuron Atlases [cite:find-reference] to group neurons into categories to create finer directions? What does it take to take the refusal direction [cite: Adriti] and create finer versions of it?


# Decomposing the refusal direction

We roughly follow [cite:adriti] to find the refusal direction in Qwen1-7B . 

**TODO:** We have analysed Qwen3 vector in detail, it might be useful to use that instead since we are already not doing extreme faithful reproduction.
