# Literature: tracing refusal circuits

Who else traces refusal circuits, how, and whether their results match ours (Qwen3-8B, mlp L21 #9986 and the circuit behind it).

## How this was made

- One search agent listed 64 papers (`papers.md`), from arXiv, Semantic Scholar, LessWrong and transformer-circuits.
- Three reader agents fetched the high- and medium-relevance papers and read their method and results sections.
  - Low-relevance papers: abstracts only.
  - Reading was selective (sections and keyword hits), not cover to cover. Appendices and figures were mostly not read.
- One agent researched how others trace signal through attention (`attention_tracing.md`).
- Per-paper notes:
  - `notes_refusal_circuits.md`: 19 refusal-circuit papers;
  - `notes_neurons_positions_directions.md`: 19 papers on neurons, token positions and refusal directions;
  - `notes_safety_components_methods.md`: 26 papers on safety components and circuit-tracing methods.
- A LessWrong post by this project's author ("Refusal lives in a few extreme neurons") is in the list. It is not counted as outside evidence.
- Numbers below were checked in the paper text by the readers. Anything else is marked.

## Is our tool filling a gap?

- No paper read traces a refusal circuit recursively, neuron by neuron, from each neuron's difference-in-means input.
- The parts are not new:
  - a unit's mean harmful minus harmless activation times its write vector is direct-path attribution with group means;
  - with a neuron's input weights as the target, edge attribution patching (EAP) gives the same direct edge.
- The closest methods:
  - Dunefsky et al.: greedy recursive path finding through transcoder features and heads, on single prompts;
  - Arora et al. ("circuits are sparse in the neuron basis") and ADAG: recursive neuron graphs, traced from logits, not refusal;
  - Information Flow Routes (Ferrando and Voita): recursive and split by source token, but each MLP is one block;
  - circuit-tracer (Anthropic, open source): has Qwen3-8B transcoders, so it is an off-the-shelf baseline.
- What is specific to ours:
  - MLP neurons, not transcoder or SAE features;
  - dataset means, not one prompt;
  - a cutoff through the neuron's own nonlinearity.
- Frank (Qwen3-8B) finds MLPs carry 23% of the direct attribution to refusal (61% on single-topic prompts) and leaves them undecomposed. Our tool decomposes that part.

## Results that match ours

- **Kazemi et al. 2026** (arXiv 2605.08513), Qwen3-8B: a single refusal neuron, L14 #7924.
  - Theirs: harmful -4.41, harmless -0.23. Ours: -4.29 and -0.11. Same neuron, same means within 0.12.
  - Token: their table says "\n". Their Figure 1 (one prompt) is darkest after `<|im_end|>`, which is our token -8. Not confirmed.
  - Found by the gradient of refusal log-odds times the activation gap, then the top 5 reranked by attack success. One shot, not recursive.
  - Causal: pinning it gives 91.0% attack success (LLM judge) and 95.0% (LlamaGuard) on JailbreakBench.
  - They searched the first two thirds of the layers. Our other chain neurons (L21 #9986, L20 #9706, L19 #4093, L15 #1889) were in range and are not reported.
  - In our circuit L14 #7924 is in the top 10 of its layer's ranking and has 45 parents.
- **Frank 2026** (arXiv 2604.04385), Qwen3-8B: harm detection at layers 15 to 16, a gate head L17.H17, amplifier heads L22.H7, L22.H4 and L23.H2.
  - Our clean core is layers 15 to 21.
- **Weng et al. 2026** (arXiv 2610.13078), Qwen3-8B: attention matters in layers 18 to 21, MLPs write refusal in layers 21 to 23.
  - Restoring clean MLPs blocks 65% to 69% of the effect of patching attention.
  - Matches "attention brings the signal in, late MLPs write refusal".
- **Cheng et al. 2026** (arXiv 2604.08524): picked their Qwen3-8B difference-in-means vector at position -8, layer 20. Our token, a nearby layer.
  - Freezing attention scores costs only 8.83% of their steering effect across three models.
- **Arditi et al. 2024**, section 5 (Qwen-1.8B): the top 8 heads writing to r attend to the harmful instruction.
- **Leong et al.** and **Bach et al.**: a few heads read harm at template positions and pass it on to the refusal layers.

## Results that warn us

- **Bach et al. 2026** (arXiv 2612.29802; SmolLM2, Llama-3.1):
  - their highest-attribution head was never causally necessary;
  - blocking the gate head's attention to template tokens breaks refusal, and blocking the instruction tokens does not.
  - So harm may already be summarised at earlier template tokens (`<|im_end|>`), not only read from the instruction.
  - A warning for our untested ranking, and for our lead attn L19 #4011.
- **Zhao et al. 2025** (Qwen2-7B): harmfulness sits at the last instruction token, refusal at the last template token.
  - Our harmful minus harmless direction may mix the two. Our token is neither of their two positions.
- **Wollschläger et al.**: r is one of several causal refusal directions.
- **Nguyen et al.**: in their fine-tunes the key MLPs are at layers 31 to 32. Different models, so not a direct contradiction.
- No paper reports harmful activations as percentiles of general text, as our atlas does. Kazemi gives only a Pile minimum (-16.0) for L14 #7924.

## What others do that we do not

- Causal tests: ablation, patching, interchange, attack success with a capability cost (Kazemi, Herring, Leong, Arora, Frank, Bach).
- Edges specific to each target, with the normalisation frozen and error terms kept (attribution graphs, EAP).
- Tracing through attention to heads and source positions (Frank, Bach, Leong, Information Flow Routes, QK attributions).
- Several models and jailbreak robustness (Chu, Frank, Weng, Nguyen).

## Criticisms of our method they would make

- A neuron's activation on the mean input is not its mean activation. This is where our trace fails below layer 15.
- RMSNorm on a partial sum rescales it, so top-k inputs are off the model's distribution.
- Neurons are a weak basis: Marks et al. need about 1,500 neurons against 100 SAE features (Pythia-70M), and 50,000 against 500 (Gemma-2-2B), to explain the same share of behaviour.
- Our ranking is one list per layer, so edges are not specific to each neuron.

## Tracing through attention (parked)

- In Qwen3 one attention writer is exactly linear in its inputs: its value is a fixed weight vector applied to the attention-weighted sum of the source tokens' normed inputs.
  - So our greedy trace can run on the attention-mixed input, mixed inside each prompt and then averaged.
- Where group means break: the mean of attention times value is not mean attention times mean value; instruction positions do not line up across prompts; tracing why a head attends needs per-prompt softmax.
- How others do it:
  - attribution graphs freeze attention patterns and trace only what is moved (OV);
  - QK attributions (Kamath et al.) and ACC++ split an attention score into query and key terms;
  - path patching and EAP score edges per position span against counterfactual prompts.
- Candidate schemes, ranked, in `attention_tracing.md`:
  1. freeze each prompt's pattern and split the mixed input by span (instruction, `<|im_end|>`, own token, other); minutes on an L4;
  2. also split each writer's gap into attention change, value change and their cross term; follow keys only where attention dominates;
  3. path-patch the few chain edges as the causal test.
