# Tracing a signal back through an attention writer

- Read depth varies. Claims come from fetched paper text, mostly by searching for the relevant passages, not full reads.
- GPU costs below are estimates. Nothing was run.

## 0. Our writer, written out

- Writer (layer L, head h, dim d) at our token t. Per prompt p:
  - `a(p) = Σ_s A_h[t,s](p) · u · x̂_s(p)`
  - `x̂_s = resid_s / rms(resid_s)`
  - `u = γ_inputnorm ⊙ W_V[kv(h)*128 + d, :]`
- The value readout is **linear** in the source residual, with no approximation.
  - A MLP neuron needs SwiGLU. A writer needs only a dot product, once `A` is measured.
- So `a(p) = u · X_h(p)`, where `X_h(p) = Σ_s A_s x̂_s` is the attention-mixed head input.
  - `mean_harm a − mean_less a = u · ΔX_h` exactly.
- Qwen3-8B specifics ([config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json): 32 heads, 8 KV heads, head_dim 128).
  - #4011 = head 31, dim 43. It reads through KV head 7.
  - Heads 28 to 31 share keys and values. Their dim-43 writers differ only in the query, so only in attention.
  - Qwen3 applies RMSNorm to q and k, and RoPE. Attention scores are bilinear in the residual only after freezing those norms.
- Token -8 is the newline after `<|im_end|>`.
  - Its sources are `<|im_start|>user\n`, the instruction, `<|im_end|>` and itself.

## 1. Approaches

### 1.1 Attribution graphs: freeze attention, OV only
- Ameisen et al., *Circuit Tracing*, 2025. https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Lindsey et al., *On the Biology of a Large Language Model*, 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- Dunefsky et al., *Transcoders Find Interpretable LLM Feature Circuits*, 2024. https://arxiv.org/abs/2406.11944
- How it works.
  - Attention patterns and norm denominators are frozen per prompt.
  - An edge from (feature, source token) to (feature, target token) sums all OV and residual paths.
  - Attention heads are not nodes. QK is not explained.
  - In transcoder attribution through a head, the term is attention score (input-dependent) × OV projection (input-invariant).
- For our writer.
  - Source split: `A_s × (u · x̂_s)` per source token.
  - Upstream: each source feature's write is dotted with `u`, scaled by `A_s / rms_s`.
  - Our writer would disappear into the edge. We can keep it as a node with the same arithmetic.
- Needs: per-prompt frozen patterns. Transcoders for their version, not for ours.
- Pitfalls.
  - The authors list missing attention as a main limitation.
  - In their jailbreak case, freezing attention changed the conclusion of an intervention.
- Tooling: [mwhanna/qwen3-8b-transcoders](https://huggingface.co/mwhanna/qwen3-8b-transcoders) exists for `circuit-tracer`. These are MLP transcoders only.

### 1.2 QK attributions and head loadings
- Kamath et al., *Tracing Attention Computation Through Feature Interactions*, 2025. https://transformer-circuits.pub/2025/attention-qk/index.html
- Ge et al., *Automatically Identifying Local and Global Circuits with Linear Computation Graphs*, 2024. https://arxiv.org/abs/2405.13868
- Open reimplementation for circuit-tracer, tested on Qwen3-0.6B and 1.7B: https://github.com/VivianSobers/qk-attribution
- How it works.
  - The pre-softmax score at one (query, key) pair is bilinear. It expands into (query-side feature × key-side feature) terms.
  - Head loadings split an OV edge across heads.
  - Anthropic uses residual SAEs as checkpoints at each layer.
- For our writer.
  - For each important source `s`: `score = q_t · k_s / √128`.
  - Expand `q_t` into upstream units at token t, and `k_s` into upstream units at `s`.
  - Our units (neurons, writers, embedding) can replace SAE features.
- Needs: per prompt, frozen qk-norm and input-norm denominators, RoPE applied per position.
- Pitfalls.
  - Softmax competition: a score must be read against the scores of the other keys.
  - Pair terms grow as units². They need top-k pruning.
  - The authors say inhibitory effects are not surfaced automatically.

### 1.3 Attention replacement layers: Lorsa, attention-output SAEs
- He et al., *Towards Understanding the Nature of Attention with Low-Rank Sparse Decomposition*, 2025. https://arxiv.org/abs/2504.20938
- OpenMOSS, *Bridging the Attention Gap: Complete Replacement Models*, 2025. https://interp.open-moss.com/posts/complete-replacement
- Kissane et al., *Interpreting Attention Layer Outputs with SAEs*, 2024. https://arxiv.org/abs/2406.17759
- How it works.
  - Attention output SAEs add **DFA by source position**: the frozen-pattern split of a feature over source tokens.
  - Lorsa trains many sparse heads with rank-1 OV, so that each unit has its own QK and OV circuit.
  - The stated motivation is attention superposition: one feature computed across several heads.
- For our writer: replace the writer with the Lorsa features that carry its signal, then split by source.
- Needs: trained dictionaries. I found Lorsa weights for Pythia-160M and Llama-3.1-8B, none for Qwen3-8B. The CRM post uses Qwen3-1.7B.
- Pitfalls.
  - Training cost.
  - Reconstruction error.
  - It gives up the raw-unit property of our tool.
  - Attention superposition applies to us: one `o_proj` dim may not be a meaningful unit.

### 1.4 Path patching, ACDC, EAP, EAP-IG, PEAP
- Wang et al., IOI, 2022. https://arxiv.org/abs/2211.00593
- Goldowsky-Dill et al., *Path Patching*, 2023. https://arxiv.org/abs/2304.05969
- Conmy et al., *ACDC*, 2023. https://arxiv.org/abs/2304.14997
- Hanna et al., *EAP-IG*, 2024. https://arxiv.org/abs/2403.17806
- Kramár et al., *AtP\**, 2024. https://arxiv.org/abs/2403.00745
- Haklay et al., *Position-aware Automatic Circuit Discovery (PEAP)*, 2025. https://arxiv.org/abs/2502.04577
- How it works.
  - Nodes are heads and MLPs. Edges go into a head's Q, K or V input.
  - Scores come from swapping in activations from a corrupted prompt, or a gradient approximation of the swap.
  - Standard EAP sums over positions. PEAP scores V, K and Q edges per source position.
  - PEAP handles variable lengths with "schemas": labelled token spans.
  - AtP\* recomputes the softmax for Q and K, because a gradient fails on saturated attention.
- For our writer.
  - Corrupted run = harmless prompt.
  - V edge at span S: patch the value-side source contribution. K and Q edges: patch and recompute softmax.
  - Upstream: repeat on the source residual's writers.
- Needs: paired or averaged counterfactuals, per-prompt runs, gradients (EAP) or many forward passes (patching).
- Pitfalls.
  - Harmful and harmless prompts differ in length, so only spans and template tokens align.
  - PEAP reports that per-example edge attribution is expensive.

### 1.5 Source-token decomposition of head output
- Kobayashi et al., *Attention is Not Only a Weight*, 2020. https://arxiv.org/abs/2004.10102
- Elhage et al., *A Mathematical Framework for Transformer Circuits*, 2021. https://transformer-circuits.pub/2021/framework/index.html (background, not fetched)
- Ferrando & Voita, *Information Flow Routes*, 2024. https://arxiv.org/abs/2403.00824
- Marks et al., *Sparse Feature Circuits*, 2024. https://arxiv.org/abs/2403.19647
- How it works.
  - Head output is a sum over sources of `A_s × (OV x_s)`.
  - Kobayashi: the weight alone misleads, because value norms differ. Read `‖A_s v_s‖`.
  - Information flow routes keep the (head, source) terms above a threshold, without counterfactual prompts.
  - Sparse feature circuits uses integrated gradients. On templated data it averages per position. Otherwise it sums over positions.
- For our writer: exactly the `A_s × (u · x̂_s)` split, signed and scalar. Report it, not the attention weight.
- Related caveat: Jain & Wallace, *Attention is not Explanation*, 2019, https://arxiv.org/abs/1902.10186, and the reply https://arxiv.org/abs/1908.04626 (background, not fetched).
- Pitfall: a large term present in both harmful and harmless is irrelevant. Take the difference of terms.

## 2. Where group means break

- `mean(A·v) ≠ mean(A)·mean(v)`.
  - Never multiply a mean pattern by a mean source residual.
  - Compute `Σ_s A_s x̂_s` inside each prompt, then average. This stays exact and linear.
- Positions do not align.
  - Instruction tokens vary in number and content. Pool them into one span.
  - Template tokens align from the end.
- QK vs OV is an identity per span S.
  - Per prompt: `c_S = Σ_{s∈S} A_s v_s = α_S · ν_S`. α is the attention mass. ν is the attention-weighted mean value.
  - `E[c_S] = ᾱ·ν̄ + cov(α, ν)`.
  - `Δc_S` = `Δᾱ · avg(ν̄)` (attention moved) + `avg(ᾱ) · Δν̄` (content changed) + `Δcov`.
  - `avg` is the mean of the two groups. A large `Δcov` means the group mean is hiding per-prompt behaviour.
- Softmax and qk-norm are nonlinear per prompt. A QK trace must be done per prompt, and only the resulting attributions averaged.
- Nonlinear children.
  - A neuron at a pooled span fires at different tokens in different prompts.
  - SwiGLU on a pooled input is not the pooled activation.
  - Options: follow children only at aligned template tokens, or take each prompt's top contributing token.
- Token embeddings become a unit.
  - At token -8 the embedding cancels in harm minus harmless.
  - At instruction tokens it does not. Add it as a leaf, or the parts will not sum to the input.

## 3. Candidate schemes, ranked

### 1st: frozen-pattern mixed input (OV trace), split by span
- Steps.
  - Per prompt and per needed head, compute the pattern row at t.
  - Report `u · Σ_{s∈S} A_s x̂_s`, harm minus harmless, per span: instruction, `<|im_end|>`, self, other template.
  - Trace upstream with our method. Target = `ΔX_h` (or one span of it).
  - Part of unit k at span S = `Δ mean[Σ_{s∈S} A_s · act_k(s) / rms_s] × write_k`.
  - Parts (neurons, lower writers, embedding) sum exactly to the target. Unit test that.
  - Rank writer parents by `u · part`, not by L2 rebuild. It is exact, signed and specific to the dimension.
- Why first: no training, no gradients, no approximation in the value path, same greedy code.
- What it does not answer: why the head attends there.
- Cost on Qwen3-8B.
  - One forward pass over the 256 prompts, with q and k hooked to rebuild pattern rows at t. This avoids storing full attention maps.
  - `X_h` is 4096 floats per head per prompt, about 4 MB per head over 256 prompts.
  - Attention-weighted activations: (12288 neurons + 4096 writer dims) × about 21 layers × 4 spans × 256 prompts, about 1.4 GB per head in float32. Stream group means instead of storing prompts.
  - Estimate: minutes per batch of heads on one L4.

### 2nd: add the QK/OV split, then a key-side trace only where QK matters
- Steps.
  - Compute the three terms of section 2 for each traced head and span. This reuses scheme 1's pass.
  - Check by patching: harmless patterns on harmful values, and the reverse, on the template tokens.
  - If `Δᾱ` dominates, attribute the key score at that span: `(q_t · W_K part_k) / norm`, per prompt, then average. Attribute the query side the same way at token t.
  - Compare against the scores of the other keys, including the first token.
- Why second: it decides whether QK is worth building. #4011 shares values with heads 28 to 30, so head 31's specificity is all in QK.
- Cost: the split is nearly free. Key and query attribution is one more pass with frozen denominators. Linear in units if one side is fixed at its mean. That fixing is an approximation; the full pair expansion is units².

### 3rd: causal check of the few edges that matter (path patching by span)
- Steps.
  - For the chain heads → #4093 → #9706 → #9986, patch each head's per-span value contribution and its K and Q inputs from harmless prompts.
  - Also ablate the head, and compare with its magnitude ranking.
- Why third: it validates rather than builds. It is the missing causal test.
- Cost: about one forward pass per edge per batch. For 20 to 50 edges over 128 prompts, estimated minutes on an L4.
- Optional external comparison: circuit-tracer with the Qwen3-8B transcoders on a few prompts. Frozen attention, features not neurons.

Not recommended now: training Lorsa or attention SAEs for Qwen3-8B.

## 4. Refusal results that match or contradict ours

### Matches
- **Kazemi et al., *A Single Neuron Is Sufficient to Bypass Safety Alignment*, 2026.** https://arxiv.org/abs/2605.08513
  - Their Qwen3-8B refusal neuron is **L14 F7924**. It fires negatively on harmful prompts.
  - Our circuit has mlp L14 #7924 with real gap -4.18, in the greedy top 10 for r (`experiments/qwen/refusal_circuit_full/README.md`, `experiments/qwen/README.md`).
  - Method is independent of ours: gradient × activation difference at post-instruction tokens.
  - Not checked: whether their winning token is our token -8.
- **Zhao et al., *LLMs Encode Harmfulness and Refusal Separately*, 2025.** https://arxiv.org/abs/2507.11878
  - Harmfulness sits at the last instruction token, refusal at the last template token. Our token is between them.
  - Models include Llama and Qwen2, not Qwen3.
- **Weng et al., *Attention Sees, MLP Refuses*, 2026.** https://arxiv.org/abs/2610.13078
  - Harmfulness is read more from attention updates in early layers. MLPs write refusal in deeper layers. Includes Qwen3-8B.
  - Agrees with attention taking over our rankings at low layers. It works at module level, not units.
- **Siu et al., *Component and Dimension Sparsity in Transformer Refusal Mechanisms*, 2026.** https://arxiv.org/abs/2610.06903
  - Qwen3-4B mechanism: attention at layers 12, 14, 16, 18, MLPs at 6, 12, 14 to 18. Middle layers, like ours.

### Predictions to test, or tensions
- **Bach et al., *Safety Fragility Is a Routing Problem*, 2026.** https://arxiv.org/abs/2612.29802
  - In SmolLM2 and Llama-3.1, the "gate" heads read harm from template tokens, not from instruction tokens. Prediction: our writers attend to `<|im_end|>` or self more than to the instruction.
  - The top direct-attribution head was never causally necessary. This is a warning for our magnitude ranking and for the "lead writer" #4011.
  - Qwen-2.5-7B and 14B showed no routing gate.
  - The harm neuron of Kazemi (Llama) sits just before the gate and sets its attention. So a QK path from a neuron is plausible.
- **Arditi et al., 2024.** https://arxiv.org/abs/2406.11717
  - Heads writing to r at the last token attend to the instruction. Adversarial suffixes move that attention away.
  - A different token from ours, so not a contradiction of Bach.
- **Chu et al., *From Detection to Refusal*, 2026.** https://arxiv.org/abs/2609.00051
  - Detection heads → safety neurons → refusal heads, tested with interventions on six models including Qwen3-4B.
  - Our graph has attention → neurons. It does not cover refusal heads downstream of #9986.

No paper I read contradicts our results directly. None of those I read traces refusal through raw neurons recursively with a source-position split. This search was not exhaustive.

Also seen, not read in depth:
- Yin et al., attention head specialization under jailbreaks, 2026. https://arxiv.org/abs/2606.28153
- Eswar et al., causal audit of neuron selectors, 2026. https://arxiv.org/abs/2607.05355
  - Refusal is redundant: different attribution methods find largely disjoint neuron sets.
