# Reader C notes

"Ours" = greedy L2 rebuild of the target's harmful-harmless input vector from parts (mean activation difference x write vector), recursive over MLP neurons.
Read depth: "full (method)" = full text fetched, method and relevant results read, not cover to cover. Numbers are from the text; figure-only values are not reported.

## Comparison of our edge score with known methods (applies to all method papers)
- Our parts are the exact additive decomposition of the target's input difference into upstream outputs (embedding difference is zero at a fixed template token). This is direct-path / direct feature attribution (DFA) with mean differences.
- For a linear target w_in, EAP/AtP on a direct edge is da_i (w_i . w_in), with no approximation error for that edge. Ours does not use w_in to rank. It is a sparse approximation (greedy forward selection) of the whole input difference. This is why the ranking is layer-wide.
- A SwiGLU neuron has two linear read-outs (gate and up), so a per-target score needs both, or a gradient at a chosen point.
- Expected criticisms:
  - no causal test;
  - layer-wide target, so big parts irrelevant to the neuron rank high and small relevant ones rank low;
  - f(mean input) is not mean f(input);
  - RMSNorm on a partial sum rescales it (scale is almost divided out), so partial sums are off-distribution inputs (ACDC/AtP use real corrupted activations, Ameisen freezes norm denominators);
  - direct edges only, so indirect effects appear only through recursion;
  - L2 selection ignores cancellation and inhibition structure;
  - neurons are a polysemantic basis (Marks, Dunefsky).

## Attention tracing

### Universal Jailbreak Suffixes Are Strong Attention Hijackers (Ben-Tov et al., 2025)
- https://arxiv.org/abs/2506.12880. Full (method).
- Localizes information flow between token segments (instruction, suffix, chat template). Attention sub-layer outputs, not neurons. Gemma-2-2B main; checks on Qwen2.5-0.5B/1.5B/32B and Llama-3.1-8B. No Qwen3.
- Method: attention knockout, patching attention output at template tokens, and dominance score = segment's attention contribution projected on the total attention output. One-shot per layer, not recursive.
- Applied to refusal: yes, to GCG jailbreaks of refusal. GCG acts via suffix -> template tokens (knockout flips almost all jailbreaks, JFR about 1). Universality vs hijacking Spearman rho=0.55 at layer 20 (Gemma-2); 0.62 at layer 21 (Qwen2.5-1.5B).
- Overlap: qualitative match with "attention moves prompt content to template tokens, which decide". No neuron overlap.
- Does our tool: no.

### Finding Interpretable Prompt-Specific Circuits (ACC++, Franco et al., 2026)
- https://arxiv.org/abs/2602.13483. Full (method).
- Low-rank QK signals causing one head to attend to one token pair; recursive upstream across attention firings. GPT-2 small, Pythia-160M, Gemma-2 (IOI). No Qwen.
- Method: SVD of QK, integrated-gradients scoring of (upstream component, singular direction), greedy removal until attention weight < tau. One forward pass, no patching.
- Applied to refusal: no.
- Relevance to our open puzzle: the QK half, with a greedy removal criterion similar in spirit to our greedy cutoff.
- Does our tool: no (recursive, but over causes of attention weights, no MLP neuron targets from difference in means).

### Information Flow Routes (Ferrando et al., EMNLP 2024)
- https://arxiv.org/abs/2403.00824. Full (method).
- Top-down graph over token representations, attention heads split per source token, MLP as one block. GPT-2 small, OPT-125m, Llama 2-7B.
- Method: recursive from the top node, ALTI importance = L1 proximity of each incoming vector to the sum, thresholded. About 100x faster than ACDC (5 s vs 8 min on IOI).
- Versus ours: also forward-only, decomposition-based, no gradients. Scores are per prompt, L1 proximity, not mean difference; no neurons.
- Applied to refusal: no.
- Gives a ready rule for our puzzle: split an attention writer into alpha_{pos,j} x OV(x_j) per source j, frozen attention.
- Does our tool: partly (recursive top-down), no neuron level.

### Tracing Attention Computation Through Feature Interactions (Kamath et al., Anthropic, 2025)
- https://transformer-circuits.pub/2025/attention-qk/index.html. Full (method).
- QK attribution: attention score = sum of query-feature x key-feature dot products; head loadings on attribution-graph edges. Claude 3.5 Haiku / small research model.
- Applied to refusal: no.
- Does our tool: no. Complements it.

### Sparse Attention Decomposition (Franco et al., 2024)
- https://arxiv.org/abs/2410.00340. Full (method).
- SVD of QK matrix; traces head-to-head signals. GPT-2 small, IOI. Recursive. Predecessor of ACC++.
- Applied to refusal: no. Does our tool: no.

### Low-Rank Sparse Attention, Lorsa (He et al., ICLR 2026)
- https://arxiv.org/abs/2504.20938 (v1 read). Full (method).
- Trained sparse replacement heads with 1-d OV, QK shared. Pythia-160M, Llama-3.1-8B. Qwen3-1.7B graphs on Neuronpedia are from papers.md, not in v1: unverified.
- Method: a unit dictionary, not a tracing method. Applied to refusal: no. Does our tool: no.
- Relevance: a finer attention-writer unit than our o_proj input dims.

## Safety components

### On the Role of Attention Heads in LLM Safety (Zhou et al., ICLR 2025)
- https://arxiv.org/abs/2410.13708. Full (method).
- Safety heads. Llama-2-7b-chat, Vicuna-7b. No Qwen in experiments read.
- Method: Ships = KL change of output when a head is ablated; Sahara = greedy head set by representation (SVD subspace) change. One-shot, causal.
- Result: head 2-26 is the most crucial head; ablating the top head raises ASR 0.04 -> 0.64 (Llama-2, template, undifferentiated attention).
- Overlap: none with our neurons. Their top head is early (layer 2), ours lead writer is L19 h31 (different model).
- Does our tool: no.

### Safety Alignment Should Be Made More Than Just A Few Attention Heads (Huang et al., 2025)
- https://arxiv.org/abs/2508.19697. Full (method).
- Heads. Llama-2-7B-chat, Llama-3-8B-Instruct, Qwen-7B-Chat, Qwen2-7B-Instruct. No Qwen3.
- Method: score head = |head output . r| / |r| at last token, ablate top n. One-shot (DFA onto the refusal direction). AHD training spreads safety.
- Result: ablating about 50 heads breaks refusal; critical heads sit in middle to upper layers.
- Overlap: loose match (attention matters, mid-late). No shared units.
- Does our tool: no.

### Suppressed Safety Features / CAP (Swain & Dutta, 2026)
- https://arxiv.org/abs/2610.05541. Full (method).
- Transcoder features (PLTs, mwhanna/qwen3-8b-transcoders, 163,840 per layer). Includes **Qwen3-8B**, plus Gemma-2-2B, Gemma-3-4B-IT, Qwen3-1.7B, Llama-3.2-1B.
- Method: filter features by refused-vs-benign activation (Cohen's d), clamp to zero to validate; CAP = encoder alignment x suppression (negative attribution edges) x safety criticality. One hop of upstream suppressors, not a recursive circuit.
- Results: Qwen3-8B 42 of 50 candidates flip at least one refusal (84%), peak SC 0.538. Its top-10 by CAP are L29-L35 (L35/F133412, L31/F97078, L35/F113160, ...). DIM AUROC on Qwen3-8B reported as 0.453.
- Overlap: same model, different layers and units. Their features are downstream of our root (L21). No contradiction: late layers gate refusal behaviour; our circuit is how the signal at L21 is built.
- Does our tool: no.
- What they would say: we only see active units; suppressed ones are invisible; no ablation.

### ASGuard (Park et al., ICLR 2026). https://arxiv.org/abs/2509.25843. Abstract only.
- Attention heads for tense jailbreak via circuit analysis, channel-wise activation scaling, four LLMs (Qwen2.5-7B per papers.md, unverified). No neurons. Does our tool: no.

### Refusal Falls off a Cliff (Yin et al., 2025). https://arxiv.org/abs/2510.06036. Abstract only.
- Linear probes across token positions and causal head ablation in reasoning models; ablating 3% of heads drops ASR below 10%. Does our tool: no.

### Chain-of-Thought Hijacking (Zhao et al., 2025). https://arxiv.org/abs/2510.26418. Abstract only.
- Probing, attention patterns, interventions: long benign reasoning dilutes refusal signal. Matches "attention carries harm" loosely. Does our tool: no.

### Detection Is Cheap, Routing Is Learned (Frank, 2026). https://arxiv.org/abs/2603.18280. Abstract only.
- Direction probes and ablation on political censorship, nine open models. No circuit. Does our tool: no.

### Any-Depth Alignment (Zhang et al., 2025). https://arxiv.org/abs/2510.18081. Abstract only.
- Alignment concentrated in assistant header tokens (Llama, Gemma, Mistral, Qwen, ...). Consistent with our reading at a template token. Does our tool: no.

### Tool Mediation Alters Refusal Mechanisms (Rodriguez et al., 2026). https://arxiv.org/abs/2609.35117. Abstract only.
- Representation geometry and neuron-level analysis, several open models. Harm stays encoded; conversion to refusal differs. Late-MLP detail is from papers.md, not in abstract. Does our tool: no (abstract shows no recursive tracing).

### Mechanistic Understanding of DPO and Toxicity (Lee et al., ICML 2024). https://arxiv.org/abs/2401.01967. Abstract only.
- GPT2-medium, MLP toxic vectors bypassed by DPO. Toxicity, not refusal. Does our tool: no.

### Crosscoder sparsity artifacts (Minder et al., NeurIPS 2025). https://arxiv.org/abs/2504.02922. Abstract only.
- Gemma-2-2B base vs chat crosscoder; finds refusal latents. No tracing. Does our tool: no.

## Circuit tracing methods

### Circuit Tracing / attribution graphs (Ameisen et al., 2025)
- https://transformer-circuits.pub/2025/attribution-graphs/methods.html. Full (method, pruning, limitations).
- Cross-layer transcoder features, all positions, per prompt. 18-layer research model and Claude 3.5 Haiku.
- Recursive backward graph. Edge A = a_s w_{s->t}, with attention patterns, norm denominators and nonlinearities frozen; error nodes; influence-based pruning (default keeps 0.8: completeness 0.70, 55 nodes in one example); perturbation validation (graph influence vs ablation effect Spearman 0.72).
- Versus ours: per-target edge, per prompt. Ours is mean-difference, layer-wide ranking.
- Refusal: companion Biology paper (not in this list); this page reports a general "harmful requests" feature formed in finetuning, and a jailbreak where error nodes block tracing.
- They would say: check interventions; show what is unexplained.
- Does our tool: partly (recursive fine-grained graphs), not neurons, not from difference in means.

### ACDC (Conmy et al., NeurIPS 2023). https://arxiv.org/abs/2304.14997. Full (method).
- Edges between heads/MLPs (any chosen granularity). GPT-2 small, toy models. Recursive output-to-input pruning by activation patching with corrupted activations; keeps edge if KL rises >= tau. 68 of 32,000 edges for greater-than.
- Causal, expensive. Versus ours: we have no patching. Refusal: no. Does our tool: partly (greedy recursive), no.

### Edge Attribution Patching (Syed et al., 2023). https://arxiv.org/abs/2310.10348. Full (method).
- Edge score (e_corr - e_clean)^T dL/de; one forward/backward pair; top-k edges. GPT-2 small tasks. Beats ACDC on AUC. Scores correlate weakly with true patching (R^2=0.27, slope 0.531, docstring).
- Versus ours: with corrupted = harmless mean and L = target pre-activation, this is the per-target version of our edge. Refusal: no. Does our tool: partly.

### EAP-IG, Have Faith in Faithfulness (Hanna et al., COLM 2024). https://arxiv.org/abs/2403.17806. Full (method, results).
- EAP with integrated gradients (m=5); argues circuits must be scored by faithfulness, not overlap. GPT-2 small (larger replications in appendix).
- For us: a faithfulness test of the cutoff (patch everything outside the circuit) is the missing evaluation. Refusal: no. Does our tool: no.

### Sparse Feature Circuits (Marks et al., ICLR 2025). https://arxiv.org/abs/2403.19647. Full (method).
- SAE features + error nodes; Pythia-70M, Gemma-2-2B. Node and edge indirect effects by AtP/IG, thresholded; faithfulness and completeness by mean ablation.
- Majority of performance: about 100 (Pythia) / 500 (Gemma-2-2B) features vs about 1,500 / 50,000 neurons.
- For us: they would say neurons are the wrong basis. Compare our root needing about 260 units vs 10-20 for deep nodes. Refusal: no. Does our tool: partly.

### Transcoders Find Interpretable LLM Feature Circuits (Dunefsky et al., NeurIPS 2024). https://arxiv.org/abs/2406.11944. Full (method).
- Transcoder features + heads; GPT2-small, Pythia-410M/1.4B. Recursive greedy path finding from a target feature: keep top N paths, L steps. Edge = activation x (decoder . encoder), through attention: score x (W_OV^T f_enc . x_source).
- Versus ours: closest algorithm. Differences: per-target encoder dot product, single prompt, features, goes through attention to source tokens.
- Refusal: no. Does our tool: partly.

### circuit-tracer library (Hanna & Piotrowski, 2025). https://github.com/decoderesearch/circuit-tracer. README only.
- Implements Ameisen-style graphs. Lists per-layer transcoders for Qwen3 0.6B-14B, including **Qwen3-8B** (mwhanna/qwen3-8b-transcoders). README shows no refusal application.
- Off-the-shelf baseline: run it on our prompts and look for L14-L21 structure. Does our tool: partly.

### AtP* (Kramar et al., 2024). https://arxiv.org/abs/2403.00745. Abstract only.
- Fixes attribution-patching false negatives (includes attention saturation); compares on node localization. Refusal: not mentioned.

### Path Patching (Goldowsky-Dill et al., 2023). https://arxiv.org/abs/2304.05969. Abstract only.
- Formalism to test hypotheses on paths; induction heads, GPT-2. The natural causal test for our links. Refusal: not mentioned.

## Overlap with our neurons
- None of the 26 papers (at the depth read) reports mlp L21 #9986, L20 #9706, L19 #4093, L15 #1889 or L14 #7924.
- No paper read confirms or contradicts "late MLPs write refusal" at our layers. Swain's Qwen3-8B transcoder features are at L29-L35.
