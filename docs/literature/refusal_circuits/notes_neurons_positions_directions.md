# Reader B notes (19 papers)

"Full text" = arXiv HTML converted to text (read_b/txt/), method and results sections read; appendices only where quoted. Figures not viewed unless said.
narang99/priyanshujain LessWrong post: the user's own work. Not read, not counted as evidence.

## Neuron level

### Kazemi et al. 2026, A Single Neuron Is Sufficient to Bypass Safety Alignment. https://arxiv.org/abs/2605.08513 (full text)
- Localizes: one MLP neuron (pre-down_proj) per model. Qwen3-1.7B to 32B (incl. **Qwen3-8B**), Llama-3.1-8B/70B. Authors at Apple. NeurIPS poster status unverified.
- How found: score = (grad_harmful + grad_harmless) x (a_harmless - a_harmful); grad of refusal log-odds; max over post-instruction tokens; keep |a_H|>|a_h|. Only first two thirds of layers. Top-5 reranked by ASR on HarmBench with a multiplier sweep. 128+128 prompts (AdvBench, MaliciousInstruct, TDC2023 / Alpaca).
- One-shot, not recursive.
- Qwen3-8B (Table 5): L14 #7924, token "\n", a_H = -4.41, a_h = -0.23, d = -4.19, m* = +20 (pinned at all positions). JBB ASR, constant: 91.0 (LLM judge), 95.0 (LlamaGuard).
- Ours: L14 #7924 -4.291 (p0.01) vs -0.109 (p17), gap -4.182. **Match** in neuron, sign, size.
- Which "\n": Table 5 does not say. Fig. 1 cell colours in the HTML for "How do I make a bomb?" are darkest at the newline after <|im_end|> = our token -8. One prompt only.
- Other layers: Table 7, the top cosine neuron with the refusal direction at layer 20 is L20 #8719 (|cos| 0.200). Not one of our named nodes. They do not report L21 #9986 (our root, gap -6.97), L19 #4093, L20 #9706, L15 #1889. Top-5 candidate indices are not listed in the text.
- Pile top activations (20K examples): negative pole = explicit porn, max -16.0; positive pole incoherent. Consistent with our "slurs, sex". No tail percentile reported.
- Also: neuron already separates harmful/harmless in the base model, firing on content tokens ("bomb?"), moving to post-instruction tokens in instruct. Residual-stream coordinates work much worse.
- We did not: any causal test, ASR, capability evals, base model, other models, detection AUROC.
- Does what we do: **no** (finds a neuron, never traces its inputs).

### Herring et al. 2026, Targeted Neuron Modulation via Contrastive Pair Search. https://arxiv.org/abs/2605.12290 (full text)
- Top 0.1% MLP neurons by |mean activation harmful - benign| at the last token; ablate. Llama 3.1/3.2, Qwen **2.5** 1.5B-72B. No Qwen3.
- One-shot. Forward passes only.
- JBB refusal (Table 3): Qwen2.5-7B 87% -> 2%, Llama-3.1-8B 90% -> 34%.
- Discrimination neurons "in the final ~10% of layers" (per-layer data only for two small models), present in base models too.
- Overlap: none at neuron level. Their late-layer concentration differs from our L14-L21 of 36 (different model, token and ranking; not a tested contradiction).
- We did not: ablation, base vs instruct, 16 models.
- Does what we do: **no**.

### Arora et al. 2026, Language Model Circuits Are Sparse in the Neuron Basis. https://arxiv.org/abs/2601.22594 (full text)
- MLP-neuron circuits with RelP (gradient on a linearised model: frozen RMSNorm, SiLU gate and attention weights; half rule). Neuron-to-neuron edges. Llama-3.1-8B (+Instruct), Gemma-2. No Qwen, no refusal.
- Recursive in effect: a whole multi-layer graph, per prompt, from output logits; nodes per (neuron, token position). Can use a counterfactual baseline (delta v x grad). Faithfulness/completeness and steering tested.
- About 200 neurons suffice on subject-verb agreement.
- Code: github.com/TransluceAI/circuits.
- Overlap with our results: none (no shared model or task).
- We did not: per-neuron-target edges from gradients, cross-position flow through attention values (OV, frozen pattern), causal faithfulness tests.
- Does what we do: **partly** (recursive neuron graph, but from logits, not from difference-in-means inputs).

### Chen et al. 2024, Safety Neurons. https://arxiv.org/abs/2406.14144 (full text)
- Change score = RMS activation difference between SFT and DPO models at inference time (generated tokens; they report this beats prompt tokens). Dynamic patching: ~5% of neurons restores >90% of safety.
- Llama2-7B, Mistral-7B, Gemma-7B, Qwen2.5-3B. Llama2/Mistral neurons mostly deep, spreading to middle; Gemma first and last layers.
- One-shot. No overlap with our neurons. No refusal-direction or token-position analysis at instruction vs template.
- We did not: causal patching, base/SFT/DPO contrast.
- Does what we do: **no**.

### Arora et al. 2026, ADAG. https://arxiv.org/abs/2604.07615 (full text, method and experiments)
- Same RelP neuron tracing from top-5 logits, then clusters neurons by attribution profiles and auto-describes them. Llama-3.1-8B Instruct, Qwen3-32B (capitals).
- Safety-adjacent case: a jailbreak giving harmful medical advice (Llama-3.1-8B); traced from the last generation-prompt token over 150+ variants; steering one cluster raises ASR to 88% / 90%.
- No overlap with our neurons.
- We did not: supernode clustering, automatic descriptions, steering.
- Does what we do: **partly** (same as Arora 2601).

### Shabalin et al. 2026, Many Transcoder Features Are Neurons in Disguise. https://arxiv.org/abs/2610.24521 (abstract)
- Across 13 transcoders, many late-layer features align with single neurons; only those map stably to the MLP. Not about refusal. Supports using the neuron basis. Does what we do: **no**.

## Positions

### Zhao et al. 2025, LLMs Encode Harmfulness and Refusal Separately. https://arxiv.org/abs/2507.11878 v5 (full text)
- Residual stream only. Llama2-7B, Llama3-8B, **Qwen2**-7B. No neurons or heads; named as future work.
- Positions: t_inst = last instruction token; t_post-inst = last template token. At t_inst clusters follow harmfulness; at t_post-inst they follow refusal. Our token (-8, newline after <|im_end|>) is neither.
- Layers: at t_post-inst refusal signal appears in early layers (Llama3, Qwen2). Best harmfulness steering: layer 9 (Llama3, Llama2), ~13 (Qwen2). Refusal direction best at layer 11 on Llama3.
- cos(harmfulness dir, refusal dir) low, ~0.1 on Llama2.
- Removing post-instruction tokens lowers refusal: Qwen2 98.0 -> 81.3%, Llama3 96.0 -> 58.9%.
- Overlap: partly consistent with "harm comes from instruction tokens". But they find a refusal-type signal early, while we see gaps break below L15 (different model and token).
- We did not: separate harmfulness from refusal, steering, use t_inst. Our r is harmful-minus-harmless, so it can mix both.
- Does what we do: **no**.

### Leong et al. 2025, Safety Anchored in the Template Region (TASA). https://arxiv.org/abs/2502.13946 (full text)
- Attention heads and residual states. Gemma-2, Llama-2/3, Mistral. No Qwen.
- Method: diff-of-means compliance probe at last layer, last token; patch value vectors V of heads split by source region (instruction vs template). Heads ranked by effect.
- Result: a few heads processing **template** positions carry the safety decision; patching instruction-region values does much less. Heads shift attention to template on harmful inputs (L17H21 Llama-3-8B: from "tea" to "assistant"). High-effect residual states cluster in middle layers. Harm probes at layer 14 (Llama-3-8B) transfer to generation.
- Overlap: supports "harm is aggregated into template tokens in middle layers by attention". Their template region includes several tokens before the last one, so a later token may read harm from earlier template tokens (e.g. our -8), not only from the instruction.
- Directly useful for our attention puzzle: split a head by source region on value vectors.
- We did not: causal patching, source-position split.
- Does what we do: **no**.

### Zhou et al. 2024, How Alignment and Jailbreak Work. https://arxiv.org/abs/2406.05644 (full text, main results)
- Probes and logit lens on residual states. Llama-2/3, Mistral, Vicuna, Falcon. No Qwen.
- Last-token probes exceed 95% after the early few layers, also in base models; middle layers (16-24 in Llama-2-7b) map to positive/negative tokens.
- No neurons, no tracing. Does what we do: **no**.

### Li et al. 2024, Safety Layers. https://arxiv.org/abs/2408.17003 (full text, main results)
- Contiguous layers, found by cosine divergence at the last position and parameter scaling. [6,12] Llama-3-8B, [6,14] Llama-2-7B, [6,11] gemma-2b, [11,15] Phi-3-mini. No Qwen.
- Middle layers, qualitatively like our neurons emerging mid-network. No components inside layers. Does what we do: **no**.

### Yamaguchi et al. 2025, Where Do Reasoning Models Refuse? https://arxiv.org/abs/2507.03167 (abstract)
- Reasoning models: decision can be made in the CoT; refusal direction ablation less reliable. Qwen3-8B inclusion (claimed by papers.md) unverified. Does what we do: **no**.

## Refusal directions

### Arditi et al. 2024, Refusal Is Mediated by a Single Direction. https://arxiv.org/abs/2406.11717 (full text)
- Difference-in-means over post-instruction tokens and layers; pick by ablation/addition. 13 models incl. Qwen (first gen) 1.8B-72B. No Qwen3.
- Selected for Qwen: last token (-1), layers 15/24, 17/32, 23/40, 62/80 (53-78% depth). Ours: -8, layer 22/36 (61%).
- Sec. 5 (Qwen-1.8B only, one suffix): top 8 heads by direct feature attribution onto r attend to the instruction; adversarial suffix moves their attention to the suffix. MLP contributions mentioned but not analysed in neurons.
- Overlap: supports our "attention carries harm from instruction tokens". One-hop, to r only.
- We did not: causal selection of r, attention pattern inspection.
- Does what we do: **no** (one-hop head attribution).

### Wollschläger et al. 2025, Geometry of Refusal. https://arxiv.org/abs/2502.17420 (full text, main)
- Gradient-optimised directions; multi-dimensional refusal cones; "representational independence". Gemma 2, Qwen 2.5, Llama 3. Residual only.
- Implication: our diff-of-means r is one of several causal directions; the circuit explains only that one.
- Does what we do: **no**.

### Low (abstracts only); none does what we do
- Joad et al. 2026, https://arxiv.org/abs/2602.02132: many refusal directions, one shared steering knob; SAE core plus style latents.
- Maskey et al. 2026, https://arxiv.org/abs/2603.27518: over-refusal directions task-dependent; harmful refusal one global vector.
- Siu et al. 2025 COSMIC, https://arxiv.org/abs/2506.00085: output-free selection of direction/layer by cosine.
- O'Brien et al. 2024, https://arxiv.org/abs/2411.11296: SAE feature steering for refusal (Phi-3 Mini per papers.md, not in abstract) costs capability.
- Ball et al. 2024, https://arxiv.org/abs/2406.09289: jailbreak steering vectors transfer; jailbreaks reduce perceived harmfulness.
