# Reader A notes: refusal circuits (19 papers)

Read depth key:
- FT-sel: full text downloaded (read_a/dl/), method/results read by section and keyword search, not cover to cover.
- ABS: abstract only.
Ours = L14 #7924, L21 #9986, L19 #4093, L20 #9706, L15 #1889, attn L19 H31. None of these appears in any paper text I searched (figures/images not searched).
Qwen3-8B is used by: Frank, Nguyen, Weng, Cheng, Circuit Oracle (mentions; its refusal test is Qwen3-4B).
The LessWrong post by narang99 is not among these 19 and is not counted.

## 1. From Detection to Refusal (Chu et al., 2026) FT-sel
https://arxiv.org/abs/2609.00051
- Units: harmful-detection heads, refusal heads, safety MLP neurons. Models: LLaMA3-8B, LLaMA2-7B, Mistral-7B, Guanaco-7B, Qwen2.5-7B, Qwen3-4B. No Qwen3-8B.
- Method: heads found by attention to the differing tokens; refusal heads and neurons by one-shot projection of writes onto a refusal direction. Zeroing top 1-5% heads / 1-3% neurons; patching detection heads; weight scaling. One-shot, not recursive.
- Positions: attention from the last token [-1]; refusal direction and neuron contributions averaged over generated tokens.
- Results: patching detection heads explains forward / backward share of refusal-head gap: Qwen3 19.5 / 59.8%, Qwen2.5 31.3 / 51.5%, LLaMA3 0.7 / 18.2%.
- Overlap: no shared units. Agrees in outline: attention brings harm signal, later components write refusal.
- They do, we don't: ablation, patching, six models, GCG/ADV-LLM robustness, safety/utility evals.
- Does what we do: no.

## 2. How Alignment Routes (Frank, 2026, v6) FT-sel (main text sections 1-4.1 read)
https://arxiv.org/abs/2604.04385
- Units: attention heads; MLP as whole layers. Qwen3-8B, Phi-4-mini, Gemma-2-2B (+9 screened).
- Method: logit DLA, directional intervention, interchange, gate knockout. Not recursive.
- Position: DLA at last prompt token; interchange over all prompt positions.
- Qwen3-8B: detection forms L15-16; gate L17.H17 (nec 1.13%, suff 0.34% of NLL gap; <1% output DLA); amplifiers L22.H7 (8.8% of gap), L22.H4, L23.H2. MLPs ~23% of direct attribution (~61% on single-topic prompts); not decomposed into features.
- Overlap: match on layer window (15-23). No L19 H31 mentioned. Partial tension: they say gate attends to content tokens, amplifiers to template tokens. Their direction is refusal-minus-answer logit / own probe, not ours.
- They do, we don't: causal tests, attention heads causally, other models, cipher jailbreak.
- Does what we do: no. Their undecomposed MLP pathway is exactly our gap.

## 3. Safety Fragility Is a Routing Problem (Bach et al., 2026) FT-sel (PDF, intro through sec 3.4 + App. J excerpt)
https://arxiv.org/abs/2612.29802
- Units: attention heads (full ablation screen). SmolLM2-1.7B, Llama-3.1-8B, Gemma-2-9B; appendix Llama-2, Qwen-2.5-7B/14B. No Qwen3.
- Method: single-head zero ablation on ASR, output swaps, attention blocking, weight noise, gate-training. One-shot.
- Positions: detection at instruction tokens; gate reads chat-template tokens after the user message.
- Results: gates SmolLM2 L21H23, Llama-3.1 L12H6 (attribution rank 49; L10H27 without prefill). Top-DLA head never necessary. Blocking attention to template tokens: ASR +0.175 (SmolLM2), +0.085 / +0.115 (Llama-3.1); blocking to instruction tokens +0.015 n.s. Qwen-2.5-7B has no routing gate (routing score near zero; first-layer heads detect harm).
- App. J: a single neuron (Kazemi et al. 2026) one layer before the Llama-3.1 gate, at end-of-turn token, detects harm and drives the gate's attention (0.72 -> 0.24 when pinned).
- Overlap: supports "attention carries harm info"; nuance: heads read harm already summarised at template tokens, not at instruction tokens. Warns that attribution ranking != causal necessity: applies to our untested greedy ranking.
- Does what we do: no.
- Follow-up paper not on list: Kazemi et al. 2026, "A single neuron is sufficient to bypass safety alignment".

## 4. Attention Sees, MLP Refuses (Weng et al., 2026) FT-sel
https://arxiv.org/abs/2610.13078
- Units: per-layer attention update and MLP update (modules). 18 base/instruct pairs incl. Qwen3-8B.
- Method: linear probe AUC for harm; refusal-token readout for writing; attention patching with downstream MLP restoration. One-shot.
- Position: assistant_start / answer_start (end of template).
- Results: harm more decodable from attention (early); late MLPs write refusal. Qwen3-8B non-reasoning windows: attention P = layers 18-21, MLP D = 21-23 (frozen config); a second rule gives P=16-19, D=19-23. Restoring clean MLPs blocks 65% / 69% of attention-patch effect; matched held-out MLP restore 79.4% vs attention -34.6%.
- Overlap: match. D=19-23 covers our L19-21 chain; refusal in mid-late layers.
- They do, we don't: causal restoration, base vs instruct, many models, jailbreak/over-refusal routing.
- Does what we do: no (no neurons or heads).

## 5. Beyond Shallow Alignment (Nguyen et al., 2026) FT-sel
https://arxiv.org/abs/2609.03887
- Units: MLP blocks and heads. Their OWN fine-tunes (SFT, Ra-SFT, ORPO) of base Llama-3.1-8B, Gemma-2-9B, Qwen3-8B; not the released Qwen3-8B instruct.
- Method: layer activation patching, attribution patching, then patching of top-5 layers / top-K heads. One-shot.
- Position: prompt boundary.
- Qwen3-8B: MLP-dominant; top-1 component L32 MLP (SFT, ORPO), L31 MLP (Ra-SFT; -0.36 suppresses). Top head L31 H11 (+0.19) below L32 MLP (+0.48). Refusal-direction magnitude peaks layers 22-30 (SFT, ORPO).
- Overlap: contradicts/differs: their key MLPs are L31-32, direction peaks later than our layer 22. Different checkpoints, so not a direct contradiction. We only trace upstream of L21, so L31-32 is outside our scope.
- Does what we do: no.

## 6. Refusal in LMs with SAEs (Yeo et al., 2025) FT-sel
https://arxiv.org/abs/2505.23556
- Units: residual SAE features. Gemma-2-2B (dir layer 15), Llama-3.1-8B (dir layer 11).
- Method: cosine preselect (10/layer) + attribution patching with IG; K=20; clamping. Upstream harm features -> refusal features: one extra hop, not a full recursion.
- Positions: scores averaged over all tokens; refusal features peak on end-of-prompt chat special tokens.
- Overlap: agrees refusal features live at template tokens. No unit overlap.
- They do, we don't: behaviour-level causal tests, coherence/GSM8K checks, jailbreak-suffix analysis.
- Does what we do: partly (upstream of refusal, but SAE features, ~1 hop).

## 7. Component and Dimension Sparsity (Siu et al., 2026) FT-sel
https://arxiv.org/abs/2610.06903
- Units: attention and MLP layer outputs, residual dimensions. Qwen3-4B, Mistral-Small-24B, Phi-4-mini, Gemma-2-2B.
- Method: greedy elimination of component steering; linear attribution to r. One-shot.
- Position: last post-instruction token for the direction; interventions on all.
- Results: 28-48% of upstream components keep 88-101% of effect. Qwen3-4B: 28.2%. Attention components make the largest individual contributions to r.
- Overlap: agrees attention matters a lot upstream; "sparse" at module level only.
- Does what we do: no.

## 8. From Trait Vectors to Circuits (Miro Lopez-Feliu et al., 2026) FT-sel
https://arxiv.org/abs/2609.22224
- Units: attention outputs and MLP outputs (edges). Qwen2.5-7B-Instruct. Refusal direction at layer 15.
- Method: edge scoring, reconstruction (upstream of vector) + transmission circuits, ablate and restore. Graph-based, not neuron recursion.
- Positions: all prompt tokens.
- Results: 699 of 260,956 upstream edges (0.268%) reconstruct the layer-15 refusal coordinate.
- They do, we don't: faithfulness with ablation/restore, held-out behaviour.
- Does what we do: partly (traces upstream of a diff-in-means direction, module level only).

## 9. What Drives Representation Steering (Cheng et al., 2026) FT-sel
https://arxiv.org/abs/2604.08524
- Units: attention/MLP modules, edges, heads. Gemma-2-2B, Llama-3.2-3B, Qwen3-8B (non-thinking).
- Method: multi-token EAP-IG; circuits DOWNSTREAM of the steering layer.
- Qwen3-8B DIM vector chosen at layer 20, position -8 (same token as ours, -8; layer 20 vs our 22).
- Results: ~8% of edges (16,100 / 195,865) recover 85%; freezing attention scores costs only 8.83% (average over models); effect goes through OV, MLPs, hardly Q/K. Appendix logit-lens heads include L20H9, L20H10, L22H4, L22H6, L23H3, L35H2; L35H2 can only be Qwen3-8B (inferred, table model labels unverified). No L19H31.
- Relevance to our open puzzle: OV matters, QK can be frozen -> split attention writer over source positions with fixed weights.
- Does what we do: no (downstream, not upstream).

## 10. Beyond I'm Sorry (Prakash et al., 2025) FT-sel
https://arxiv.org/abs/2509.09708
- Units: residual SAE features. Gemma-2-2B-it, Llama-3.1-8B-Instruct.
- Method: features near refusal direction, greedy filtering until refusal flips, factorization machine for interactions. Not a layered trace.
- Position: final prompt position.
- Results: 110 features (Llama), 2,538 (Gemma) after pruning; dormant redundant features.
- They do, we don't: behavioural flips, redundancy/backup analysis.
- Does what we do: no.

## 11. CRaFT (Kim et al., 2026) FT-sel (light)
https://arxiv.org/abs/2604.01604
- Units: cross-layer transcoder features. gemma-3-1b-it, Llama-3.2-1B-Instruct.
- Method: attribution graph to output logits, multi-hop influence ranking, steering. Features max-pooled over positions.
- Overlap: none (other models). Does what we do: partly (multi-hop graph, but CLT features and logit target).

## 12. JailbreakLens (He et al., 2024) FT-sel (light)
https://arxiv.org/abs/2411.11114
- Units: heads and MLP layers. Llama2-7B/13B, Llama3-8B, Vicuna.
- Method: probes, attribution to refusal/affirmation score, ablation; one-shot.
- Results: Llama2-7B refusal head L21H14, affirmation head L26H04, L22 MLP safety layer.
- Overlap: none. They do: jailbreak analysis. Does what we do: no.

## 13. Circuit Oracle (Kabir et al., 2026) FT-sel (light)
https://arxiv.org/abs/2611.00420
- Units: transcoder features in attribution graphs; LLM agent reads them. Refusal test on Qwen3-4B (not 8B).
- Results: refusal suppression judge score 0.804 vs 0.825 for diff-in-means; beats it only with best of 5.
- Does what we do: partly (generic graph tool, different units).

## 14. Internal Attribution Graphs for Jailbreaks (Wagle et al., 2026) FT-sel (light)
https://arxiv.org/abs/2607.07903
- Units: transcoder latent features; paired clean/attacked graphs. Llama-2-7B.
- Result: zero-ablating top-3 emerged features failed (negative result). Only 4 successful attacks studied.
- Overlap: none. Does what we do: no/partly.

## 15. Biology of a LLM (Lindsey et al., 2025) FT-sel (refusal and jailbreak passages)
https://transformer-circuits.pub/2025/attribution-graphs/biology.html
- Units: CLT features; Claude 3.5 Haiku. Pruned attribution graph from refusal token "I", supernodes, interventions.
- Results: harmful-request features -> "should refuse" -> "say I"; human/assistant context gives default refusal. Jailbreak case: missing attention-pattern circuits limit the explanation.
- Overlap: conceptual. Attention patterns frozen, so same open attention problem.
- Does what we do: partly (recursive feature graph, not neurons, not diff-in-means target).

## 16. Features Causally Upstream of Refusal (Lee, Breck, Arditi, 2025) FT-sel
https://www.lesswrong.com/posts/Zwg4q8XTaLXRQofEt
- Units: SAE latents, Gemma-2-2B-it; direction layer 15, last token.
- Method: gradient of refusal projection dotted with SAE decoder, summed over all prompt tokens; steering check on 3 prompts. One hop.
- Overlap: closest in intent. Does what we do: partly (upstream of diff-in-means; SAE latents, one hop).

## 17. Struggle Between Continuation and Refusal (Deng et al., 2026) ABS
https://arxiv.org/abs/2603.08234
- Heads; path patching; safety vs continuation heads; continuation jailbreak. Qwen2.5-7B appears in the text. Does what we do: no.

## 18. Prefill Jailbreak (Kwon, 2026) ABS
https://arxiv.org/abs/2607.14147
- Refusal is decided in the early response window; harm stays decodable under attack; no single direction/component is a clean handle. Qwen 1.5-14B class. Does what we do: no.

## 19. Universal Refusal Circuits (Cristofano, 2026) ABS
https://arxiv.org/abs/2601.16034
- Transfers ablation trajectories across 8 model pairs; no component tracing despite the word "circuit". Does what we do: no.
