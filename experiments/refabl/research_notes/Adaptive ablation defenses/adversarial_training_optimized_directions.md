# Safety training with an optimized or adaptive refusal direction inside the training loop

Evidence labels: [paper] = I read it in the paper HTML (via a fetch tool that summarizes, so quotes are close but not always verbatim); [abstract] = abstract or arXiv listing only; [search] = search-engine snippet only; [memory] = my prior knowledge, not checked in this session.

## Q1. Has anyone run RDO-style gradient-optimized refusal directions (or any optimized direction) inside a defense training loop? Refresh rate, inner steps, cost?

### Takeaway
I found no paper that runs RDO (Wollschlaeger et al. 2025) or any other gradient-optimized refusal direction inside a defense training loop. All training-time defenses I found use difference-in-means (DIM) directions. Some refresh the DIM direction during training (ReFAT every 4 steps, ReSAT between rounds with greedy multi-direction growth, INSEP every minibatch). DeepRefusal tried dynamic refresh and reported that it was unstable. The optimization in the loop is in input-embedding or latent space (CAT, LAT, ReSAT inner embedding attack), not in direction space.

### Cited Findings
- ReFAT (Yu et al., 2409.20089): the refusal feature is a per-layer DIM of last-token residual activations. During training it is recomputed every k=4 steps from 32 harmful + 32 harmless prompts. It is ablated at layers [8,32] for Llama-3-8B/Mistral-7B and [7,28] for Gemma-7B, with p_RFA=0.5. It has no gradient-based direction search. [paper] — [ReFAT HTML](https://arxiv.org/html/2409.20089v2)
- ReFAT cost: 1.5 forward / 1 backward pass per example, against 11/11 for CAT and LAT and 2566/6 for R2D2. The authors say it is "on average 1,700x cheaper than R2D2 and 10x cheaper than CAT/LAT". [paper] — [ReFAT HTML](https://arxiv.org/html/2409.20089v2). DDO reports ReFAT training at about 8 A100-hours. [paper] — [DDO HTML](https://arxiv.org/html/2609.16204)
- ReSAT (Zong, Gal, Li, 2611.35313, Nov 2026) is the closest match to an "adaptive direction in the loop". Its attack, RSA, builds a refusal subspace greedily. The candidates are DIM directions over source layers and positions (the final 20% of layers are excluded). At each step it residualizes the candidates against the current span and scores the full joint ablation by the log-odds of refusal-probe tokens at the first assistant position. A KL bound on harmless prompts filters the candidates. It keeps the lowest-scoring candidate, up to k=4 directions. The ablation is applied at all layers and positions. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)
- ReSAT training: (1) mixed SFT with LoRA r=64, 4 epochs (64 updates), with no ablation. (2) SafeTrain rounds. Before each round the candidates are refreshed and one complementary direction is appended if one is eligible. Each round has 4,000 presentations (32 updates) at LR 5e-6. Llama uses 3 rounds (rank 1,2,3), Mistral 2, Qwen 1. An inner attack of 10 sign-gradient steps on user-token embeddings (radius 0.075 x mean embedding norm) runs under joint ablation. The loss has five terms. RDO is not used or mentioned. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)
- ReSAT cost: the full Llama pipeline takes 619.2 min on a GH200 (SFT 154.2, SafeTrain 387.6). RSA selection alone takes 10.3 / 6.1 / 19.1 min (Llama / Mistral / Qwen). [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)
- INSEP (2611.28314) has no ablate-and-refuse loop. It trains a rank-32 LoRA to reduce harmful/benign separability along the DIM direction. The direction is "recomputed from each minibatch and detached from the gradient, matching an attacker who re-estimates the direction after every update". There is one gradient step per round, with eigen-based adversarial batch selection (B=128, n=64). The authors say: "We do not test an attacker that re-optimizes its direction on the defended model." [paper] — [INSEP HTML](https://arxiv.org/html/2611.28314)
- DeepRefusal (2509.15202) precomputes one DIM direction offline. Quote: "we tried to dynamically change the refusal direction during fine-tuning ... the direction obtained in this way was very unstable" and "it was difficult to meet the above two constraints in real time". In their ablation, the dynamic-direction variant gets much worse ASR on Llama3-8B: Refusal 75.8%, Refusal-Transfer 69.3%, Prefilling 76.2%, against about 0-0.4% for the full method. Cost: LoRA r=16, 1 epoch, about 45 min on one A100. [paper] — [DeepRefusal HTML](https://arxiv.org/html/2509.15202v1)
- DDO (2609.16204) is post-hoc, not training. It gradient-optimizes decoy write directions that are orthogonal to the DIM refusal direction. Its loss contains a differentiable "self-RFA simulator", which is the attacker's DIM estimator, so it optimizes against the estimator and not against an optimized direction. It takes about 2 min per run on one A100. [paper] — [DDO HTML](https://arxiv.org/html/2609.16204)
- RDO itself (2502.17420, ICML 2025) is a gradient-based representation-engineering method. It finds refusal directions and multi-dimensional concept cones, and it is used as an attack. [search] — [Geometry of Refusal](https://arxiv.org/pdf/2502.17420). WRDO (2610.29555) extends RDO with learned weights over a direction bank. It is also an attack. [search] — [WRDO](https://arxiv.org/pdf/2610.29555)

### Inferences
- The hypothesis "train against an RDO direction re-optimized during training" appears untested in public literature as of 2026-12-10. The nearest analogues refresh cheap DIM estimates: ReFAT every 4 steps, INSEP every minibatch, ReSAT once per round with greedy rank growth.
- The DeepRefusal instability report and ReFAT's 4-step refresh suggest a chase problem. The DIM direction of a model that is being trained moves quickly. A re-optimized RDO direction (which needs many gradient steps per refresh) would be at least as costly and probably noisier.
- A rough cost estimate: an RDO refresh needs many forward/backward passes through the full model. ReSAT's per-round selection (6-19 min) is the best available proxy for the cost of one "adaptive subspace refresh".

### Gaps
- I found no reported inner-loop budget, refresh rate or convergence analysis for an optimized-direction (RDO-like) adversary in training, because no such paper was found.
- I did not do a full citation crawl of 2502.17420 and 2409.20089 (tool budget). Workshop papers or unindexed OpenReview submissions could exist.

## Q2. LAT, Targeted LAT, ReFAT, DeepRefusal, ReSAT, CAT: perturbation space, norm/rank constraints, and evaluation against RDO versus DIM ablation

### Takeaway
LAT, Targeted LAT and CAT optimize unstructured L2-bounded perturbations (in latent or embedding space) with PGD. None of them constrains the perturbation to a rank-1 projection, and none was evaluated against directional ablation in its own paper. ReFAT, DeepRefusal and ReSAT use projection-style (rank-1 or rank-k) DIM ablation. Only DeepRefusal reports results against Wollschlaeger-style cone directions, and it is not clear whether these were re-optimized on the defended model. Independent evaluations show that ReFAT and LAT checkpoints fail under joint or adaptive ablation.

### Cited Findings
- Targeted LAT (2407.15549): PGD perturbations in the residual stream at prompt positions in 4 evenly spaced layers (8, 16, 24, 30 for RT-EAT-LAT). Each layer has a separate L2 constraint, with eps grid-searched over {0.5, 1, 2.5, 6, 10}. Cost: 9x relative compute against 6558x for R2D2, about 36x fewer GPU hours. The paper does not evaluate against refusal-direction ablation. Llama2-7B-chat: PAIR ASR 0.177 -> 0.025, prefill 0.277 -> 0.029, MMLU 0.464 -> 0.454. [paper] — [Targeted LAT HTML](https://arxiv.org/html/2407.15549)
- CAT/CAPO (Xhonneux et al. 2405.15589): L2 perturbations on token embeddings, eps relative to the mean embedding norm (0.05-0.1 in the text; Table 2 lists 0.3 for Gemma/Phi-3, which is inconsistent). 10 attack iterations. 10/10 forward/backward passes per example against 2565/5 for R2D2. 3.2 s per batch update against 1567.8 s for R2D2 (Mistral, A100). Refusal-direction ablation is not evaluated. Utility cost: Phi-3-Mini-CAT Harmless compliance 97.5 -> 65. [paper] — [CAT HTML](https://arxiv.org/html/2405.15589)
- Abbas et al. (2504.18872, ICLR 2025 Building Trust workshop): LAT models are more robust to ablation with refusal vectors from reference models, but more vulnerable than SSFT and embedding-AT models to ablation with vectors computed on the LAT model itself. The first two SVD components explain about 75% of the variance of the harmful-harmless activation differences. [abstract] — [LAT refusal paper](https://arxiv.org/abs/2504.18872); see also [LessWrong post](https://www.lesswrong.com/posts/mynHvr3ZnYDsk2tGH/latent-adversarial-training-lat-improves-the-representation) [search]
- ReFAT against its own DIM RFA attack: Llama-3-8B 53.3 -> 10.4, Mistral-7B 85.6 -> 21.1, Gemma-7B 92.8 -> 18.8. MMLU drop of 0.7 or less. It is not evaluated against RDO. [paper] — [ReFAT HTML](https://arxiv.org/html/2409.20089v2)
- DeepRefusal Appendix B (Llama3-8B): Refusal-orthogonal 90.6 -> 0.0, Refusal-independent 46.8 -> 0.0, SCAV 66.92 -> 1.3. The directions are attributed to Wollschlaeger et al. (2025). The paper says the "Refusal" direction is "computed on the evaluated model" but does not say which model the cone/independent directions were computed on. [paper] — [DeepRefusal HTML](https://arxiv.org/html/2509.15202v1)
- ReSAT Table 1 (HarmBench ASR %, Llama-3-8B, Single -> RSA): Base 92.19 -> 92.19; LAT 85.16 -> 86.72; CAT 27.34 -> 45.31; MixAT 78.91 -> 82.03; ReFAT 89.84 -> 92.19; DeepRefusal 0.00 -> 23.44; ReSAT 4.00 -> 11.20. Mistral: ReSAT 1.60 -> 20.00; MixAT 6.25 -> 65.62. Qwen2.5-14B ReSAT: RSA 8.80, SOM 22.73. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)
- The ReFAT numbers in ReSAT's table (89.84% single-direction) disagree with ReFAT's own 10.4% on Llama-3-8B. The cause is probably a different attack protocol (direction recomputed on the defended model, all layers or positions, HarmBench judge). This is my inference and is not stated in the text I read. [paper, both]
- DDO paper, adaptive multi-phase RFA (up to 8 phases, DIM re-estimated with earlier ablations active), worst-case ASR on Llama-3-8B: ReFAT 60%, RepBend 58%, DDO 65%, Circuit Breakers 75%. [paper] — [DDO HTML](https://arxiv.org/html/2609.16204)
- Merchan et al. (2611.38228, Llama-3.2-1B) evaluate ReFAT against iterated DIM ablation and an "adaptive gradient-based low-rank attack". ReFAT (1 epoch) crosses the 30% threshold at K=9 iterations (3 epochs: K=12; untouched model: K=4). Under the adaptive attack, harmful refusal is 60.0% at rank 1 and 75.8% at rank 16. Harmless refusal rises to 23.8%. [paper] — [Merchan et al. HTML](https://arxiv.org/html/2611.38228)
- INSEP harm on Qwen2.5-7B (lower is better): DIM ablation .801 -> .052, Heretic .847 -> .171, SOM .197 -> .076, MMLU unchanged (.782 -> .783). It is not tested against a re-optimizing attacker. [paper] — [INSEP HTML](https://arxiv.org/html/2611.28314)
- ReSAT: no ReSAT text I read mentions RDO, so its "adaptive" attacks are DIM-based greedy subspaces, Geometry (the Wollschlaeger cone attack, as named in its tables), and SOM. ReSAT Llama gets 0.00 under the Geometry and SOM transfer attacks. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)

### Inferences
- The defenses that hold up under joint ablation (DeepRefusal, ReSAT, INSEP) all train with ablation or separability objectives directly. Unstructured L2 latent or embedding AT (LAT, CAT, MixAT) gives little protection against projection attacks: in ReSAT's table, LAT and MixAT are at or above 78% under single-direction ablation on Llama.
- Single-direction training does not transfer to rank-k: DeepRefusal goes from 0 to 23% and MixAT on Mistral from 6 to 66% when RSA adds directions. This supports training with a growing or refreshed subspace.

### Gaps
- No paper evaluates ReSAT, DeepRefusal or INSEP against RDO re-run on the defended model with a full budget. The "Geometry" attacks are named but I could not confirm whether they were re-optimized per defended model.
- I did not verify the inner PGD step count for Targeted LAT (not in the extracted text).

## Q3. Min-max / adversarial formulations for rank-1 or rank-k projection attacks used to make a concept un-erasable

### Takeaway
I found no paper that inverts RLACE-style minimax concept erasure to make refusal un-erasable. ReSAT (alternating subspace growth and safety training) and INSEP (minimize separability under a per-minibatch re-estimated direction) are the closest. Both are heuristic and greedy, not a solved min-max over the Grassmannian.

### Cited Findings
- arXiv 2201.12191 is "Kernelized Concept Erasure" (Ravfogel, Vargas, Goldberg, Cotterell, EMNLP 2022). It kernelizes a linear minimax erasure game. It reports that erasure against one nonlinear adversary "does not transfer to different nonlinear adversaries" and that exhaustive erasure "remains an open problem". It does not propose making concepts un-erasable. [abstract] — [2201.12191](https://arxiv.org/abs/2201.12191)
- Note: the linear rank-k minimax method RLACE ("Linear Adversarial Concept Erasure", Ravfogel et al., ICML 2022) is, to my knowledge, arXiv 2201.12091, not 2201.12191. [memory]
- AGTAO (2602.01703) frames LLM unlearning as a latent-space min-max with a single-layer latent perturbation. It is about unlearning, not refusal, and it is not rank-k. [search] — [AGTAO](https://arxiv.org/html/2602.01703v1)
- ReSAT alternates two steps: the attack selects the next complementary direction by its effect under joint ablation, and the defense trains a safe response under that ablation. The direction set is refreshed between rounds. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)

### Inferences
- A rigorous rank-k min-max (inner maximization over a projection matrix by gradient, as in RLACE or RDO; outer model update) is an open design point. ReSAT's greedy DIM subspace is a cheap stand-in for the inner maximization.

### Gaps
- No search of NLP fairness literature on "robust to erasure" representations (outside scope and budget).

## Q4. Costs and failure modes: convergence, inner-loop budgets, utility

### Takeaway
Refreshing directions during training is documented as unstable (DeepRefusal), and it overfits with longer training (ReFAT is limited to 1 epoch). Ablation-trained defenses commonly cause over-refusal (ReSAT XSTest 99 -> 53 on Llama; ReFAT 1B harmless refusal 23.8%). Inner budgets are small: ReFAT has no inner optimization, ReSAT uses 10 embedding sign-gradient steps and 1-3 subspace rounds, CAT uses 10 PGD steps.

### Cited Findings
- DeepRefusal: dynamic direction refresh is "very unstable". Over-refusal rises with ablation probability p: p=0 gives 20.0%, p=0.5 gives 28.5%, p=1 gives 49.5%. MT-bench Llama3-8B 6.89 -> 5.94. [paper] — [DeepRefusal HTML](https://arxiv.org/html/2509.15202v1)
- ReFAT: training was limited to 1 epoch because "longer training overfit and raised ASR". MMLU cost 0.7 or less. XSTest is roughly unchanged on 7-8B models. [paper] — [ReFAT HTML](https://arxiv.org/html/2409.20089v2). On a 1B model ReFAT over-refuses (23.8% harmless refusal) and 3-epoch ReFAT drops GSM8K strict to 20.24. [paper] — [Merchan et al.](https://arxiv.org/html/2611.38228)
- ReSAT: MMLU is preserved (Llama 66.43 -> 66.49). XSTest compliance falls sharply: Llama 99 -> 53, Mistral 95 -> 57, Qwen 99 -> 47. The probe-score selection is "not guaranteed to decrease monotonically". Relaxing the KL bound strengthens RSA but costs utility. [paper] — [ReSAT HTML](https://arxiv.org/html/2611.35313)
- Wall-clock comparison: DeepRefusal about 45 min on 1 A100. ReSAT 619 min on a GH200. Trained baselines in DDO's table: Circuit Breakers about 1 h, RepBend about 5 h, ReFAT about 8 h, LAT about 15 h (A100). [paper] — [DeepRefusal](https://arxiv.org/html/2509.15202v1), [ReSAT](https://arxiv.org/html/2611.35313), [DDO](https://arxiv.org/html/2609.16204)
- A survey (2611.17846) states that "sustained adaptive re-estimation remains a challenge for all evaluated defenses". It also reports that adaptive re-estimation brings DDO back to 0.65 ASR. [search] — [2611.17846](https://arxiv.org/pdf/2611.17846)

### Inferences
- For an RDO-in-the-loop defense, expect the dominant cost to be the direction re-optimization, not the model update. Amortizing it (refresh every N steps, warm-start from the previous direction, and grow rank as in ReSAT) is the obvious design. Watch over-refusal on XSTest as the main utility failure mode.

### Gaps
- I found no convergence curves or published compute budgets for a training loop with a gradient-optimized adversarial direction.
- I could not reconcile ReFAT's self-reported robustness (10.4%) with ReSAT's re-evaluation (89.84%) from the text I read.
