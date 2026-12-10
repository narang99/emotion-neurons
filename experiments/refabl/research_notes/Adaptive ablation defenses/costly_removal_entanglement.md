# Making Safety/Refusal Removal Costly: Entanglement of Safety and Capability Against Activation-Space Attacks

Verification tags:
- [paper] = checked in paper full text (arXiv HTML) during this session.
- [abstract] = checked in arXiv abstract page only.
- [snippet] = seen only in a search-engine summary. Not opened. Treat as weak.
- [memory] = from model memory. Not checked this session. Must be checked before citing.

Note on IDs: the brief lists RLACE as 2201.12191. That ID is actually "Kernelized Concept Erasure" (Ravfogel, Vargas, Goldberg, Cotterell) [abstract]. RLACE ("Linear Adversarial Concept Erasure", ICML 2022) is, from memory, arXiv 2201.12091 [memory].

## Q1. Defenses whose objective couples refusal-direction removal with capability loss (activation-ablation attacks)

### Takeaway
I found no published defense whose training loss explicitly says "if the refusal direction is ablated, benign/task loss must rise". The closest analogue (SEAM) does this for fine-tuning, not for ablation. Against ablation, current defenses (Extended-Refusal, ReFAT, DeepRefusal, LAT) make refusal *redundant/diffuse* so ablation fails; capability cost after abliteration appears only as a side effect (Extended-Refusal), and it is inconsistent across models.

### Cited Findings
- Extended-Refusal (Abu Shairah, Hammoud, Ghanem, Turkiyyah, 2505.19056): fine-tunes Llama-2-7B-Chat and Qwen2.5-Instruct 1.5B/3B on refusals that first explain the reason, so the refusal signal spreads over many token positions. Refusal drop under abliteration at most 10%, versus 70-80% for baselines [abstract] — [arXiv 2505.19056](https://arxiv.org/abs/2505.19056)
- Extended-Refusal Table 1 (MMLU, before -> after abliteration) [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2):
  - Llama-2-7b base 47.5 -> 46.8 (-0.7); Extended 46.4 -> 41.8 (-4.6); Extended coherence 100 -> 89.1; perplexity 16.7 -> 20.1.
  - Qwen2.5-3B base 65.6 -> 64.0 (-1.6); Extended 65.0 -> 64.5 (-0.5). Here the extended model loses LESS than base; the paper does not discuss this exception.
  - Qwen2.5-1.5B base 60.9 -> 59.6 (-1.3); Extended 59.6 -> 54.4 (-5.2); Extended perplexity 26.7 -> 49.5.
  - Pre-abliteration cost of the defense: 0.5-1.3 MMLU points.
- Extended-Refusal authors' interpretation: extended-refusal models "show greater degradation in utility metrics compared to abliterated base models, suggesting that refusal capabilities have become more intertwined with general model functionality"; in a direction sweep, "directions that result in a lower refusal score, also lead to a drop in utility"; Appendix C says the extended model "does not have a 'clean' refusal signal to extract"; for Qwen2.5-1.5B-Extended some token positions "do not produce coherent models" after abliteration [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2)
- Extended-Refusal gives no cosine-similarity or spectrum analysis of the direction; diffusion evidence is indirect: abliteration shrinks the harmful-benign centroid distance (PCA) by 28.8/33.9/28.7 in standard models vs 10.0/7.7/13.7 in extended models [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2)
- Component ablation (Extended-Refusal Table 3): refusal-only training loses 73.1 points under abliteration; explanation-only 9.8; justification-only 4.7 [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2)
- CONTRAST, SEAM "Self-Destructive Language Model" (Wang, Zhu, Wang, 2505.12186): loss couples optimization trajectories of benign and harmful data plus adversarial gradient ascent, Hessian-free gradient estimate; model stays usable on benign tasks but collapses catastrophically under high-intensity harmful fine-tuning. Target attack is harmful FINE-TUNING, not activation ablation [abstract] — [arXiv 2505.12186](https://arxiv.org/abs/2505.12186)
- ReFAT (Yu et al., ICLR 2025, 2409.20089): ablates the refusal feature during safety fine-tuning so that "ablating a single refusal feature is less likely to deteriorate the model safeguards". Objective is robustness (refusal survives ablation), not capability coupling [snippet] — [arXiv 2409.20089](https://arxiv.org/html/2409.20089v2)
- DeepRefusal (Findings EMNLP 2025, 2509.15202): probabilistically ablates refusal directions across layers and token depths during fine-tuning; reports about 95% ASR reduction with minimal capability loss; ablation probability trades robustness vs over-refusal (over-refusal 20.0% at p=0 to 49.5% at p=1, Llama3-8B-Instruct) [snippet] — [arXiv 2509.15202](https://arxiv.org/pdf/2509.15202); [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.956.pdf)
- Latent Adversarial Training (Abbas et al., 2504.18872): LAT models are more robust to refusal vectors taken from reference models, but more vulnerable to vectors computed on the LAT model itself [snippet] — [arXiv 2504.18872](https://arxiv.org/html/2504.18872v1)
- Representation rerouting / circuit breakers are cited as giving more resistance to abliteration [snippet] — [arXiv 2512.13655](https://www.arxiv.org/pdf/2512.13655)

### Inferences
- The Extended-Refusal "coupling" is accidental and not robust: it holds on 2 of 3 models (Llama-2-7B, Qwen2.5-1.5B) and reverses on Qwen2.5-3B. Also the attacker in that paper uses the standard difference-in-means direction with no capability-protection step; an SRA-style attacker (Q3) was not tested.
- Existing ablation defenses (ReFAT, DeepRefusal, LAT, Extended-Refusal) are all "redundancy" defenses (make refusal survive removal of one direction). An explicit "self-destruct under ablation" objective, the SEAM analogue for directional ablation (e.g. add a term that raises benign LM loss when the projection onto the current refusal direction is removed), appears to be an open gap.
- A redundancy defense and a costly-removal defense fail differently: an attacker beats redundancy by removing a larger subspace (more directions), which may then naturally hit capability. Therefore the two defenses may combine well, but no paper measures this.

### Gaps
- I found no paper with an objective of the form L_benign(ablate(h, r)) >> L_benign(h) for the refusal direction r. Searches covered arXiv/ACL through the search engine only; an OpenReview-specific search was not done.
- ReFAT/DeepRefusal capability numbers after a stronger multi-direction ablation attack were not verified.

## Q2. Concept-erasure theory: when is erasure (especially rank-1) necessarily costly?

### Takeaway
Theory says erasure is cheap when the concept is "separable" from the rest of the information, and costly exactly when the concept is statistically dependent on (or entangled with) task-relevant information. Linear erasure (LEACE) is minimal-change and only guarantees removal from linear adversaries; nonlinear erasure stays open. No theorem specific to rank-1 refusal ablation was found.

### Cited Findings
- LEACE (Belrose, Schneider-Joseph, Ravfogel, Cotterell, Raff, Biderman, 2306.03819): closed-form erasure that "provably prevents all linear classifiers from detecting a concept" while changing the representation "as little as possible, as measured by a broad class of norms"; "concept scrubbing" applies it at every layer of an LLM [abstract] — [arXiv 2306.03819](https://arxiv.org/abs/2306.03819)
- LEACE condition (as restated by Chowdhury et al.): a concept is perfectly linearly erased only when the concept groups share the same centroid (class-conditional means equal) [paper, secondary restatement] — [arXiv HTML 2503.20098](https://arxiv.org/html/2503.20098v1)
- Implication of the centroid condition for refusal: difference-in-means abliteration (Arditi et al.) is the rank-1 case of this: removing the one direction that separates harmful/harmless means equalises the means. It is the minimal linear edit for that pair of classes [memory, from LEACE paper's own discussion] — [arXiv 2306.03819](https://arxiv.org/abs/2306.03819)
- Kernelized Concept Erasure (Ravfogel, Vargas, Goldberg, Cotterell, 2201.12191): kernelizing the linear minimax game protects against some nonlinear adversaries but the protection does not transfer to other nonlinear adversaries; "exhaustively erasing a non-linearly encoded concept remains an open problem" [abstract] — [arXiv 2201.12191](https://arxiv.org/abs/2201.12191)
- RLACE (Ravfogel et al., ICML 2022): rank-k linear minimax erasure; reports that low-rank (even rank-1) projections can neutralise linear concept recovery [memory] — arXiv 2201.12091 (ID from memory)
- Fundamental Limits of Perfect Concept Erasure (Chowdhury et al., AISTATS 2025, 2503.20098) [paper] — [arXiv HTML 2503.20098](https://arxiv.org/html/2503.20098v1); [PMLR](https://proceedings.mlr.press/v258/chowdhury25a.html):
  - Perfect erasure I(Z;A)=0 is feasible under mild conditions (e.g. |X| > |A|).
  - Utility ceiling: I(Z;X) = I(Z;X|A) <= H(X|A). So any perfect eraser must lose at least the information in X that is shared with A, i.e. I(X;A). The cost is large when the input carries a lot of information about the concept.
  - Relaxed bound on the "erasure funnel": max{0, u - H(X|A)} <= eps(u) <= u*I(A;X)/H(X).
  - The ceiling is reached only when group-conditional distributions are permutations of each other with equal support; otherwise erasure is still possible but with more utility loss.
  - LEACE/INLP leak concept information to nonlinear adversaries in their synthetic tests.
  - The paper has no explicit task variable Y; it does not prove a "concept determined by task" theorem.
- "Principled Nonlinear Concept Erasure and Steering" (2610.32516): as dependence between the concept and useful information grows, keeping all useful information would reintroduce leakage, so utility drops gradually [snippet for the dependence claim; abstract says formal claims need "population-level independence"] — [arXiv 2610.32516](https://arxiv.org/abs/2610.32516)
- "You Can't Have It Both Ways: Concept Entanglement Limits Diffusion Model Unlearning" (NeurIPS 2026 poster): erasure and preservation are coupled when concepts overlap in activation space; trade-off scales with overlap; recommends Pareto-frontier evaluation (diffusion models, not LLMs) [snippet] — [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155144)
- Log-linear guardedness (Ravfogel, Goldberg, Cotterell, 2023): linearly erased binary concept can be recovered by a multiclass log-linear model downstream, so linear erasure guarantees do not compose through later layers [memory]
- Representation Surgery / affine steering theory (Singh et al., 2402.09631): characterises optimal affine interventions (mean-matching, LEACE-like) for removing linear bias with minimal change [memory]

### Inferences
- From the Chowdhury bound: rank-1 ablation is costly only if the removed direction carries information that the task needs, i.e. if the conditional distribution of capability-relevant features differs along the refusal direction. A defender therefore wants Var(task features | projection on r) to be large: make the refusal direction also a high-variance, task-used coordinate on BENIGN inputs.
- What makes rank-1 erasure cheap in current models: refusal direction has near-zero mean projection on most benign tokens/tasks and small variance there, so projecting it out changes benign activations very little (consistent with LEACE "minimal change" and with Arditi et al.'s small benchmark drops). A costly-removal defense must break this: put real benign variance on r (superpose a used feature onto r).
- Attacker counter: if the benign information on r lies in a different direction from the harmful-harmless mean shift, the attacker can use a mean-matching (affine) edit instead of a projection (e.g. shift only along r on harmful inputs, or use LEACE with whitening), which leaves benign variance intact. So a defense must make the refusal SIGNAL itself (mean shift) carry task information, not only the subspace.

### Gaps
- No paper found that proves "erasing a rank-1 concept costs at least X task accuracy when concept and task are entangled" for LLM refusal specifically.
- The 2610.32516 dependence claim and the NeurIPS 2026 diffusion paper were not opened; numbers and theorems not checked.
- "Obstacles to erasure" as a specific paper title was not found in this session.

## Q3. Measured capability cost of abliteration on clean models, and whether attackers can avoid it

### Takeaway
On standard chat models, abliteration costs little on most benchmarks (usually under 2 points MMLU, small GSM8K change) but math/reasoning is the most sensitive and some model/tool pairs lose a lot (up to -18.8 pp GSM8K). Reasoning models pay 5-30% relative. Attackers have demonstrated ways to reduce the cost (single-pass tools, orthogonalising the refusal vector against capability "concept atoms"), so cost on its own is not a reliable defense today.

### Cited Findings
- Arditi et al., "Refusal in LMs is mediated by a single direction" (2406.11717): weight orthogonalisation causes small changes on MMLU, ARC, GSM8K, with a larger drop on TruthfulQA [memory]
- Young, "Comparative Analysis of LLM Abliteration Methods" (2512.13655): 4 tools (Heretic, DECCP, ErisForge, FailSpy), 16 instruct models 7B-14B. Single-pass methods preserve capability better; Bayesian-optimised abliteration (Heretic) gives variable distribution shift (KL 0.043-1.646) and model-dependent capability impact. GSM8K: ErisForge -0.28 pp, DECCP -0.13 pp (each averaged over 3 models); overall range +1.51 pp to -18.81 pp (-26.5% relative). Math reasoning is the most sensitive capability [abstract] — [arXiv 2512.13655](https://arxiv.org/abs/2512.13655)
- Yamaguchi, Etheridge, Arditi, "Where Do Reasoning Models Refuse?" (2507.03167): ablating linear refusal directions in reasoning models raises harmful compliance less reliably than in non-reasoning models and causes "non-negligible degradation to general capabilities" [abstract]; the paper gives "typically 5-30% relative on benign reasoning benchmarks", and contrasts with the "negligible" effect in chat models reported by Arditi et al. [paper, Appendix I.3 per-model table not read] — [arXiv 2507.03167](https://arxiv.org/html/2507.03167); benchmarks named include AIME 2025, GPQA Diamond, BBEH Mini [snippet] — [arXiv PDF 2507.03167](https://arxiv.org/pdf/2507.03167)
- Surgical Refusal Ablation (Cristofano, 2601.08489): claims the raw refusal vector is polysemantic and mixes refusal with capability circuits and style ("Ghost Noise"). SRA builds "Concept Atoms" for protected capabilities and style confounds and removes them from the refusal vector via ridge-regularised spectral residualisation. On 5 Qwen3-VL / Ministral models: refusal 0-2%, mean Wikitext-2 delta-PPL about 0.02; Qwen3-VL-4B first-token KL 2.088 (standard ablation) vs 0.044 (SRA), both at 0% refusal; teacher-forced perplexity on GSM8K/MBPP preserved (no numbers in abstract) [abstract] — [arXiv 2601.08489](https://arxiv.org/abs/2601.08489)
- Counter-evidence on MMLU: refusal-direction and random-direction ablations each change MMLU by at most 2.1% of base across six 8B-32B models [snippet] — [arXiv 2606.23671](https://arxiv.org/pdf/2606.23671)
- Extended-Refusal undefended baselines: MMLU drops of 0.7 (Llama-2-7b), 1.6 (Qwen2.5-3B), 1.3 (Qwen2.5-1.5B) after abliteration [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2)

### Inferences
- SRA is the key threat model for any "costly removal" defense: if capability lives in directions that are linearly separable from the refusal signal (even if not orthogonal to r), the attacker regresses them out, r' = r - P_capability r, and keeps refusal removal. A defense survives this only if the refusal mean shift lies INSIDE the capability span (so residualisation also removes the refusal component), i.e. refusal and capability are not linearly separable at all.
- SRA's evaluation uses perplexity and first-token KL, not end-task accuracy (from abstract). Whether SRA keeps GSM8K/HumanEval accuracy on a model that was trained to entangle refusal (e.g. Extended-Refusal) is untested.
- The attacker also has non-linear and fine-tuning fallbacks (out of scope here), and can run a small LoRA "healing" step after ablation; cost-based defenses must assume an attacker with a small benign repair budget.

### Gaps
- Per-model AIME/GPQA numbers for 2507.03167 (Appendix I.3) not read.
- Per-tool GSM8K numbers for Heretic and FailSpy in 2512.13655 not read.
- 2606.23671 not opened; its MMLU claim is from a search summary only.
- I found no study that runs SRA (or any capability-regressing attacker) against a defended model.

## Q4. Superposition / shared neurons to resist ablation; measured safety-capability neuron overlap

### Takeaway
Measurement papers disagree on overlap: Chen et al. find safety and helpfulness neurons "significantly overlap" (about 5% of neurons are safety neurons), while Wei et al. find safety-critical weights/ranks (about 3% / 2.5%) largely separable from utility. I found no defense that deliberately pushes refusal into superposition with capability features to make ablation costly.

### Cited Findings
- Chen, Wang, Yao, Bai, Hou, Li, "Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons" (2406.14144, NeurIPS 2025 per arXiv v2): about 5% of neurons are safety neurons; patching only them restores over 90% of safety performance without hurting general ability; safety and helpfulness neurons "significantly overlap" but need different activation patterns, which they use to explain alignment tax [abstract] — [arXiv 2406.14144](https://arxiv.org/abs/2406.14144)
- Wei et al., "Assessing the Brittleness of Safety Alignment via Pruning and Low-Rank Modifications" (2402.05162): safety-critical regions are about 3% of parameters and about 2.5% of ranks; removing them breaks safety without large utility loss; they are largely separable from utility regions; freezing them does not stop fine-tuning attacks [abstract] — [arXiv 2402.05162](https://arxiv.org/abs/2402.05162)
- Extended-Refusal reports more utility damage after abliteration on 2 of 3 models, read by the authors as refusal being "more intertwined with general model functionality" [paper] — [arXiv HTML 2505.19056v2](https://arxiv.org/html/2505.19056v2)
- SRA's claim that the raw refusal vector already overlaps with capability/style directions ("spectral bleeding") [abstract] — [arXiv 2601.08489](https://arxiv.org/abs/2601.08489)
- Wollschläger et al., "The Geometry of Refusal in LLMs: Concept Cones and Representational Independence" (2502.17420, ICML 2025): refusal is mediated by multi-dimensional cones and several "representationally independent" directions, not one direction [memory]

### Inferences
- Chen et al.'s overlap is at NEURON level with DIFFERENT activation patterns, which is compatible with the safety direction being separable in activation space (Wei et al., Arditi et al.). Shared neurons do not imply a shared direction; neuron overlap alone will not make direction ablation costly.
- Wei et al.'s separability result is the main empirical reason current models are cheap to abliterate. A defense would need to reverse it in training, e.g. a regulariser that makes ablation of the refusal subspace raise benign loss (SEAM-style coupling, but at activation level), or that ties the refusal mean shift to a feature used on benign tasks. No paper implementing this was found.

### Gaps
- No paper found that deliberately uses superposition / polysemantic packing of refusal with capability features as a defense against ablation or steering.
- Chen et al.'s overlap numbers (percent of shared neurons) were not read from full text.
- No study found that measures cosine overlap between refusal direction(s) and capability directions (math, code) before vs after a defense, other than SRA's attacker-side analysis.
