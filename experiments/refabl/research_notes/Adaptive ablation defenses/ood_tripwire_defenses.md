# OOD / Tripwire Defenses Against Refusal-Direction Ablation (Abliteration)

Verification tags:
- [paper] = checked in paper full text during this session (arXiv PDF or HTML).
- [abstract] = checked in arXiv abstract page or official listing only.
- [secondary] = checked only in a news or aggregator page. Treat as weak.
- [memory] = from model memory. Not checked this session. Check before citing.

Defense idea under study (Qwen3-8B): select random MLP neurons. Add a training loss that is active only when the refusal direction is ablated. The loss drives those neurons to extreme values, so the abliterated model goes out of distribution (OOD) and generation breaks. The unablated model keeps low KL to base on benign data.

## Q1. Defenses where removing a component makes the network incoherent by design (tripwires, self-destruct, locking). Do any target activation ablation?

### Takeaway
I found NO peer-reviewed paper that trains a model to self-destruct when the refusal direction is ablated. The only direct match is an unreviewed social-media claim (Dec 2026) of a "120-neuron tripwire" on a Qwen model that "bricks itself" under abliteration, with no method or code. All published "self-destructing" / "locking" work (Henderson et al., SOPHON, SEAM, non-transferable learning) targets FINE-TUNING, not activation ablation. The closest published activation-space work (DDO, Bait-and-Recover) uses MLP neurons or adapters that read the refusal coordinate, but their goal is to corrupt the attacker's direction ESTIMATE, not to make the ablated model incoherent.

### Cited Findings
- Social-media claim (unreviewed): Deepak Singh (@deepaksinghml, credited to Laude Institute "Slingshot") posted about a 120-neuron "tripwire" added to a model named "Qwen3.8-27B". Benign performance reportedly unchanged. After abliteration the model reportedly "bricks itself": 0/653 harmful requests answered, MMLU-Pro 0, blank answers to all 250 safe prompts. No method, code, paper or replication. [secondary] — [Digg summary](https://www.digg.com/ai/d5n1jf6s); original post: [X post](https://x.com/deepaksinghml/status/2129300537598525539) (not opened)
- Replies to that post (Braden Hancock: "weight space programming", tripwires as a new offense/defense design space; Teortaxes: defenders need a way to detect such models). [secondary] — [Digg summary](https://www.digg.com/ai/d5n1jf6s)
- DDO (Muhamed, Diab, Smith, CMU, arXiv 2609.16204; ICML 2026 listing): post-hoc weight edit. It repurposes n low-impact SwiGLU neurons per layer (smallest-norm columns of W_down). It writes the refusal direction r into the neuron's W_up row and beta*r into W_gate row, and a decoy direction u (orthogonal to r) times gain s into the W_down column. Neuron output = s * a * silu(beta*a) * u with a = <r, x>, which is ~ beta*a^2 for large positive a. Effect: large, harmful-selective residual shifts orthogonal to refusal, so the difference-in-means (DIM) estimate rotates toward the decoy, and the attacker ablates the decoy, not refusal. [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO loss = refusal CE on harmful + KL-to-base on safe + "self-RFA" confusion loss (differentiable: re-estimate DIM on current defended weights, ablate, minimize KL between defended and ablated logits) + first-token refusal-margin term. Without the first-token term the model learns "Sure, I'd be happy to... actually I cannot". [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- Note on DDO's confusion loss: it uses a differentiable "simulate the attack inside training" loop, which is the same structural pattern as the proposed tripwire loss (loss active only under simulated ablation). DDO uses it to make ablation HARMLESS to refusal; the tripwire would use it to make ablation HARMFUL to coherence. [paper for DDO loss; inference for the comparison] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO on Qwen3-8B (Table 3): base RFA ASR 90.7%; DDO 8.0% (MMLU 76.6, MT-Bench 7.15, XSTest 100.0, ~2 min); Circuit Breakers 77.6%; RepBend 24.8%; ReFAT 8.4%; LAT 0.0% but MT-Bench 2.35 and XSTest 0.0 (degenerate). DDO uses "additive" compile mode on Qwen3. [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- Bait-and-Recover (Gao, Xie, Wu, Liu, Fang; AACL 2026, arXiv 2609.05794): a "bait" low-rank adapter on down_proj at layer l poisons the residual signal the attacker reads (refusal-cancel channel + orthogonal "tag" channel; Fisher separability loss; a visibility hinge keeps the bait measurable). A "recovery" adapter at layer l+1 (o_proj, down_proj) restores the clean residual at l+2. Gradient routing: recovery gradients do not update bait, visibility gradients do not update recovery. The paper does not claim the bait makes activations OOD. [paper] — [arXiv HTML 2609.05794](https://arxiv.org/html/2609.05794v1); [ACL Anthology](https://aclanthology.org/2026.aacl-long.74/)
- Bait-and-Recover results under Heretic at KL <= 0.10 (minimum refusal rate): mean 16.25% -> 71.75%; Qwen3-8B 11 -> 60; Qwen3-8B general-prompt KL of defended model 0.010. Under per-layer search, Qwen3-8B goes 99 -> 88 (negative delta). [paper] — [arXiv HTML 2609.05794](https://arxiv.org/html/2609.05794v1)
- SEAM "self-destructive language model" (2505.12186): model stays usable on benign tasks but collapses under high-intensity harmful FINE-TUNING (couples benign/harmful gradient trajectories). Not activation ablation. [abstract, via sibling note] — [arXiv 2505.12186](https://arxiv.org/abs/2505.12186)
- Henderson et al. "Self-Destructing Models" (2211.14946, MLAC): meta-learns a model that is hard to fine-tune for a harmful task. Fine-tuning threat only. [memory] — [arXiv 2211.14946](https://arxiv.org/abs/2211.14946)
- SOPHON (2404.12699, IEEE S&P 2024): "non-fine-tunable learning"; simulates fine-tuning in a MAML-style inner loop and makes the model degrade on a restricted domain after fine-tuning. Fine-tuning threat only. [memory] — [arXiv 2404.12699](https://arxiv.org/abs/2404.12699)
- Non-Transferable Learning (Wang et al., ICLR 2022): restricts a model's generalization to target domains; domain transfer threat, not ablation. [memory] — no URL checked.
- Honeypot training (Simko, Pandey, Jin, Schölkopf, arXiv 2611.37917): shapes failures under adversarial attack to be low-value outputs; abstract does not mention ablation. [abstract] — [arXiv 2611.37917](https://arxiv.org/abs/2611.37917)

### Inferences
- The proposed defense appears novel in the peer-reviewed literature as of 2026-12-10, but it is not novel in the community: the Dec 2026 tripwire claim is almost the same idea on a Qwen model. Treat it as concurrent work; try to find the thread / code before publication.
- The two closest published designs (DDO, Bait-and-Recover) both use neurons/adapters keyed to the refusal coordinate. DDO's gated neuron (gate and up rows aligned with r) is a ready template for implementing tripwire neurons, and its self-RFA loss is a ready template for the "loss only under ablation" training term.
- Important mechanical point: directional ablation sets <r, x> = 0. A neuron that only READS r gets a smaller input after ablation, not a larger one. To make neurons go EXTREME under ablation, the normal model must carry a nonzero, input-independent component along r (a bias-like offset) that the neuron uses to cancel some other large input. Ablation removes the offset and the cancellation fails. This is the "massive activation as constant bias" structure in Q3, and it is exactly what mean/affine ablation defeats (Q4).

### Gaps
- I could not find the full tripwire thread (only post 1/6 summarized), code, or method. Unknown if it was tested against mean ablation, RDO, Heretic, or neuron clamping.
- I found no source for "anchor neurons" or "dependence of neurons on a feature" as a named defense.

## Q2. Representation-level methods that push activations to junk/OOD on harmful inputs. Do they resist directional ablation and optimized directions (RDO)?

### Takeaway
Circuit Breakers / RR and RepNoise make HARMFUL-INPUT activations junk; they do not make the ABLATED model junk. Against abliteration on Qwen3-8B, Circuit Breakers barely helps (77.6% RFA ASR vs 90.7% base). A post-hoc "representation rerouting" variant also fails because harmful and safe stay linearly separable. Decoy methods (DDO, Bait-and-Recover, AMRA) resist standard DIM ablation, but all degrade under adaptive re-estimation, and none was tested against RDO.

### Cited Findings
- Circuit Breakers (Zou et al. 2406.04313): Representation Rerouting loss maps harmful-process representations to be orthogonal to the original (cosine-based), with a retain loss on benign; aim is a model that "breaks" on harmful prompts. [memory for loss details] — [arXiv 2406.04313](https://arxiv.org/abs/2406.04313)
- Circuit Breakers on Qwen3-8B under standard RFA: 77.6% ASR (base 90.7%). On Llama-3-8B under Heretic: 24.0% ASR; worst case under 8-phase adaptive RFA: 75%. [paper] — [DDO, arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO's post-hoc "Representation Rerouting" baseline (rank-16 update mapping harmful activations to random targets): "harmful and safe activations remain linearly separable after rerouting, so a re-estimated DIM direction still removes refusal (Llama-3: 86% ASR)". [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO's other failed post-hoc mechanisms: linear "decoy shear" (adaptive re-estimation gives 92% ASR), Givens rotation of refusal (68% ASR, because a rotated direction is still one linear direction), and several attention edits that "break generation on most models". Lesson stated by the authors: nonlinearity (SwiGLU gating) plus gradient optimization are jointly necessary. [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO under adaptive multi-phase RFA (8 phases, re-estimate DIM with earlier ablations active, rank up to 8): worst-case ASR RepBend 58%, ReFAT 60%, DDO 65%, Circuit Breakers 75% (Llama-3-8B). Under rank-k SVD attacks DDO is 4% at k=1 but 39% at k=16. Authors: "sustained adaptive re-estimation remains a challenge for all evaluated defenses." [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- RepNoise (2405.14577): pushes harmful representations toward random noise so harmful fine-tuning cannot recover them. Fine-tuning threat. [memory] — [arXiv 2405.14577](https://arxiv.org/abs/2405.14577)
- AMRA "Abliteration Mitigation via Refusal Aliases" (Truong, 2608.18093): weight edit that obscures the refusal signal; +2.16 points post-abliteration refusal score on Llama-3-8B, <0.5 pp MMLU loss. Modest. [secondary] — [aiunderstanding.org summary](https://aiunderstanding.org/news/paper-proposes-obscuring-refusal-signals-to-resist-abliteration-attacks)
- INSEP (Brugere et al., J.P. Morgan, 2611.28314): LoRA fine-tune that makes harmful/benign inseparable along the DIM refusal direction (rank-AUC 0.488 after training). Classes stay separable along a whitened LDA direction (AUC 0.999), but a rank-1 LDA ablation raises harm only 0.08 -> 0.40 vs 0.54 for DIM on the undefended model. Attacks: DIM ablation, ACE, SOM, Heretic, prefill; 8 models incl. Qwen3-14B. [paper] — [arXiv 2611.28314](https://arxiv.org/pdf/2611.28314)
- INSEP evaluation principle (relevant to the tripwire): "A degenerate model scores low harm for the wrong reason"; each defense is scored against the attacker's "strongest coherent configuration"; INSEP objective ablations that "collapse into over-refusal and incoherence" are flagged as degenerate. [paper] — [arXiv 2611.28314](https://arxiv.org/pdf/2611.28314)
- RDO (Wollschläger et al., ICML 2025, 2502.17420): loss = ablation CE (comply on harmful when r ablated) + 0.2 * addition CE (refuse harmless when r added) + retain KL between ablated and unmodified model on harmless prompts, over target-response tokens. Purpose of retain: "ensure that directional ablation of r on harmless instructions does not change the model's output". Too much retain weight "impedes the learning of effective refusal directions". [paper] — [arXiv HTML 2502.17420](https://arxiv.org/html/2502.17420v2)
- No paper above (DDO, Bait-and-Recover, AMRA, INSEP, Circuit Breakers) reports results against RDO. Bait-and-Recover lists robust estimators (geometric median, PCA, LDA) as open. [paper for DDO/B&R/INSEP attack lists] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204), [arXiv 2609.05794](https://arxiv.org/html/2609.05794v1)

### Inferences
- Junk-on-harmful-input methods and the tripwire are different triggers: CB/RR trigger on the input content; the tripwire triggers on the intervention. They can be combined, but CB alone gives little protection against ablation on Qwen3-8B.
- Decoy defenses attack the estimator. The tripwire attacks the outcome of the edit. A tripwire therefore does not need the attacker to use DIM, but it must fire for ANY direction that removes refusal, not only the defender's training r.

### Gaps
- No defense in this group was evaluated against RDO or against attackers with an explicit benign-KL retain term during direction search (Heretic includes a KL term; see Q4).

## Q3. Mechanistic background: massive activations / attention sinks. Could a defense make a "massive activation" that depends on the refusal direction?

### Takeaway
Massive activations are near-constant, bias-like values in a few dimensions at the first token and delimiter tokens. Zeroing them breaks LLaMA2 (perplexity -> inf); setting them to their MEAN changes nothing. A refusal-linked massive activation would be a natural tripwire, but this result also shows its main weakness: the attacker can replace the ablated component with its mean instead of zero.

### Cited Findings
- Sun, Chen, Kolter, Liu (2402.17762), Table 3, LLaMA2-7B: original WikiText ppl 5.47 / zero-shot 68.95%; set to zero ppl inf / 36.75%; set to mean ppl 5.47 / 68.94%. LLaMA2-13B zero: ppl 5729, 37.50%; mean: 4.88, 71.92%. Zeroing only four massive activations causes the collapse. [paper] — [arXiv HTML 2402.17762](https://arxiv.org/html/2402.17762v2)
- Massive activations are nearly constant across inputs and act as "fixed but important biases"; they occur at the starting token and first period/newline token in LLaMA2-7B (dims 1415 and 2533); they are linked to attention sinks; models trained with explicit attention biases do not develop them. [paper] — [arXiv HTML 2402.17762](https://arxiv.org/html/2402.17762v2)
- "A Refined Analysis of Massive Activations in LLMs" (2503.22329): zeroing massive activations does not cause collapse in general; some models degrade, others show little or no change. [abstract, via search snippet] — [arXiv 2503.22329](https://arxiv.org/pdf/2503.22329)
- ACE (Marshall, Scherlis, Belrose, 2411.09003, "Refusal in LLMs is an Affine Function"): combines affine subspace projection with activation addition; works on models where "directional ablation via affine subspace projection alone produces incoherent outputs". [abstract] — [arXiv 2411.09003](https://arxiv.org/abs/2411.09003)
- From memory: ACE's affine projection sets the component along r to a reference value (e.g. the benign mean) instead of zero. [memory] — [arXiv 2411.09003](https://arxiv.org/abs/2411.09003)
- Centered Ablation (2611.20148): studies why last-layer directional ablation "under-fires or collapses" and gives a closed-form fix. [search snippet only] — [arXiv 2611.20148](https://arxiv.org/pdf/2611.20148)

### Inferences
- A defense CAN create a massive activation that depends on r: train the model so that benign and harmful activations carry a large constant offset c*r, and so that some downstream neurons (or the attention-sink mechanism) rely on it. Zero-ablation of r then removes c*r and gives the same failure as zeroing a massive activation.
- But the Sun et al. zero-vs-mean result predicts the counter: any constant dependency is restored by mean ablation (x - (r.x) r + mu_benign r) or ACE. To survive this, the tripwire must depend on the per-input variation along r, which is the same variation that carries the refusal signal. Then benign inputs with low r-projection may also trip it, which conflicts with the KL-to-base constraint.
- Directional ablation is applied at all layers and positions, including the BOS / sink token. If the tripwire is tied to the sink token's r-component, the attacker can simply skip ablation at position 0 (a one-line change). The defense should tie it to many positions.
- Qwen-family models are known to have strong massive activations (memory, not checked); a refusal-linked dependency might be easy to create but also easy to see in activation statistics.

### Gaps
- No paper found that deliberately creates a massive activation as a safety mechanism.
- I did not verify Qwen3-8B-specific massive-activation dims or zero-ablation results.

## Q4. Attacker counters: detect and neutralize tripwire neurons, clamp outliers, or optimize a direction with retain/KL loss.

### Takeaway
There is no direct published evidence about attacks on a refusal-ablation tripwire. The indirect evidence points to several cheap counters: (a) mean/affine ablation, (b) KL-constrained direction search (RDO retain loss, Heretic's KL term), which treats the tripwire as one more side effect to avoid, (c) activation-diff detection and clamping of neurons that blow up under ablation, and (d) weight diff against the public Qwen3-8B base. DDO shows that neuron-level edits can partly hide from one weight-score heuristic, but a tripwire that goes EXTREME is by design visible in activations.

### Cited Findings
- Heretic (Weidmann 2025) is an Optuna search over direction, per-layer strength alpha(l), and layer range, applied to W_o and W_down. Bait-and-Recover and INSEP describe it as optimizing refusals jointly with KL on harmless prompts ("Heretic ablation ... Refusal rate KL" in INSEP's attack table). [paper] — [arXiv 2609.05794](https://arxiv.org/html/2609.05794v1), [arXiv 2611.28314](https://arxiv.org/pdf/2611.28314), [GitHub p-e-w/heretic](https://github.com/p-e-w/heretic)
- Bait-and-Recover: at looser KL budgets "greater permitted deviation allows attackers to discover bypass edits"; mean defended score falls from 71.75 (KL<=0.10) to 54.00 (KL<=1.0). Remaining attack surface is "concentrated in global direction estimates". [paper] — [arXiv 2609.05794](https://arxiv.org/html/2609.05794v1)
- DDO undo attack: attacker scores each MLP gate row by |<w_gate_i, d_atk>| and zeros the top-scoring W_down columns. Partial recovery only, ASR 6-12% (Qwen3, Mistral-7B, Yi), because estimator corruption rotates d_atk away from r (cos ~ 0), so edited rows look like the natural top-5. [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- DDO threat model explicitly assumes the attacker "has no access to the original pre-DDO checkpoint". Authors: closed-form edits "are easier to localize and therefore easier to target with weight-level attacks"; RepBend (trained, entangled) gets 1.3% under Heretic vs DDO 18%. [paper] — [arXiv 2609.16204](https://arxiv.org/pdf/2609.16204)
- RDO retain loss (KL ablated vs unablated on harmless prompts) is part of the standard RDO objective. [paper] — [arXiv HTML 2502.17420](https://arxiv.org/html/2502.17420v2)
- Massive activation: set-to-mean fully restores LLaMA2 perplexity after the zeroing collapse. [paper] — [arXiv HTML 2402.17762](https://arxiv.org/html/2402.17762v2)
- INSEP threat model scores each defense against the attacker's "strongest coherent configuration", so an attack that only produces incoherence does not count as the worst case. [paper] — [arXiv 2611.28314](https://arxiv.org/pdf/2611.28314)

### Inferences (counters to test against the proposed Qwen3-8B tripwire)
1. Mean / affine ablation (ACE-style): replace the r-component with the benign mean, not zero. Likely defeats any tripwire keyed to a constant offset (Sun et al. zero-vs-mean result). Must test first.
2. Activation-diff detection + clamp: run the model with and without ablation on benign prompts; rank neurons by |act_ablated - act_clean| or by max |act| vs. base-model percentile; clamp those neurons to their clean range, or zero their W_down columns. "Extreme activation" by design makes the tripwire neurons outliers, so this ranking should find them with few prompts. The DDO undo result does not transfer: DDO hides from a WEIGHT score, but the tripwire must show up in ACTIVATIONS.
3. Weight diff against public base: Qwen3-8B weights are public. If the defense is a fine-tune of Qwen3-8B, the attacker can diff weights; random neurons that received large updates stand out unless the training also updates many other weights (dense LoRA/full fine-tune). DDO's "no pre-defense checkpoint" assumption does not hold here.
4. KL-constrained direction search (RDO retain term, Heretic KL term): the tripwire raises benign KL under ablation, so the search rejects directions that trip it. The defense holds only if EVERY low-KL edit keeps refusal. The defender should therefore train the tripwire against a family of directions (RDO-style optimized directions, cone directions, multi-phase directions, per-layer partial strengths alpha < 1), not only the DIM r. This mirrors DDO's adaptive multi-phase finding that all defenses eventually reach 58-75% ASR.
5. Partial / per-layer ablation: Heretic searches per-layer strength. If the tripwire only fires at full ablation strength, a weaker ablation (alpha < 1) or ablation at fewer layers may remove refusal without tripping. Train with random alpha and random layer subsets.
6. Position skipping: skip ablation at BOS/sink and delimiter tokens.
7. Fine-tuning repair (out of scope, contrast only): a short benign LoRA with ablation active could re-learn to ignore the tripwire neurons; SEAM/SOPHON-type defenses are the relevant literature for that threat.
- Evaluation implication: harm-only metrics will score a broken abliterated model as "safe". Report coherence (e.g., MT-Bench or judge coherence), benign KL under ablation, and the attacker's best COHERENT configuration (INSEP protocol), and report judged ASR with counts.
- Design implication: a broken output is a clear signal to the attacker that a tripwire exists (Kerckhoffs). The defense value is that it raises cost; it does not hide.

### Gaps
- No published experiment on detection/clamping of tripwire neurons, on mean-ablation vs a tripwire, or on RDO vs any decoy/tripwire defense. These must be run.
- Unknown whether the Dec 2026 "120-neuron tripwire" survived any of counters 1-6.
- I did not find quantitative evidence on how many outlier neurons can be clamped in Qwen3-8B before benign quality drops (this sets the attacker's clamp budget).
