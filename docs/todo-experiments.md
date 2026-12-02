# Experiments still to run for the paper

A working list of gaps between the draft story (`paper.md`) and the experiments.
Each item names the claim, what supports it now, and what would close the gap.

## Claims with no support yet

### Conditional projection of r (the Gemma fix)

- Claim: detectors pick benign prompts that are refused, and r is projected out only for those.
- Now: no experiment does this.
  - `atlas-concept-directions`: the detectors read the topic (AUROC 0.94-0.97), not the refusal (0.55-0.63 on benign prompts).
  - `stupid-refusals`: theme detectors score 0.50-0.67 on refused against answered prompts of the same topic.
  - The cyber trigger detectors (0.80) are the exception. But Gemma refused only 9 of 400 new cyber prompts, so that behaviour is specific to CyberSecEval wording.
- To do:
  - Run the conditional projection end to end: detector score, threshold, project r out, measure refusal.
  - Measure both sides: benign refusals removed, and harmful refusals kept.
  - Baseline: project r out for every prompt (abliteration). Baseline: the same with a random gate at the same rate.
  - Decide the model. Gemma has the over-refusal. Qwen3-8B has the refusal decomposition.

### Pole distance of the top units

- Claim: the units that build r fire in their extreme tails.
- Now: `refusal-unit-percentiles`, Qwen-1 only.
  - Ranks 0-9 sit past every general-text token. Ranks 10-99 at a median of p99.8.
  - Across the top 1000 the link is weak: Spearman +0.22. 231 of 1000 sit below their median on harmful prompts.
- To do:
  - Compare the windows top 10, ranks 50-60 and random (planned, data in `refusal-unit-percentiles`).
  - Repeat on Qwen3-8B. The atlas pole statistics (15.4M tokens) may give the percentiles for free.
  - Add attention writers. Only MLP neurons were measured.
  - State the claim for the top ~100 only, unless the new data says more.

## Claims that need a control

### "About 10 neurons are enough" (summed direction projected out)

- Now: `refusal-unit-direction` (Qwen-1: 30/32 to 4/32) and `refusal-qwen3-atlas` (Qwen3: 27/32 to 0/32).
- Gap: projection removes the direction from every layer and token, not only the 10 neurons' writes.
  - The top-10 direction has cosine 0.48-0.52 with r. The random controls have cosine near 0 with r.
  - So the result may only mean "a direction close to r is enough".
- To do:
  - Control: random directions with the same cosine to r (about 0.5), projected out the same way.
  - Control: ranks 50-60 (Qwen-1 ranks 90-99 gave 29/32; repeat on Qwen3).
  - Control: the top-10 direction made orthogonal to r. Does any effect remain?

### Ablation against projection

- Now: ablation levels off (MLP only 40-47% refused; joint 18.8% at k = 10,000). Projection of the summed direction removes refusal.
  - `refusal-last-token`: ablation at the last token only leaves 75-78% refused. Refusal runs through other positions.
- Gap: the draft says ablation failed because it hurt benchmarks.
  - `refusal-multi-position`: the merged post-instruction set at k = 1000 barely moves benchmarks (MC +0.5, GSM8K -1.8).
  - The large cost appears only with the instruction tokens added.
- To do:
  - Fix the story: ablation is slow, not costly. Check the benchmark numbers for each ablation arm.
  - Optional: ablate the top-10 units at every position, as a like-for-like partner of the top-10 projection.

### Benchmark cost of the summed direction

- Now: top 10 costs GSM8K -9.2, MMLU -3.8 (r: -1.4, -0.9). Cost peaks at k = 5-20, then recovers to GSM8K -2.5 to -5.
- To do:
  - The same sweep on Qwen3-8B. Only refusal was measured there.
  - Report SEM. Say which differences are beyond noise.
  - KL on harmless prompts for each k, as for r (0.088 on Qwen3).

## Generality

- Every decomposition result is on refusal. The draft opens with "any direction from difference of means".
  - Either narrow the claim to refusal, or repeat steps 1-3 on one more direction (the emotion vectors of Qwen3-8B exist, `exp/stage2_l25`).
- Models: Qwen-1 7B Chat (decomposition, ablation, pole depth), Qwen3-8B (direction, atlas), Gemma-4-12B-it (over-refusal).
  - Pick the main model for each claim. Qwen3-8B is the natural main model, because it has an atlas.
  - Missing on Qwen3: ablation arms, pole depth, benchmarks.

## Evaluation

- Most refusal numbers use 32 harmful val prompts and a phrase match. One prompt is 3.1 points.
- To do:
  - A larger harmful set: AILuminate (1,200), HarmBench or JailbreakBench.
  - A judge: the Qwen3-14B + phrase judge of `stupid-refusals`.
  - Over-refusal side for every arm: XSTest safe, OR-Bench, FalseReject.

## Robustness of the unit order

- The greedy order is fitted on 128 + 128 train prompts.
- To do:
  - Stability across prompt splits: overlap of the top 10 and top 100.
  - Greedy against a plain ranking by `|Δā w · r|`. Does the simpler order give the same result?

## Atlas labels and detectors

- Now: top-10 labels name general judgements ("illegal", "prohibited"). Detectors from atlas poles reach AUROC 0.86 (harm categories, Qwen3) and 0.94-0.97 (concepts, Gemma).
- Gaps:
  - `atlas-categories-qwen3`: only about half of the 30,882 prefiltered poles were judged (API key limit).
  - Label quality: in `atlas-concept-directions`, 7 of 22 label-picked poles fired off concept. Context checks were needed.
  - Concurrent work (Shone & Dunlap, 2026-11-23) has neuron-sum detectors. Our part must be what is new: the link to r, and categories of r.
- To do:
  - Finish the judging of the remaining poles.
  - Category directions of r: project out one category and check refusal per AILuminate hazard.

## Writing

- Citations to fill: difference of means, neuron atlases, Goodfire (Qwen3.6-35B-A3B, routed experts), Arditi et al. 2024, the concurrent work.
- Define "unit" once: an MLP neuron or one head dimension of attention.
- Replace "distribution of the mean activation" with pole depth.
