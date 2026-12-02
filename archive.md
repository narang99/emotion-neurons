# Archive

- Work from before the cleanup of 2026-11-23 is on the branch `archive`.
- Work from before the cleanup of 2026-12-02 is at the tag `archive-2026-12-02`: `git show archive-2026-12-02:<path>`.

- Read a file: `git show archive:<path>`.
- Each experiment also has a tag `exp/<name>` at the commit that made its results.
  - Read its log: `git show <tag>:experiments/<log>.md`.
- `experiments/LOG.md` on `archive` is the full index of experiments, with results and failures.

## Still on main

- Model adapters (`models/`): Qwen3 and other native models; Qwen-1 7B Chat converted to Qwen2.
- Datasets (`datasets/`): emotion stories and benchmark instructions as categories of examples.
- Difference of means (`vectors/diff_means.py`), neutral-PC denoising (`vectors/denoise.py`).
- Emotion vectors at one layer: `scripts/extract.py`, `extraction/`, `capture/`, `vectors/`.
- The Arditi et al. direction: selection, ablation, addition, generation check (`directions.py`, `extraction/`, `scripts/extract.py`).
- Neuron poles, p3 and p97 over general text (`poles.py`, `scripts/poles.py`).

## Only on archive

Paths are relative to `src/emotion_neurons/` or the repo root.

### Neuron sets

- Greedy sets: the fewest neurons whose shifts rebuild 90% of an emotion's MLP write.
  - `sparse/`, `scripts/greedy_sets.py`, `configs/greedy_sets_l25.yaml`, `results/greedy_sets_l25/`.
  - Tag `exp/greedy_sets_l25`.
- The neuron set behind a direction (e.g. refusal), in the greedy-set format.
  - `directions.py` (`run_direction_neurons`), `scripts/direction_neurons.py`. Tag `exp/refusal_qwen1`.
- Older set searches (relaxed masks, cross-fit, residual sets, raw sets): summary in `experiments/SPARSE_SETS.md`.

### What neurons fire on

- Harvest: the top hits of chosen neurons at both poles over general text, optionally sampled per percentile band.
  - `harvest.py`, `scripts/harvest.py`. Tags `exp/harvest_happy_l25`, `exp/harvest_bands`.
- Harvest of every neuron of one MLP into a store (built, smoke-tested on CPU, never run on a GPU).
  - `harvest_all.py`, `scripts/harvest_all.py`, `configs/harvest_all_qwen1_l17.yaml`.
  - Known bug: the process does not exit after "done".
- Modes: HDBSCAN clusters of the MLP input at a neuron's hits, per pole.
  - `modes.py`, `scripts/modes.py`.
- Blind judges of mode clusters on OpenRouter (Haiku 5.5, Gemini 2.5 Flash-Lite).
  - `judge.py`, `scripts/judge_modes.py`, `data/prompts/`.
- Themes: groups of cluster labels that build an emotion's direction.
  - `themes.py`, `scripts/themes.py`, `scripts/scene_classes.py`.
- End-to-end pipeline with checkpoints: harvest, modes, judge, report.
  - `pipeline.py`, `scripts/pipeline.py`, `notebooks/modes_pipeline.ipynb`, `configs/harvest_*.yaml`.

### Reports and views

- Modes report: one card per neuron, both poles, judge verdicts, logit lens.
  - `modes_report.py`, `templates/modes_report.html`, `scripts/modes_report.py`.
- Logit lens of residual directions: `lens.py`.
- Per-token cosine strips with circuitsvis: `token_page.py`, `scripts/token_report.py`, `scripts/token_scores.py`.
- A direction's top neurons at its read position, with prompts at their extremes.
  - `direction_page.py`, `scripts/direction_prompts.py`.

### Interventions

- Remove a theme's neurons from an emotion's write, and score held-out stories.
  - `theme_removal.py`, `scripts/theme_removal.py`, `configs/remove_*.yaml`.

### Experiments only at their tags

These have their code and log at the tag, not on `archive`.

- Emotion vectors at all 36 layers: `exp/journey_all`.
- Sparse sets at every layer: `exp/sparse_layers`.
- Whole-network circuits (failed): `exp/circuits_l25-round1`, `exp/circuits_l25-round2`.
- Local circuits and chains of single neurons: `exp/neuron_circuits`, `exp/chain`, `exp/chain_scans`, `exp/chain_context`.
- Attention heads into MLP neurons: `exp/head_reads`.
- Causal tests of sets: `exp/causal_sets`, `exp/swap_values`, `exp/tail_causal`.
- Gate and up rows read through the embeddings: `exp/input_rows`.
- Negated emotion words: `exp/word_tests`.
- Signal and noise neurons: `exp/signal_noise`, `exp/residual_sets`, `exp/judge_sets`.
- 6-fold accuracy of the emotion vectors: `exp/crossval`.

## Cleanup of 2026-12-02

The tag `archive-2026-12-02` is the tip of the paper's experiment stack (`gemma-probe-harmful`) before this cleanup.
Every file below is there: `git show archive-2026-12-02:<path>`.

### Parked: learned thresholds (resume here)

- Code: `learned_bands.py`, `sweep.py`, `replies.py`, `benchmarks/` (MMLU, ARC, HellaSwag, WinoGrande, GSM8K),
  `reports/benchmarks.py`, `reports/layer_sweep.py`, `reports/line_chart.py`.
- Scripts: `train_bands.py`, `generate_replies.py`, `reply_kl.py`, `reply_set_kl.py`, `benchmarks.py`,
  `set_benchmarks.py`, `ablation.py` (loss and KL of band ablation).
- Experiments, each with its tag `exp/<name>`:
  - `goodfire-learned-thresholds`, `-lr`, `-schedule`, `-seeds`: bands learned per neuron;
  - `goodfire-learned-benchmarks`, `goodfire-learned-gsm8k-replies`, `goodfire-learned-own-replies`,
    `goodfire-learned-refusal-text`: what the learned bands cost and keep;
  - `goodfire-benchmarks`, `goodfire-median`, `goodfire-sparsity`, `goodfire-sparsity-qwen3`, `goodfire-sweep-final`,
    `goodfire-attention-sink`, `goodfire-attention-writers`, `goodfire-band-mean`: the Goodfire replication.
- The benchmark cost of the summed refusal direction (`docs/todo-experiments.md`) also starts from this code.

### The path to the paper (Qwen-1 7B Chat)

- The Qwen-1 adapter: `models/qwen1.py` (Qwen-7B-Chat converted to Qwen2), its tests and fixtures.
- Experiments: `00-vector-extraction`, `atlas-categories-qwen3`, `refusal-ablation`, `refusal-median`,
  `refusal-set-ablation`, `refusal-sparse-set`, `refusal-joint-writers`, `refusal-mlp-out`, `refusal-last-token`,
  `refusal-multi-position`, `refusal-unit-categories`, `refusal-unit-direction`, `refusal-unit-labels`,
  `refusal-unit-percentiles`.
- Old unit code, replaced by the unit pipeline (`decompose.py`, `study.py`, scripts/sparse_set.py):
  `direction_sets.py` (with the probe, `only` and band-subset evaluations), scripts/direction_sets.py,
  scripts/refusal_set_ablation.py, scripts/refusal_ablation.py, scripts/refusal_rate.py.
