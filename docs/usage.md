# Setup and usage

## Setup

```
git clone git@github.com:narang99/emotion-neurons.git && cd emotion-neurons
uv sync
ln -s ../../scripts/git-hooks/pre-commit .git/hooks/pre-commit
bash scripts/fetch_runs.sh    # runs/stage2_l25: pooled story sums, 263 MB, public
```

- GPU steps run on the local GPUs or on Colab. An 8B model fits an L4; Gemma 4 12B needs about 30 GB.
- Scripts that call a judge need `OPENROUTER_API_KEY` in the environment.

## Emotion vectors (Qwen3-8B, layer 25)

```
python scripts/extract.py --config configs/emotion_vectors_qwen3.yaml                                     # GPU, about 10 min
python scripts/extract.py --config configs/emotion_vectors_qwen3.yaml --steps build,check --device cpu  # CPU, seconds
```

- An extraction config has two unions on `kind`: `data` (`stories` or `instructions`) and `extraction` (`emotion_vectors` or `direction`).
  - `extract.py` runs the steps of the extraction kind, in order. `--steps` runs only some of them.
  - emotion_vectors: `capture` (GPU), `build`, `check`, `tokens` (GPU), `report`.
  - direction: `capture`, `build`, `select`, `check`, `tokens`, `report`. All but `build` and `report` need a GPU.

- Data: 1680 stories in `data/stories/`: 12 emotions x 20 topics x 6 stories, and 240 neutral stories.
  - Held out: story_idx 5 of each emotion, neutral story_idx 10 and 11.
- `capture` keeps per-story sums of four sites over tokens 0-49 and 50+: `resid_mid`, `resid_post`, `mlp_act`, `mlp_out`.
  - `fetch_runs.sh` gets its output, so `build` and `check` need no GPU.
- A vector is the mean over an emotion's train stories (tokens 50+) minus the mean over the 12 emotions.
  - `denoised`: the top neutral-story PCs (50% of variance) are projected out.
- Output: `results/stage2_l25/vectors.safetensors`, keys `<site>/<mean|neutral>/<raw|denoised>`, each `[12, dim]`.

## A difference-of-means direction (Arditi et al. 2024)

```
python scripts/extract.py --config experiments/refusal-llama31-ablations/refusal_llama31.yaml   # GPU, about 6 min
```

- `datasets.InstructionSet` samples instructions per category in the model's chat format.
- `select` picks a layer and post-instruction position by the effect of removing and adding the direction.
  - `check` then tests the direction by generation, plain, removed and added.
  - `--steps check` reruns only the generation check on the saved direction.
- Removal (`selection.removal`):
  - `project`: r is projected out of the stream at every layer (Arditi et al.). The default.
  - `site_edit`: at the site layer only, the stream's projection on r is set to the harmless mean projection.
    - Gemma 4 needs it: projection at every layer breaks Gemma 4 for any direction, a random one too.
- Models: any native Hugging Face decoder (`models.adapters.hf`). Tested: Qwen3-8B, Llama 3.1 8B Instruct, Gemma 4 12B.
  - `models.residual` handles the post-norms and layer scalars of Gemma 4, so a unit's write at the site stays exact.

## Difference of means

- `vectors.diff_of_means(means, against)` is the one difference of means. Every method above uses it.
  - `means` is `[category, ...]`. `vectors.category_means` makes it from per-example rows.
  - `against="all"`: each category minus the mean of all categories. The emotion vectors use this.
  - `against="rest"`: each category minus the mean of the others. The refusal direction uses this.

## Neuron poles

```
python scripts/poles.py --config experiments/refusal-llama31-ablations/poles_llama31_mlp.yaml   # GPU, about 15 min
```

- Quantiles of each unit of each layer, over 210k tokens of fineweb-edu, TinyStories and UltraChat.
- Output: `<result_dir>/thresholds.safetensors`, one `[layer, unit]` tensor per quantile, plus `layers` and `widths`.
  - Layers can differ in width (Gemma 4 attention). A narrow layer's row is padded with NaN.

## The unit pipeline for a refusal direction

```
python scripts/sparse_set.py --config experiments/refusal-qwen3-reproduce/study.yaml          # GPU, about 2 min
python scripts/describe_direction.py --config experiments/refusal-qwen3-reproduce/study.yaml  # GPU and OpenRouter, about 40 min
python scripts/paper_ablations.py --config experiments/refusal-qwen3-reproduce/study.yaml     # GPU, about 40 min
```

- A study config (`config.DirectionStudyConfig`) names the model, the prompts, the site (layer and position) and the poles.
- `sparse_set.py`: the exact write of every unit of layers 0 to L - 1 at the site, and the greedy order of units that
  rebuilds r (`decompose`).
- `describe_direction.py`, steps:
  - `sweep`: the summed direction of the top-k units, removed as r is, for k in a grid; random-k and ranks 100+ are
    the controls. The pick is the smallest k that reaches 90%, 95% and 100% of r's effect on ASR (`unit_sweep`).
  - `judged`: JailbreakBench harmful and benign, replies labelled by Haiku, for r and each pick.
  - `harvest` and `report`: each picked unit's top prompts over a pool of 5271 prompts, and the judge's categories.
    Output: `describe/units.md`, in the format of the paper's table.
- `paper_ablations.py`: the paper's depth table, band ablation and set median ablation (`paper_ablations`).

## The unit pipeline for emotion vectors

```
python scripts/emotion_study.py --config experiments/<study>/study.yaml   # GPU and OpenRouter
```

- The first study (`emotion-sparse-sets`) is on the branch `archive-models-2026-12-03`: only happy steers (#124).
- Steps: `order`, `sweep`, `harvest`, `report`, per emotion (`emotion_study`).
- Steering adds the vector at the site layer. Haiku labels each reply with one emotion, neutral or broken.
- The harvest reads the stories, and the judge sees a window around each unit's peak token.

## The unit pipeline for persona vectors (Chen et al. 2025)

```
python scripts/persona_study.py --config experiments/persona-sycophancy/qwen3.yaml   # GPU and OpenRouter
```

- Steps: `generate`, `vectors`, `layer`, `order`, `sweep`, `harvest`, `report`, `ablations` (`persona_study`).
- The trait data come from the paper's repository, pinned to a commit (`datasets.persona`).
- Haiku 5.5 scores each reply for the trait and for coherence, 0 to 100, with the paper's rubrics.
  - The paper takes the expectation over GPT-4.1-mini's number log-probabilities. OpenRouter gives none for Haiku.
- The layer step picks the layer and the coef together. The coherence of the steered replies must stay at least 75.
- Steering adds the vector at the last position of each forward pass, as the paper's `response` steering.
- The ablations step needs poles of layers 0 to site - 1.

## Reports

The last two steps of every extraction make the report. `extract.py` runs them by default.

```
python scripts/extract.py --config configs/emotion_vectors_qwen3.yaml --steps tokens,report      # GPU, about 1 min
python scripts/extract.py --config experiments/refusal-llama31-ablations/refusal_llama31.yaml --steps report --device cpu  # CPU, seconds
```

- A report reads a run's saved results and writes `report.html` next to them. It loads no model.
- `emotion_neurons.reports`: a builder reads the results into Pydantic data, a Jinja template renders it.
  - A new report is a builder, a template and one entry in `REPORTS`.
- The `tokens` step scores every token of the held-out stories or val prompts against the saved vectors.
  - The reports show these as circuitsvis token views. Without them, a report has no token views.
- The direction report downloads the val instructions from the config's sources, to show each prompt with its reply.
