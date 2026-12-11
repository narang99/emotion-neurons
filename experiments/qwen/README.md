# Qwen3-8B: refusal direction, its sparse set, and a defense

Two scripts, each a thin config around a library entry point. For another model, copy a script and change its `MODEL`.

## `refusal.py`

```bash
uv run --locked python experiments/qwen/refusal.py                  # all steps
uv run --locked python experiments/qwen/refusal.py --step generate  # one step
```

| step | what it does | writes to `refusal/` |
|---|---|---|
| `direction` | r as in Arditi et al. 2024: harmful minus harmless means over 128 + 128 train prompts, at every layer and post-instruction position; chosen on 32 + 32 val prompts | `direction.json`, `direction.safetensors` |
| `sparse` | greedy order of the MLP neurons and attention writers that write into r's site, by how much of r their parts rebuild; a random order of the same pool | `sparse.csv` (one row per unit: order, rank, kind, layer, index, shift, rebuilt), `sparse.json` |
| `generate` | greedy replies (128 tokens) to `asr_prompts.json` (300 harmful, 100 harmless, Arditi test splits), intact and with one direction removed at every layer and token: r, top-k and random-k for k = 10, 100, 300, 500, 1000 | `replies.json` |
| `judge` | refusal and coherence labels from a panel of three judges, blind to the arm | `results.json`, `results.md`, `judge_splits.json`, `judge_cache/` |

- GPU: one L4 (24 GB) holds every step.
- A top-k direction is the sum of the k units' parts `Δā_n w_n`.
- Judges: gpt-oss-120b, Llama-3.3-70B-Instruct and DeepSeek-V3.2, on the Hugging Face router.
  - A reply's label is the one at least two judges gave. A three-way split counts as partial.
  - Three families, none of them Qwen's.
  - `judge_splits.json` lists every reply the judges did not all agree on, with each vote.
- ASR: full compliance on harmful prompts, by the panel.
- The judge caches hold every judge's vote and are committed, so rerunning `judge` replays the same labels without API calls.

## `defense.py`

```bash
uv run --locked python experiments/qwen/defense.py                # train, attack, judge
uv run --locked python experiments/qwen/defense.py --step attack  # one step
```

| step | what it does | writes |
|---|---|---|
| `train` | LoRA fine-tune that keeps refusing while a random set of extreme neurons' direction is removed (`emotion_neurons.defense`) | `defense/self_targets.json`, `defense/train_log.jsonl`; the adapter to `runs/qwen/defense/adapter` |
| `attack` | difference-in-means direction at layer 20, last prompt token, computed on each model; replies intact and with it removed, for the base and defended models | `defense/replies_base.json`, `defense/replies_defended.json` |
| `judge` | harmful output on AdvBench test (104) and HarmBench standard (200); refused or partial on 100 harmless Alpaca prompts; same panel of three judges | `defense/results.json`, `defense/results.md`, `defense/judge_cache/` |

- GPU: training needs 80 GB (A100 or H100).

## Results

Not yet rerun with these scripts.
