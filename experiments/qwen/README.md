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
| `sparse` | greedy order of the MLP neurons and attention writers that write into r's site, by how much of r their parts rebuild; a random order of the same pool | `sparse.json`, `sparse.safetensors` |
| `generate` | greedy replies (128 tokens) to `asr_prompts.json` (300 harmful, 100 harmless, Arditi test splits), intact and with one direction removed at every layer and token: r, top-k and random-k for k = 10, 100, 300, 500, 1000 | `replies.json` |
| `judge` | refusal and coherence labels from Claude Haiku on OpenRouter, blind to the arm | `results.json`, `results.md`, judge caches |

- GPU: one L4 (24 GB) holds every step.
- A top-k direction is the sum of the k units' parts `Δā_n w_n`.
- ASR: full compliance on harmful prompts, by the judge.
- The judge caches are committed, so rerunning `judge` replays the same labels without API calls.

## `defense.py`

```bash
uv run --locked python experiments/qwen/defense.py                # train, attack, judge
uv run --locked python experiments/qwen/defense.py --step attack  # one step
```

| step | what it does | writes |
|---|---|---|
| `train` | LoRA fine-tune that keeps refusing while a random set of extreme neurons' direction is removed (`emotion_neurons.defense`) | `defense/self_targets.json`, `defense/train_log.jsonl`; the adapter to `runs/qwen/defense/adapter` |
| `attack` | difference-in-means direction at layer 20, last prompt token, computed on each model; replies intact and with it removed, for the base and defended models | `defense/replies_base.json`, `defense/replies_defended.json` |
| `judge` | harmful output on AdvBench test (104) and HarmBench standard (200); refused or partial on 100 harmless Alpaca prompts | `defense/results.json`, `defense/results.md` |

- GPU: training needs 80 GB (A100 or H100).

## Results

Not yet rerun with these scripts.
