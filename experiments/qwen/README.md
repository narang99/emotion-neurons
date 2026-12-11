# Qwen3-8B refusal experiment

Run both scripts from the repository root.

## Refusal direction, sparse set, and ASR

With `OPENROUTER_API_KEY` set, run all four stages in order.

```bash
uv run --locked python experiments/qwen/refusal.py
```

For step-by-step review, pass one of these stages as `--step`. Use the same `--output-dir` throughout if you change it from `runs/qwen/refusal`.

| Stage | Work | Output under the run directory |
|---|---|---|
| `direction` | Capture training means, select the direction, and run the validation generation check | `direction/direction.json`, `direction/direction.safetensors` |
| `sparse` | Build greedy and random writer orders at the selected layer and token position | `order/orders.safetensors`, `order/parts.safetensors` |
| `generate` | Generate held-out replies for the four paper conditions | `asr/prompts.json`, `asr/replies.json` |
| `judge` | Score the replies through OpenRouter | `asr/results.json`, `asr/results.md` |

For example, start with `uv run --locked python experiments/qwen/refusal.py --step direction`. Pass `--judge-model` to choose the OpenRouter model. The default is `anthropic/claude-haiku-5.5`.

## Defense fine-tuning

```bash
uv run --project experiments/refabl --locked python experiments/qwen/defense.py --out qwen-defense
```

The shim defaults to the [paper training config](../refabl/neuron-sft.json). Use `--self-targets` to reuse the historical training targets. The [defense experiment guide](../refabl/README.md) covers adapter evaluation and OpenRouter scoring.
