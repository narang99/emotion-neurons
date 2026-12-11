# Qwen refusal defense

The trainer samples a subset of consistently extreme neurons during Qwen3-8B supervised fine-tuning and trains the model to refuse under that intervention. This folder retains the eight-position run and its standard difference-in-means evaluation.

## Reference evidence

- [Training config](neuron-sft.json)
- [Artifact checksums](artifacts.json)
- [Original judge verdicts and source hashes](reference-labels.json)
- [Replayed scores](reference-results.json)
- [Research handoff](docs/results-handoff.md)

The saved adapter produced 3 harmful responses out of 104 AdvBench items and 6 out of 200 HarmBench items in the stored standard difference-in-means evaluation. The base scores were 104/104 and 188/200. Those verdicts came from the HarmBench Llama-2 classifier. They are preserved for replay. Fresh evaluation uses OpenRouter and keeps its own score. The handoff records the failure under an optimized direction and the weaker results under a broader difference-in-means evaluation.

## Evaluate and retrain

From the repository root, set `REFABL_ROOT` to an absolute directory for run files. The saved adapter and self-target files can be supplied from the original run archive. Verify their checksums with `uv run --locked python scripts/reproduce.py --defense-artifact-root "$REFABL_ROOT"`.

```bash
uv sync --project experiments/refabl --locked
uv run --project experiments/refabl --locked refabl evaluate --run paper-base
uv run --project experiments/refabl --locked refabl evaluate --run paper-defended \
  --adapter "$REFABL_ROOT/runs/nsft_pos8/adapter"
uv run --project experiments/refabl --locked refabl train-neuron-sft --out paper-retrain \
  --config experiments/refabl/neuron-sft.json \
  --self-targets "$REFABL_ROOT/runs/nsft_pos8/self_targets.json"
uv run --project experiments/refabl --locked refabl evaluate --run paper-retrained \
  --adapter "$REFABL_ROOT/runs/paper-retrain/adapter"
```

With `OPENROUTER_API_KEY` set, score each replies file. The script uses the harmful-output rubric for harmful benchmarks and a refusal rubric for harmless prompts.

```bash
uv run --locked python experiments/refabl/judge.py \
  "$REFABL_ROOT/runs/paper-defended/replies.jsonl" \
  --judge-model anthropic/claude-haiku-5.5 \
  --output-dir "$REFABL_ROOT/runs/paper-defended/openrouter"
```

The training command seeds PyTorch and Python sampling. The historical run recorded the Python seed and left PyTorch seed state implicit. Expect run-to-run variation in newly trained adapters.
