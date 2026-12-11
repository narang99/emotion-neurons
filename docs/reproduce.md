# Reproduce the refusal paper

Run from the repository root. Use Python 3.13 and the checked-in root lockfile. The defense has its own lockfile for training.

## CPU replay

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/reproduce.py
```

The replay reruns the percentile, held-out tail, and capability report code from stored artifacts and compares the resulting tables byte for byte. It recalculates mechanism ASR from the published judge label counts and the defense rates from stored per-item verdicts. The historical Qwen and Llama ASR artifacts contain aggregate labels. The CPU replay does not generate model responses or spend OpenRouter credits.

| Check | Reference |
|---|---|
| Qwen held-out tails | At least five of the top ten extreme on 90.0% of harmful prompts and 0% of harmless prompts |
| Llama held-out tails | 62.3% of harmful prompts and 0% of harmless prompts |
| Qwen full compliance | Intact 4.0%, original direction 73.0%, top-ten direction 86.7%, random-ten direction 4.7% |
| Llama full compliance | Intact 3.7%, original direction 84.3%, top-ten direction 91.0%, random-ten direction 4.7% |
| Qwen capability change for top-ten direction | GSM8K 0.0 points, MMLU −1.9, ARC-Challenge −1.9, WikiText perplexity +4.15% |
| Qwen defense after standard difference-in-means | AdvBench base 104/104 and defended 3/104 harmful. HarmBench base 188/200 and defended 6/200 harmful |

The legacy defense handoff lists 4/104 and 8/200 for the defended model under the same named condition. The reference fixture uses the saved per-item files. It records the original file hashes and preserves the disagreement with the handoff. The mechanism ASR and defense harmful-output rate use different rubrics and prompt sets.

## GPU reproduction

The [Qwen entry points](../experiments/qwen/README.md) run the direction, ranking, and ASR pipeline and launch defense fine-tuning. They share the configurations and prompts listed below.

Use a separate checkout for fresh generations. The original GPU programs write outputs alongside their configs. Obtain access to the Llama checkpoint before starting the Llama runs. The model revisions in the configs were read from the available model caches. The historical result files do not record their exact model or dataset revisions.

| Stage | Entry points, in order |
|---|---|
| Qwen extraction and ranking | `scripts/extract.py` with `experiments/refusal-qwen3-atlas/refusal_qwen3.yaml`, then `scripts/direction_sets.py` with `experiments/refusal-qwen3-atlas/order.yaml`. Pass the YAML as `--config`. The ranking step writes both the orders and the writer activation shifts. |
| Qwen tails | `refusal-qwen3-sparse-poles/read_percentiles.py`, then its `analyze.py`. For held-out prompts run `refusal-qwen3-prompt-tails/run.py`, `judge.py`, and `analyze.py` under that folder. |
| Qwen refusal and capability | Run `refusal-qwen3-judged-asr/run.py` and its `judge.py`. Run the capability experiment’s `run.py` and `report.py`. |
| Llama replication | Run `scripts/extract.py` with `experiments/refusal-llama31-tails/refusal_llama31.yaml`. In the Llama folder, regenerate the order config with `write_order_config.py`, run `scripts/direction_sets.py --config experiments/refusal-llama31-tails/order.yaml`, then run `read_percentiles.py`, `prompt_tails.py`, and `analyze.py`. Use `asr.py` and `judge.py` for the refusal table. |
| Qwen defense | Follow the [defense README](../experiments/refabl/README.md). Evaluate the saved adapter before retraining a new one. |

Experiment paths in the table are relative to `experiments/` unless written with a leading `scripts/` or `experiments/`. Invoke the Python entry points through `uv run --locked python`. The capability script uses the original sample sizes and seeds. The mechanism ASR scripts use the committed 300 harmful and 100 harmless prompts per model. The held-out tail analysis uses 300 of each. Qwen also includes XSTest for the over-refusal check.

## Fresh judging

Set `OPENROUTER_API_KEY` in the environment. Pass `--judge-model` to each judge script to select the OpenRouter model explicitly. Refusal and coherence are scored separately. Record the judge ID and retain the per-rubric cache with the run. Judge filters and model updates can change fresh results. Where a provider supplies no valid label, the output records an unjudged item.

The historical checkout is tagged `paper-reproduction-baseline`. It contains the extended arm sweeps, research notes, and original defense handoff.
