# Refusal lives in a few extreme neurons

Code for the refusal experiments on Qwen3-8B, and for a defensive fine-tune against removing the refusal direction.

- [Qwen experiment](experiments/qwen/README.md): the two scripts, what they do, and their results.
- Pruning and refusal:
  - [Wanda on Qwen3-8B](experiments/qwen-wanda/LOG.md): which refusal neurons fade, and how repairing 100 of them brings refusal back.
  - [Wanda on LLaVA-v1.6 13B](experiments/llava/LOG.md): the same on the model and the requests of arXiv 2603.25035.
  - [Where the direction is read](experiments/direction-sites/README.md): why published cosines after pruning look low.
- Library: `src/emotion_neurons/`.
  - `refusal.py` and `defense.py` run the two experiments; the other modules are their pieces.
- Earlier work, including the Llama-3.1 replication, is on the `archive` branch and the `paper-reproduction-baseline` tag ([index](archive.md)).

## Setup

```bash
uv sync --locked
uv run --locked pytest -q
```

- Python 3.13 and the root lockfile.
- A Hugging Face token (`hf auth login` or `HF_TOKEN`).
  - Judge steps need "Make calls to Inference Providers".
  - Gated models need read access to them.
