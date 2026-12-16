# Refusal lives in a few extreme neurons

Code for the refusal experiments on Qwen3-8B, and for a defensive fine-tune against removing the refusal direction.

- [Qwen experiment](experiments/qwen/README.md): the two scripts, what they do, and their results.
- Library: `src/emotion_neurons/`.
  - `refusal.py` and `defense.py` run the two experiments; the other modules are their pieces.
- Earlier work, including the Llama-3.1 replication, is on the `archive` branch and the `paper-reproduction-baseline` tag ([index](archive.md)).

## Pruning

```bash
uv run --script scripts/prune.py --model Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --sparsity 0.5 --out runs/qwen-s50
```

- `scripts/prune.py` prunes with Wanda, from the llm-compressor library, and saves a normal Hugging Face model folder. It needs a GPU.

## Setup

```bash
uv sync --locked
uv run --locked pytest -q
```

- Python 3.13 and the root lockfile.
- A Hugging Face token (`hf auth login` or `HF_TOKEN`).
  - Judge steps need "Make calls to Inference Providers".
  - Gated models need read access to them.
