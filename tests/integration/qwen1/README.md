# Qwen-1 load test

- Checks that Qwen-7B-Chat converted to Qwen2 (`emotion_neurons.models.qwen1`) behaves as Qwen-1's own 2023 code.
- `tests/test_qwen1.py` checks the same on a tiny random model. This one uses the real weights.

## Run

On a GPU with at least 40 GB (both sides run in fp32, about 31 GB of weights). The weights download once to the HF cache.

```
uv run --project tests/integration/qwen1 python tests/integration/qwen1/original.py runs/qwen1_load
python tests/integration/qwen1/converted.py runs/qwen1_load
pytest -s tests/integration/test_qwen1_load.py
```

- `original.py` runs in its own environment (`pyproject.toml` here): transformers 4.40.2, torch 2.3.1, python 3.11.
  - Qwen-1's remote code does not run on transformers 5. The project needs >=4.51, so the two cannot be one dependency group.
- `converted.py` runs in the project environment, on the original's token ids.
- The test is CPU only. It reads both files from `runs/qwen1_load` (or `$QWEN1_LOAD_DIR`) and skips without them.

## Inputs (`inputs.json`)

- 8 instructions in Qwen-1's chat format. The original side builds them with Qwen-1's own `make_context`.
- One long plain text, 40 repeats of a paragraph, to check positions far from the start. It stays under 2048 tokens.
  - Beyond 2048, Qwen-1's dynamic NTK and log-n attention act, and the conversion is not exact there.

## Checks

- Our tokenizer and `chat_prompt` give the same token ids as Qwen-1's own `make_context`.
- Per kept position: the same top-1 token, KL(original || converted) below 1e-5, logits within 1e-2.
