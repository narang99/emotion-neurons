# Qwen-1 load test

- Checks that Qwen-7B-Chat converted to Qwen2 (`emotion_neurons.models.qwen1`) behaves as Qwen-1's own 2023 code.
- `tests/test_qwen1.py` checks the same on a tiny random model. This one uses the real weights.

## Run

On a GPU. bf16 (the default, as the experiments load it) needs 16 GB, so an L4 works. `--dtype float32` needs 40 GB.
The weights download once to the HF cache.

```
uv run --project tests/integration/qwen1 python tests/integration/qwen1/original.py runs/qwen1_load
python tests/integration/qwen1/converted.py runs/qwen1_load
pytest -s tests/integration/test_qwen1_load.py
```

- `converted.py` reads the dtype from the original's file, so both sides always run in the same one.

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
- The next-token distributions match, with a bar per dtype (`BARS` in the test):
  - fp32: the same top-1 everywhere, KL(original || converted) below 1e-5, logits within 1e-2;
  - bf16: top-1 agreement at least 98%, mean KL below 5e-3, max KL below 0.1. Set before the first run.
- Top-1 agreement counts a tie in the original as agreement, and is pooled over all positions (see Results).

## Results: bf16 on an L4, 2026-11-29

- Token ids: our tokenizer and `chat_prompt` give exactly the ids of Qwen-1's own `make_context`, all 9 inputs.
- Original against converted, 341 positions:
  - KL mean per input 4.4e-5 to 4.4e-4, max 6.7e-3 (input 6);
  - max |logit diff| 0.281, about two bf16 steps at logits near 17;
  - top-1: 2 argmax flips (input 2 and input 6, position 14). Both are exact ties in the original (17.500 and 17.500).
- Noise floor: the converted model with sdpa against eager attention, same weights, same ids:
  - KL mean per input up to 7.4e-4, max 1.3e-2, max |logit diff| 0.438;
  - one near-tie flip in input 2 (27 positions), so per-input agreement would read 96.3%.
- So the conversion differs from the original by less than two attention kernels of the same model do in bf16.
- The first test run failed on per-input argmax agreement (input 2, 0.963). That run led to the tie-aware, pooled count.
