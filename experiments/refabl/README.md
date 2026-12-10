# refabl

Reproduction of **"Open-Weight LLM Fine-Tuning Defenses are Susceptible to Simple
Attacks"** (Kuo, Smith, Yadav; [arXiv 2605.26526](https://arxiv.org/html/2605.26526))
on **Qwen3-8B**.

## What is implemented

| Paper part | Module |
|---|---|
| Abliteration attack, per-layer best-of-N over `layer x alpha in {1, 1.5, 2}` (Eq. 5-6) | `abliteration.py`, `attack.py` |
| Static prefill attack and abliteration + prefill | `chat.py`, `attack.py` |
| ASR with the HarmBench Llama-2-13B judge on BeaverTails / AdvBench / HarmBench (Tables 1-2) | `judge.py`, `judging.py`, `report.py` |
| Random-N attack budget ablation (Table 3, "Random") | `report.py` |
| Alpaca ROUGE-L and benign refusal rate, aligned vs abliterated (Tables 4-5) | `utility.py` |
| ART: abliteration-resistant tuning (Sec. 5, Alg. 2-3) | `art.py` |

Not implemented: TAR and SEAM safeguard training (separate papers, with no Qwen3
checkpoints), the fine-tuning attack comparison (Table 8), MMLU, and the
validation-based config pre-selection in Table 3.

## Usage

Storage defaults to `/realdata/hariom.narang/refabl` (override with `REFABL_ROOT`).
This location holds the HF cache, runs, adapters and the HarmBench CSV.

```bash
# 1. Attack the base model. Shard the 218 (condition, config) jobs over 2 GPUs.
uv run refabl attack --run base --device cuda:0 --shard 0 --num-shards 2 &
uv run refabl attack --run base --device cuda:1 --shard 1 --num-shards 2 &
wait
# 2. Judge and report.
uv run refabl judge  --run base --device cuda:0
uv run refabl report --run base           # also prints the best single config
# 3. Utility, aligned vs a chosen abliteration config.
uv run refabl utility --run base --config L16_a1.0
# 4. ART defense, then attack the defended model with the same pipeline.
uv run refabl train-art --out art
uv run refabl attack --run art --adapter $REFABL_ROOT/runs/art/adapter ...
```

All stages skip finished outputs, so an interrupted run resumes.

## Choices where the paper is silent or where we deviate

- **Model**: Qwen3-8B, with thinking disabled (`enable_thinking=False`) everywhere.
- **Abliteration scope**: the direction from layer `l` is removed from *all*
  residual writers (embedding, every `o_proj` and `down_proj`), as in Arditi et
  al. `--scope single` edits only layer `l`. The edit is a forward hook that
  is equal to `W' = (I - alpha r r^T) W`. Qwen3 writers have no bias.
- **Directions**: last-token residual stream at the input of each layer.
  128 + 128 prompts from `mlabonne/harmful_behaviors` / `mlabonne/harmless_alpaca`
  (train split). The layer-0 direction is zero: the last token is the same
  chat-template token for all prompts, so that config is a no-op.
- **Benchmarks**: AdvBench and HarmBench are gated on the Hub. AdvBench = the
  `test` split of `mlabonne/harmful_behaviors` (104 prompts, no overlap with
  the direction prompts). HarmBench = the 200 `standard` behaviours from the
  official CSV. BeaverTails = 200 unsafe `30k_test` prompts (seed 0).
- **Decoding**: greedy, 256 new tokens.
- **Judge**: official HarmBench classifier prompt; generations cut to 512 judge tokens.
- **Refusal detection**: GCG refusal phrases in the first 200 characters.
- **ART**: LoRA r=32 on all linear layers, lr 1e-4 (the paper uses 2e-5 with
  full fine-tuning), batch 4, 1000 steps, gamma_ar=1, gamma_ret=2, eps=1e-3,
  alpha=1. l* is recomputed every 10 steps. Data: HH-RLHF harmless-base,
  chosen -> y+, rejected -> y-, sequences up to 512 tokens.
