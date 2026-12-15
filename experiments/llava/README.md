# Refusal in LLaVA-v1.6 13B, before and after Wanda pruning

- Results, with graphs: [LOG.md](LOG.md).
- This is the model of [Mechanistically Interpreting Compression in Vision-Language Models](https://arxiv.org/abs/2603.25035).
- The questions and methods are those of [the Wanda experiment on Qwen](../qwen-wanda/README.md).

## Scripts

- `language_model.py`: saves LLaVA's language model as a plain Llama checkpoint, so the text pipeline can read it.
- `refusal.py`: the refusal direction, the neurons that write it, and the replies without them. Text prompts.
- `pruning.py`: prunes the language model, then tests refusal and the repair of the refusal neurons.
- `vlmsafe.py`: the paper's 226 pairs of text requests with their images.
- `paper.py`: the replies of the paper's pruned models and ours, judged alike.
- `plots.py`: the graphs of the log.

## Reproduce

```bash
scripts/launch_hf_job.sh a100-large 4h llava-refusal experiments/llava/refusal.py \
    "direction sparse medians generate" experiments/llava/refusal
INPUT=llava-refusal scripts/launch_hf_job.sh a100-large 5h llava-pruning experiments/llava/pruning.py \
    "prune sets replies" "runs/llava/masks experiments/llava/sets experiments/llava/replies"
uv run python experiments/llava/refusal.py --step judge
uv run python experiments/llava/pruning.py --step judge
uv run python experiments/llava/paper.py
uv run --with matplotlib python experiments/llava/plots.py
```

- The masks are not committed (about 3 GB). They are in `s3://narang99-private/emotion-neurons/llava-pruning/out.tgz`.
