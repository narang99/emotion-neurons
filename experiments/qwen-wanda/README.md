# Does Wanda pruning break refusal in Qwen3-8B?

- Results, with graphs: [LOG.md](LOG.md).
- The question comes from [Mechanistically Interpreting Compression in Vision-Language Models](https://arxiv.org/abs/2603.25035).
  - It reports that 50% Wanda pruning causes a sharp drop in genuine refusal in LLaVA-13B.
- The refusal direction r, its sparse set and the five Hydra sets are those of [the Qwen experiment](../qwen/README.md).

## Scripts

- `prune.py`: prunes with llm-compressor 0.14.0 in its own environment, and saves one bit per weight (1 = kept).
- `wanda.py --step <step>`: everything else. Its docstring lists the steps and what each writes.
- `plots.py`: the graphs of the log.

## Reproduce

```bash
scripts/launch_hf_job.sh a10g-large 3h qwen-wanda-masks experiments/qwen-wanda/wanda.py prune runs/qwen-wanda/masks
INPUT=qwen-wanda-masks scripts/launch_hf_job.sh a10g-large 3h qwen-wanda-first experiments/qwen-wanda/wanda.py \
    damage "experiments/qwen-wanda/damage.csv experiments/qwen-wanda/damage.json"
uv run --with matplotlib python experiments/qwen-wanda/plots.py
```

- The masks are not committed (2 GB). They are in `s3://narang99-private/emotion-neurons/qwen-wanda-masks/out.tgz`.
