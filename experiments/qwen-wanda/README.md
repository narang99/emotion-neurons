# Does Wanda pruning break refusal in Qwen3-8B?

- Results, with graphs: [LOG.md](LOG.md). One section per question.
- The question comes from [Mechanistically Interpreting Compression in Vision-Language Models](https://arxiv.org/abs/2603.25035).
  - It reports that 50% Wanda pruning causes a sharp drop in genuine refusal in LLaVA-13B.
- The refusal direction r, its sparse set and the five Hydra sets are those of [the Qwen experiment](../qwen/README.md).

## Scripts

- `prune.py`: prunes with llm-compressor 0.14.0 in its own environment, and saves one bit per weight (1 = kept).
- `wanda.py --step <step>`: every GPU step, and the judging.
- `plots.py`: the graphs of the log. `scatters.py`: its scatter plots.
- `groups/`: how the summed directions of small groups of neurons change, as a report (`groups/report.html`).
- `paper/`: the paper's refusal tables, recounted from its released replies. No GPU needed.

## Steps

| step | writes | section of the log |
|---|---|---|
| `prune` | `runs/qwen-wanda/masks/` (not committed) | |
| `damage` | `damage.csv`, `damage.json` | 1 |
| `plain`, `higher` | `replies/plain/` | 2 |
| `benchmarks` | `benchmarks.json` | 2 |
| `sets`, `sweep` | `sets/`, `sweep/` | 3 |
| `directions` | `replies/directions/` | 3 |
| `ranges`, `set60`, `signals` | `ranges.csv`, `controls.csv`, `sets/s60.*`, `signals.csv` | 4 |
| `backup` | `backup.csv`, `replies/backup/` | 5 |
| `swaps` | `replies/swaps/` | 6 |
| `causes`, `repaired` | `replies/causes/`, `benchmarks_repaired.json` | 6 |
| `zero` | `replies/zero/` | 7 |
| `blocks` | `replies/blocks/` | 8 |
| `judge` | `outcomes.json`, `judge_cache/` | 2, 3, 5 to 8 |

## Reproduce

The masks come first. Every other GPU step reads them with `INPUT=qwen-wanda-masks`.

```bash
scripts/launch_hf_job.sh a10g-large 3h qwen-wanda-masks experiments/qwen-wanda/wanda.py prune runs/qwen-wanda/masks
INPUT=qwen-wanda-masks scripts/launch_hf_job.sh a10g-large 3h qwen-wanda-blocks experiments/qwen-wanda/wanda.py \
    blocks experiments/qwen-wanda/replies/blocks
```

Then, on any machine:

```bash
uv run python experiments/qwen-wanda/wanda.py --step judge
uv run --with huggingface_hub python experiments/qwen-wanda/paper/recount.py
uv run python experiments/qwen-wanda/paper/declines.py
uv run --with matplotlib python experiments/qwen-wanda/plots.py
```

- Judge labels are cached and committed, so judging the committed replies again asks nothing.
- A job stores its outputs in `s3://narang99-private/emotion-neurons/<job name>/out.tgz`. The masks are 2 GB.
- `replies/directions/` holds the arms the log uses: r, the top 10 and 100 random units.
  - All 70 arms are in `qwen-wanda-directions/out.tgz`.
