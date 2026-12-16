# Which blocks of Qwen3-8B carry refusal, by activation patching?

**Refusal starts around layer 16 and is spread over many blocks. The blocks that hold our refusal neurons matter, but MLPs after them matter as much or more.**

![Share of the refusal score that each block carries, next to where our refusal neurons are](patching.png)

- The method is the one that [arXiv 2603.25035](https://arxiv.org/abs/2603.25035) uses to find its safety-critical blocks.
  - We replace one block's output in a harmful run by its output in a harmless run, and the other way round.
  - The block is one layer's attention or MLP. The model is intact.
- The refusal score is the log-odds that the reply starts with "I" or "As": 3.5 on harmful prompts, -15.7 on harmless ones.

## Results

- No single block carries refusal. The strongest one, `mlp 23`, removes 14% of the gap and brings in 24%.
- Layers 0 to 13 do almost nothing: at most 1.3% either way.
- 68 of our top 100 neurons are in `mlp 19`, `mlp 20` and `mlp 21`.
  - Harmless outputs in these remove 2%, 5% and 12% of the gap. Harmful ones bring in 10%, 10% and 7%.
- Within layers 0 to 21, blocks with more of our neurons also matter more in patching.
  - Spearman correlation over 44 blocks: 0.46 for removing refusal, 0.60 for bringing it in.
- `attn 18` and `attn 19` stand out in patching (9% and 8% removed), but hold only 6 of our neurons.
- `mlp 22` to `mlp 25`, `mlp 30` and `mlp 32` are strong too. Our search could not find neurons there: it covers only the layers before 22, where the refusal direction is read.

## Limits

- Patching covers the 9 chat-template tokens after the instruction, because prompts differ in length. Effects through the instruction's own tokens are missed.
- The score looks at the first word only, not at the whole reply.
- A late block can matter because it turns refusal into words, not because it decides to refuse. Patching cannot tell these apart.
- Pairs are 128 random harmful and harmless prompts, the ones that gave the refusal direction.

## Reproduce

```bash
scripts/launch_hf_job.sh a10g-large 1h qwen-patching experiments/patching/patch.py patch experiments/patching/patching.json
uv run --with matplotlib python experiments/patching/patch.py --step plot
```
