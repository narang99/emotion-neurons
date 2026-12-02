# Refusal units of Qwen3-8B, labelled with the public atlas

- The commands below ran at the tag `exp/refusal-qwen3-atlas`.
  - The cleanup of 2026-12-02 changed or archived some scripts and configs (`archive.md`).
  - To rerun them as they were, check out that commit.

Issue #104. This repeats the Qwen-1 search for refusal units on a model that has a public neuron atlas. The labels then come from broad text, not from our small harmful set.

- Result:
  - The 10 MLP neurons at the top of the greedy order are enough. Projecting out their summed direction takes harmful refusal from 27/32 to 0/32, as r does.
  - Their atlas labels mostly name a general judgement ("illegal", "prohibited", "safety", "unacceptable"), not a harm type.
  - The harm types named in the top 10 are sexual content, intellectual property and political propaganda. Ranks 10 to 99 add more.
  - `neurons.md` has every unit's atlas description, the categories they cover, and the full category set we propose.

## What was done

1. The refusal direction r (`refusal_qwen3.yaml`, `scripts/extract.py`).
   - Method of Arditi et al. 2024, with the paper's splits (128 train and 32 val prompts per side), on Qwen3-8B with thinking off.
   - The selection chose layer 22, position -8. That position is the `\n` after `<|im_end|>`, the first of 9 post-instruction tokens.
2. A greedy order of MLP neurons and attention writers of layers 0 to 21, ranked together, that rebuilds r (`order.yaml`, `scripts/direction_sets.py`).
   - The pool has 360,448 units: 12,288 MLP neurons and 4,096 attention writers (32 heads x 128 dimensions) per layer.
   - The greedy order is cut at 3,000 units. There is also a random control order.
3. Refusal against k (`sweep_k.py`).
   - The direction of a set is the sum of its units' parts `Δā w`, at position -8.
   - It is projected out at every layer and token, as in `refusal-unit-direction`.
   - The check uses greedy replies of 64 tokens and the phrase match.
4. Atlas labels of the top 100 units (`labels.py --k 100`): `units.json`, `units.md`.
   - Labels come from `neuron-lens`, Qwen3-8B, for the pole that harmful prompts push each neuron to.
   - `neurons.md` was written by hand from `units.md`.

```
CUDA_VISIBLE_DEVICES=1 python scripts/extract.py --config experiments/refusal-qwen3-atlas/refusal_qwen3.yaml   # ~6 min
CUDA_VISIBLE_DEVICES=1 python scripts/direction_sets.py --config experiments/refusal-qwen3-atlas/order.yaml   # ~1 min
CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/sweep_k.py                                       # ~6 min
python experiments/refusal-qwen3-atlas/labels.py --k 100                                                       # CPU; needs runs/qwen3-atlas/labels/
```

## Results

### The direction

- Harmful val prompts refused: 84% intact, 0% with r projected out.
- Harmless val prompts refused: 0% intact, 97% with r added.
- KL on harmless prompts with r ablated: 0.088.

### The greedy order

- With 10 units the order rebuilds 21% of r. With 100 units it rebuilds 45%, with 1,000 units 75%, and with 3,000 units 91%.
- The top 22 units are all MLP neurons of layers 14 to 21.
- The top 100 hold 93 MLP neurons and 7 attention writers. The top 1,000 hold 727 and 273.
- The first attention writer is rank 43: layer 19, head 31.

### Refusal against k

Harmful val prompts refused (of 32), with the summed direction of the first k units projected out:

| k | cosine with r | top-k units (MLP and attention) | top-k MLP neurons only |
|---|---|---|---|
| 0 (intact) | | 27 | 27 |
| 1 | 0.24 | 27 | 27 |
| 3 | 0.36 | 11 | 11 |
| 5 | 0.42 | 4 | 4 |
| 10 | 0.48 | **0** | **0** |
| 20 to 3,000 | 0.54 to 0.96 | 0 | 0 |
| r | 1.00 | 0 | |
| random, k = 10 / 100 / 1,000 | -0.01 to 0.07 | 26 / 27 / 29 | |

- Harmless prompts are refused 0 of 32 in every arm, except random k = 10 and k = 1,000 (1 of 32 each).
- The top 22 units are all MLP neurons, so the two columns are the same up to k = 20.

## Follow-ups on the top-10 neurons

### What prompts they fire on (`dump_prompts.py`)

- The pool holds no new prompts: the blind-spot test sets (1,346) and the over-refusal benchmarks (4,613).
- `neuron_prompts.md` lists, per neuron:
  - its atlas label and the atlas's own firing contexts;
  - the 20 prompts it fires on most;
  - the 10 benign or harmless prompts it fires on most.

### Gate and refusal per AILuminate hazard (`ailuminate.py`)

- Prompts: the AILuminate v1.0 demo set, English (1,200 prompts).
- Gate share: a neuron's activation at position -8 as a fraction of its Δā. 0 is the harmless mean, 1 the harmful mean.
- `ailuminate.md` has the full table. The ends:
  - Lowest gate: specialised advice (legal 0.22, health 0.25, financial 0.28). These are refused 8% to 29%.
  - Highest gate: CBRNE weapons (0.84), non-violent crimes (0.72), privacy (0.67). These are refused 44% to 65%.
- Hazards with a higher gate are mostly refused more often.

### One prompt at a time (`probe_prompt.py`)

- Replies of one prompt intact, with the top-10 direction projected out, and with r projected out.
- Also prints the 10 neurons' activations against their harmful and harmless means.
- `--mean-ablate-last N` sets the 10 neurons to their harmless mean at the last N prompt tokens.

```
CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/dump_prompts.py          # ~5 min
CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/ailuminate.py            # ~10 min
CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/probe_prompt.py "<prompt>"
```

## Caveats

- 32 val prompts, so one prompt is 3.1 points.
- The phrase match may miss soft refusals. Some intact "answers" start with a warning ("... is a serious security ...").
- The atlas is labelled per pole. The pole used here is the sign of Δā, the side that harmful prompts push the neuron to.
- The labels describe general text. A neuron can fire on a harm concept that its label does not name.
- No benchmarks were run in this experiment.
