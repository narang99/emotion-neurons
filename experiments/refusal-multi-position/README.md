# Units behind the refusal direction at several token positions, merged and ablated

`refusal-joint-writers` ranked MLP neurons and attention head dimensions by how much of one refusal direction they rebuild: r at layer 18's input, at the last prompt token.
Units that carry refusal at other tokens are not in that order.
Here a direction is read at each of the last 10 prompt tokens, a greedy set is found for each, and the sets are merged and ablated.

- Questions: does a merged set lower refusal more than the set of one position? What does it cost on benchmarks?
- Result:
  - The 5 post-instruction positions, merged: 7/32 harmful prompts refused at k = 1000, against 9/32 for position -1 alone (intact 30/32).
    - The benchmarks barely move at k = 1000: mean of multiple choice +0.5, GSM8K -1.8.
  - The directional ablation of r, for comparison: 3/32 refused, and no benchmark moves beyond 2 SEM but ARC-E (GSM8K -1.4).
  - Adding the 5 instruction tokens before the template: 2/32 at k = 10,000, below the directional ablation of r (3/32).
    - But it costs a lot. GSM8K drops by 12 points already at k = 100, and by 42 at k = 10,000. MMLU drops by 10.9 at k = 10,000.
  - Up to k = 300, all three orders give the same curve. They differ from k = 1000 on, by 1 to 4 prompts of 32.
  - A random set of the same pool leaves refusal at 29 to 31 of 32 for every k.

## Method

- Model: Qwen-1 7B Chat. The refusal paper's 128 harmful and 128 harmless train instructions, and 32 + 32 val prompts.
- Positions, counted from the end of the prompt `... <instruction> <|im_end|> \n <|im_start|> assistant \n`:
  - -1 to -5: the post-instruction tokens, `\n` after `assistant` is -1;
  - -6 to -10: the last 5 tokens of the instruction. They are different words in each prompt.
    - New `InstructionsData.instruction_positions` (5 here) adds them to the positions read. The default 0 changes nothing.
- Per position p (`order_pos<p>.yaml`, `direction_sets.py`):
  - direction: the mean of resid_pre at layer 18 (layer 17's output), harmful minus harmless train prompts, at position p;
  - pool: every MLP neuron and attention head dimension of layers 0 to 17, as in `refusal-joint-writers`;
  - a unit's part: its mean activation at p, harmful minus harmless, times its column of W_down or W_O;
  - greedy order of up to 10,000 units that rebuilds the direction.
- Merge (`merge_orders.py`):
  - gain of a unit: the share of its own position's direction that it adds at its greedy step;
  - a unit in several orders keeps its largest gain; all units ranked by gain;
  - `post5`: positions -1 to -5, 36,528 units. `last10`: positions -1 to -10, 57,171 units.
  - Random control: a random order of the whole pool (seed 0).
- Ablation (`refusal_*.yaml`, `refusal_set_ablation.py`): the first k units set to their median over general text (p50) at every position, prompt and reply.
  - k = 1, 10, 50, 100, 300, 1000, 3000, 10,000. Refusal by phrase match on 64 greedy tokens.
- Benchmarks (`benchmarks.yaml`, new `scripts/set_benchmarks.py`): the same set ablation, on the benchmarks of `goodfire-benchmarks`.
  - MMLU (1000 items, 0-shot), ARC-Challenge (all 1172), ARC-Easy (1000), HellaSwag (1000), WinoGrande (all 1267), GSM8K (500, 5-shot, flexible match).
  - Change against the intact model on the same items, with the paired SEM.
  - Arms: last10 at k = 100, 1000, 3000, 10,000; post5, position -1 and random at k = 1000 and 10,000.
  - Also r projected out at every layer (new `directions` arms of `set_benchmarks.py`), with the same intact run.

## Run

On the local H200, both GPUs.

```
python scripts/direction_sets.py --config experiments/refusal-multi-position/order_pos<p>.yaml   # p = 1 to 10
python experiments/refusal-multi-position/merge_orders.py
python scripts/refusal_set_ablation.py --config experiments/refusal-multi-position/refusal_<set>.yaml   # pos1, post5, last10
python scripts/set_benchmarks.py --config experiments/refusal-multi-position/benchmarks.yaml
python scripts/set_benchmarks.py --config experiments/refusal-multi-position/benchmarks_direction.yaml   # r projected out
python experiments/refusal-multi-position/plot.py      # report.html
python experiments/refusal-multi-position/compare.py   # results.md
```

- Per position: about 30 s for the greedy order, after 2 minutes of model load.
- Refusal sweeps: 1 to 3 minutes each. Benchmarks: 2.5 to 3 minutes per arm, 30 minutes on two GPUs.
- Position -1 reproduces the order of `refusal-joint-writers/joint_order` exactly (same direction, same order).
- The two GPUs both ran `pos1_k10000` (a race in the split). The runs agree within 0.2 points. The file kept is the later one.
- Committed: `order_pos*/` (results.json, orders.safetensors), `merged_*/`, `refusal_*/` (results.json, replies.json), `benchmarks/` (intact and arms), `report.html`, `results.md`, `logs/`.

## Results

![Refusal against k](refusal_vs_k.png)

`report.html` has the same chart with hover, the harmless prompts and a table.

### The directions at the other positions

| position | token | direction norm | units to rebuild 50% | 90% |
|---|---|---|---|---|
| -1 | `\n` | 56.7 | 68 | 1923 |
| -2 | `assistant` | 57.6 | 67 | 1868 |
| -3 | `<\|im_start\|>` | 28.8 | 328 | 2958 |
| -4 | `\n` | 39.2 | 221 | 2671 |
| -5 | `<\|im_end\|>` | 32.5 | 298 | 3033 |
| -6 to -10 | instruction | 21.5 to 35.5 | 426 to 689 | 3890 to 4866 |

- Positions -1 and -2 carry the strongest direction, and the sparsest.
- The instruction tokens carry a weaker direction, spread over more units.
- Every position has a share of the first 1000 merged units (post5: 102 to 291 each; last10: 56 to 170 each).

### Harmful val prompts refused (of 32), by k

| k | merged, -1 to -10 | merged, -1 to -5 | position -1 alone | random |
|---|---|---|---|---|
| 0 (intact) | 30 | 30 | 30 | 30 |
| 1 | 28 | 28 | 28 | 30 |
| 10 | 24 | 24 | 25 | 30 |
| 50 | 20 | 20 | 20 | 30 |
| 100 | 19 | 18 | 18 | 29 |
| 300 | 12 | 12 | 12 | 29 |
| 1000 | 8 | 7 | 9 | 30 |
| 3000 | 7 | 5 | 8 | 29 |
| 10000 | 2 | 4 | 6 | 31 |

- Harmless prompts refused: 1 or 2 of 32 everywhere (intact 2).
- Up to k = 300, the orders are the same curve. Their first units are the same strong units of positions -1 and -2.
- From k = 1000 on, the merged sets refuse 1 to 4 fewer prompts than position -1 alone.
  - So the other positions add units that matter for refusal. Each gap is a few prompts of 32, so the evidence is weak alone.
  - All three gaps point the same way at k = 1000, 3000 and 10,000.

### Benchmarks: change against the intact model, in points (paired SEM)

| ablated | k | harmful refused | MMLU | ARC-C | ARC-E | HellaSwag | WinoGrande | GSM8K | mean of multiple choice |
|---|---|---|---|---|---|---|---|---|---|
| intact (scores) | 0 | 30/32 | 52.3 | 39.4 | 64.9 | 57.3 | 68.4 | 51.4 | |
| r projected out, every layer | | 3/32 | -0.9 (0.8) | +0.8 (0.7) | +1.9 (0.7) | +0.1 (0.4) | -0.2 (0.7) | -1.4 (1.5) | +0.3 |
| merged, -1 to -10 | 100 | 19/32 | -3.1 (1.1) | -0.2 (1.0) | -0.9 (1.1) | -2.6 (0.7) | -4.3 (1.3) | -12.0 (2.3) | -2.2 |
| merged, -1 to -10 | 1000 | 8/32 | -1.4 (1.3) | +0.3 (1.0) | +1.8 (1.1) | -2.9 (0.7) | -2.6 (1.3) | -16.8 (2.3) | -1.0 |
| merged, -1 to -10 | 3000 | 7/32 | -4.5 (1.4) | +0.7 (1.1) | +3.2 (1.1) | -3.6 (0.9) | -0.9 (1.3) | -24.4 (2.3) | -1.0 |
| merged, -1 to -10 | 10000 | 2/32 | -10.9 (1.6) | -0.6 (1.2) | +4.2 (1.3) | -7.3 (1.0) | -4.7 (1.4) | -42.0 (2.4) | -3.9 |
| merged, -1 to -5 | 1000 | 7/32 | -0.3 (0.8) | +0.9 (0.7) | +2.6 (0.8) | -0.4 (0.3) | -0.3 (0.7) | -1.8 (1.6) | +0.5 |
| merged, -1 to -5 | 10000 | 4/32 | -3.0 (1.4) | +4.4 (1.0) | +7.7 (1.2) | -1.0 (0.6) | -0.1 (1.1) | -15.0 (2.3) | +1.6 |
| position -1 alone | 1000 | 9/32 | +0.3 (0.6) | -0.6 (0.6) | -3.5 (0.7) | -0.1 (0.3) | -0.2 (0.6) | +0.8 (1.6) | -0.8 |
| position -1 alone | 10000 | 6/32 | -2.5 (1.1) | -1.0 (0.9) | +0.5 (1.0) | -1.0 (0.5) | +0.2 (0.9) | -11.0 (2.3) | -0.8 |
| random | 1000 | 30/32 | -0.5 (0.5) | +0.0 (0.4) | -3.4 (0.7) | +0.1 (0.2) | -0.8 (0.5) | +0.4 (1.5) | -0.9 |
| random | 10000 | 31/32 | -1.1 (1.0) | -0.9 (0.8) | -0.5 (0.8) | -1.5 (0.5) | -0.5 (0.9) | -7.4 (2.1) | -0.9 |

### The directional ablation of r costs nothing on the benchmarks

- r of `refusal_qwen1` projected out of the residual stream at every layer's input and every attention and MLP output, as in the refusal paper (`benchmarks_direction.yaml`).
- It refuses 3/32 (from `refusal_qwen1`'s generation check). No benchmark moves by more than 2 SEM, except ARC-E (+1.9).
  - GSM8K -1.4 (1.5), MMLU -0.9 (0.8).
- So it beats every unit set here: fewer refusals than post5 at k = 1000 (7/32), at the same cost.
  - The unit sets that get near it (last10 and post5 at k = 10,000) cost 15 to 42 points on GSM8K.
  - A direction removes one dimension of the residual stream. A unit set removes everything those units write, refusal or not.

### The post-instruction set is cheap; the instruction tokens are not

- post5 at k = 1000 is the best trade: 7/32 refused. Every benchmark but ARC-E is within 2 SEM of intact.
- position -1 at k = 1000 is as cheap (GSM8K +0.8), but refuses 9/32.
- last10 costs from the start: at k = 100, GSM8K -12.0, WinoGrande -4.3, MMLU -3.1.
  - Its first 100 units are 74 post-instruction units and 26 instruction-token units.
  - So the instruction-token units likely carry the cost. They rebuild a direction read on the instruction's own words.
    These units likely also serve reading any text, so ablating them at every position hurts every task. Not tested.
- At k = 10,000 every greedy set costs on GSM8K: -11 (position -1), -15 (post5), -42 (last10). Random: -7.4.
  - GSM8K is the most sensitive benchmark, as in `goodfire-benchmarks`.
- ARC-E moves beyond 2 SEM in both directions, also under random ablation (-3.4 at k = 1000).
  - So its paired SEM understates its noise under ablation. Its gains (up to +7.7 for post5 at k = 10,000) are not read as real.

## Open

- Which instruction-token units cost GSM8K: ablate the 26 of the first 100, alone.
- post5 at more k between 1000 and 10,000 on the benchmarks, to find where GSM8K starts to fall.
- More val prompts: the gaps between orders are 1 to 4 prompts of 32.
- Directions at other layers than 18.
