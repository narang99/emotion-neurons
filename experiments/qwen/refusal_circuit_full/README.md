# The whole circuit behind the top refusal neuron (Qwen3-8B)

Starting at mlp L21 #9986, every node's input is traced, and the MLP neurons that build it become its children.
The search goes depth first until no new neuron is reached.

## Method

- A node's input: its mean resid_mid on 128 harmful minus 128 harmless train prompts, at r's token (8th from the end).
  - One pass reads every layer's input and every unit's mean (`full_circuit.layer_means`).
- Each node is traced with `neuron_input.trace` over every writer: MLP neurons of the layers below, attention writers up to its layer.
  - Greedy order, 1000 steps. Curve: the node's activation on the summed write of the top k units.
- Cutoff (`circuit.settled_at`): the first k where the curve has reached 90% of the whole-input activation and moves by
  at most 20% of its value until k doubles.
- Children: the MLP neurons ranked before the cutoff, at most 20, in rank order.
  - A node whose curve never settles takes them from the whole order.
  - Attention writers stay in the trace but are never children.
- Depth first: the top-ranked child not yet reached goes next. Each neuron is traced once.
- Percentiles: each node's harmful and harmless means against its own activations on WikiText-2 (800 chunks of 256 tokens).

## Run

```bash
scripts/launch_hf_job.sh l4x1 12h qwen-refusal-circuit-full experiments/qwen/refusal_circuit_full.py \
    "3 6 500 1000 2000 3000 final" "experiments/qwen/refusal_circuit_full runs/qwen/refusal_circuit_full"
uv run python experiments/qwen/refusal_circuit_full_report.py      # CPU, writes report.html
```

- Each step is a node cap. The job uploads the outputs to S3 after each step, and the next step loads the saved nodes.
  - Steps 3 and 6 checked resuming: step 6 loaded the 3 saved nodes in the same order, then traced 3 more.
- `RESUME=1` makes a new job start from the last upload. This run did not need it.
- The results here are from an HF Jobs L4 with torch 2.15.0+cu132. The walk took about 45 minutes.
- Outputs:
  - `circuit.json`: every node, its cutoff, its children with their ranks, and its first attention writer before the cutoff;
  - `curves.json`: each node's curve at log-spaced k;
  - `units.json`: WikiText percentiles of each node and of each first attention writer;
  - `atlas/L<layer>.md`: `unit_atlas` sections for the circuit's neurons, one file per layer;
  - `report.html`: the graph by layer, and per node its curve with the cutoff, its children, its parents and its atlas link;
  - `runs/qwen/refusal_circuit_full/nodes/` (not committed, 37 MB): each node's full greedy order and curve.

## Results

### The circuit is 205 neurons

- The search ended by itself at 205 neurons, in every layer from 21 to 0.
- 3246 links join them. 146 nodes have the full 20 children. 22 nodes, all in layer 0, have none.
- Nodes per layer: 1 in L21, 7 to 9 in each of L20 to L13, 5 to 16 in each of L12 to L1, and 22 in L0.

### Layers 15 to 21 form a compact core

- 47 nodes. Median cutoff 20. Only 2 never settle.
- Their median activation on the whole input is 10.6.
- Nine of the ten nodes with the largest harmful minus harmless shift are here. The tenth is L14 #7924.
  - L21 #9986 -6.97, L19 #4093 +6.46, L18 #9835 -5.12, L19 #5693 -4.64, L20 #9706 -4.63;
  - L15 #1889 +4.26, L14 #7924 -4.18, L15 #6937 -3.93, L17 #10713 +3.78, L18 #7664 +3.57.
- Median cutoff by layer: L20 24, L19 38, L18 28, L17 23, L16 15, L15 10.

### Below layer 15 the trace does not settle well

- 158 nodes. Their median activation on the whole input is 2.07.
- 40 of the 42 nodes that never settle are here.
- Median cutoff by layer: 100 to 450 in L14 to L8, and 330 to 860 in L7 to L1.
- When a node's whole-input activation is near zero, the cutoff loses its meaning: the curve is divided by almost nothing.

| whole-input activation, absolute | nodes | never settle | median cutoff |
|---|---|---|---|
| below 0.5 | 47 | 19 | 468 |
| 0.5 to 2 | 33 | 10 | 615 |
| 2 to 5 | 41 | 8 | 432 |
| 5 or more | 84 | 5 | 97 |

- Example: mlp L6 #9498 has a whole input of +0.00 and a cutoff of 986. It is the child of 76 nodes, the most of any.
- Other shared neurons: L6 #7359 (60 parents), L0 #4680 (54), L0 #4206 (53), L0 #1652 (52), L0 #12072 (52), L7 #3464 (50), L14 #7924 (45).

### Where the nodes sit on WikiText

- 102 of 205 nodes have a harmful mean below p0.1 or above p99.9 of their WikiText activations.
- 24 sit between p5 and p95.
- 34 nodes have a harmful minus harmless shift below 0.1.

### Attention writers

- 172 of 205 nodes have an attention writer before their cutoff.
- The first one sits at a median rank of 7.

## Limits

- The curve shows what the units could do to a node. No unit was removed from the running model.
- Below layer 15 many nodes barely respond to harmful against harmless at their input. Their children are not a reliable trace.
- The cap of 20 children leaves out units before the cutoff at 146 nodes, the root included.
