# The whole circuit behind the top refusal neuron (Qwen3-8B)

Starting at mlp L21 #9986, every node's input is traced, and the MLP neurons that build it become its children.
The search goes depth first until no new neuron is reached.

## Method

- A node's input: its mean resid_mid on 128 harmful minus 128 harmless train prompts, at r's token (8th from the end).
  - One pass reads every layer's input and every unit's mean (`full_circuit.layer_means`).
  - This input is the same for every neuron of a layer.
- Each node is traced with `neuron_input.trace` over every writer: MLP neurons of the layers below, attention writers up to its layer.
  - Greedy order, 1000 steps. Curve: the node's activation on the summed write of the top k units.
  - The greedy order rebuilds the layer's input, so it is the same for every node of a layer.
  - Only the curve depends on the neuron's own weights, and so only its cutoff does.
- Cutoff (`circuit.settled_at`): the first k where the curve has reached 90% of the whole-input activation and moves by
  at most 20% of its value until k doubles.
  - The window [k, 2k] must be whole, so k is at most 500. A curve with no such k never settles.
- Children: the MLP neurons ranked before the cutoff, at most 20, in rank order.
  - A node whose curve never settles takes them from the whole order.
  - Attention writers stay in the trace but are never children.
- Depth first over a stack. A neuron is pushed the first time any node lists it, and traced once, when popped.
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
- HF Jobs L4, torch 2.15.0+cu132, about 45 minutes, at tag `exp/refusal-circuit-full`.
  - That run let the cutoff window be cut short at k = 1000.
  - `circuit.json` and `report.html` hold its cutoffs.
  - The numbers below use the whole-window rule, recomputed from the saved curves.
  - Both rules give the same 205 nodes and the same children.
- Outputs:
  - `circuit.json`: every node, its cutoff, its children with their ranks, and its first attention writer before the cutoff;
  - `curves.json`: each node's curve at log-spaced k;
  - `units.json`: WikiText percentiles of each node and of each first attention writer;
  - `atlas/L<layer>.md`: `unit_atlas` sections for the circuit's neurons, one file per layer;
  - `report.html`: the graph by layer, and per node its curve with the cutoff, its children, its parents and its atlas link;
  - `runs/qwen/refusal_circuit_full/nodes/` (not committed, 37 MB): each node's full greedy order and curve.

## Results

### The circuit is 205 neurons, but its edges are one list per layer

- The search ended by itself at 205 neurons, in every layer from 21 to 0.
- 3246 links join them. 146 nodes have the full 20 children. 22 nodes, all in layer 0, have none.
- Nodes per layer: 1 in L21, 7 to 9 in each of L20 to L13, 5 to 16 in each of L12 to L1, and 22 in L0.
- Every layer has a single greedy order. So a node's children are the first MLP units of its layer's list, cut at its own cutoff.
  - L11: 9 nodes, 1 child set. L8: 12 nodes, 2 child sets. L19: 7 nodes, 4 child sets.
  - A neuron listed by many nodes ranks high in its layer's list. Example: mlp L6 #9498 is a child of 76 nodes.
- The links therefore say which units rebuild a layer's harmful minus harmless input. They do not say which units drive a given neuron.

### Layers 15 to 21: settled, and the neurons respond

- 47 nodes. 5 never settle. The median cutoff of the rest is 18.5.
- Median cutoff by layer: L21 261, L20 24, L19 20, L18 28, L17 23, L16 14.5, L15 10.
- The harmful minus harmless gap of the real mean activations has a median size of 2.36.
- Activation on the whole input (the input vector alone, after the norm): median size 10.6, median signed value +4.76.
  - Its sign matches the real gap's sign at 46 of 47 nodes.
- Nine of the ten nodes with the largest real gap are here. The tenth is L14 #7924.
  - L21 #9986 -6.97, L19 #4093 +6.46, L18 #9835 -5.12, L19 #5693 -4.64, L20 #9706 -4.63;
  - L15 #1889 +4.26, L14 #7924 -4.18, L15 #6937 -3.93, L17 #10713 +3.78, L18 #7664 +3.57.

### Layers 0 to 14: most curves never settle

- 158 nodes. 90 never settle. The median cutoff of the rest is 123.
- The real gap has a median size of 0.31.
- Activation on the whole input: median size 2.07, median signed value -0.11.
  - Its sign disagrees with the real gap's sign at 42 of 158 nodes.
  - So at those nodes the input vector alone pushes the neuron the other way from what harmful prompts do.
- Example: mlp L6 #9498 has a whole-input activation of +0.00 and a real gap of +0.65.

| whole-input activation, size | nodes | never settle | median cutoff of the rest |
|---|---|---|---|
| below 0.5 | 47 | 33 | 9.5 |
| 0.5 to 2 | 33 | 22 | 62 |
| 2 to 5 | 41 | 24 | 238 |
| 5 or more | 84 | 16 | 56 |

- Layer 15 is a split chosen by eye. It is where unsettled curves and sign disagreements become common.

### Where the nodes sit on WikiText

- 102 of 205 nodes have a harmful mean below p0.1 or above p99.9 of their WikiText activations.
- 24 sit between p5 and p95.
- 34 nodes have a real gap below 0.1.

### Attention writers

- 172 of 205 nodes have an attention writer before their cutoff, or anywhere in the order if they never settle.
- The first one sits at a median rank of 7.
- Each layer has one greedy order, so each layer has one first attention writer.

## Limits

- No unit was removed from the running model. The curve shows what the units could do to a node through its input vector.
- The edges are a layer-wide ranking. Edges specific to each neuron need a ranking that uses the neuron's own read.
- The cap of 20 children leaves out units before the cutoff at 145 nodes, the root included.
- Resume loads saved nodes without checking that they were made with the same steps, seed and prompts.
