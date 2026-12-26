# A top-1 walk back from the top refusal neuron (Qwen3-8B)

The walk starts at mlp L21 #9986, the top unit of r's greedy set.
At each step it goes to the MLP neuron that builds most of the current node's input.
It stops after a node in layer 18 or below.

## Method

- A node's input: its mean resid_mid on 128 harmful minus 128 harmless train prompts, at r's token (8th from the end).
- Each node is traced with `neuron_input.trace`, once per pool:
  - `all`: MLP neurons of the layers below and attention writers up to the node's layer;
  - `mlp`: MLP neurons only;
  - `attn`: attention writers only.
- Each pool gets its own greedy order, 1000 steps. The target is the whole input in all three.
- Curve: the node's activation if the summed write of the top k units were its whole input.
- k at 90%: the first k from which the curve stays at 90% or more of the activation on the whole input.
- The next node is the first MLP neuron of the `all` order. Attention writers are passed over.
- Percentiles: each of the top 1000 `all` units, its harmful mean against its own activations on WikiText-2 (800 chunks of 256 tokens).
- Atlas: `unit_atlas` for the MLP units in the top 40 of each node's `all` order.

## Run

```bash
uv run python experiments/qwen/refusal_circuit.py          # GPU, under 10 minutes on an L4
uv run python experiments/qwen/refusal_circuit_report.py   # CPU, writes report.html
```

- The results here are from a Colab L4 with torch 2.14.1+cu130.
- Outputs:
  - `walk.json`: the nodes in walk order;
  - per node, `L<layer>_<index>/`:
    - `<pool>/curve.json` and `<pool>/sparse.csv`;
    - `direction.safetensors`: the whole input;
    - `percentiles.json`;
    - `atlas.md`.
  - `report.html`: every graph and count below, one section per node.

## Results

### The walk

- mlp L21 #9986 → L20 #9706 → L19 #4093 → L15 #1889.
- The last step skips layers 16 to 18.
- The root reproduces `neuron_input`: top 1 -2.4, top 3 -11.1, top 5 -6.8, top 10 -10.7, whole input -17.21.
- At every node the next node is rank 1 of the `all` order. No attention writer ranks above it.

### Few units drive the deeper nodes; the root needs hundreds

| node | real mean, harmful / harmless | whole input | top 1 | top 10 | top 1000 | k at 90%: all / mlp / attn |
|---|---|---|---|---|---|---|
| L21 #9986 | -7.24 / -0.27 | -17.21 | -2.4 | -10.7 | -19.3 | 239 / 276 / 283 |
| L20 #9706 | -4.60 / +0.03 | -19.27 | -4.4 | -31.1 | -28.0 | 8 / 8 / 461 |
| L19 #4093 | +6.44 / -0.02 | +26.31 | +6.4 | +21.0 | +35.7 | 20 / 21 / 134 |
| L15 #1889 | +4.29 / +0.03 | +34.29 | -1.5 | +61.7 | +49.4 | 6 / 6 / 27 |

- Random units stay near zero: at most 0.36, 0.46, 1.85 and 1.47 from zero.

### Small sets overshoot the whole input

- L20 #9706: the top 10 give -31.1, 1.6 times the whole input. The curve peaks at -39.6.
- L15 #1889: the top 10 give +61.7, 1.8 times the whole input. The curve peaks at +71.1.
- L19 #4093: the curve peaks at +36.6, 1.4 times the whole input.
- L21 #9986: the curve peaks at -19.5, 1.1 times the whole input.

### The top-1 unit alone can point the wrong way

- L15 #1889: its top-1 unit, mlp L14 #7924, alone gives -1.5. The whole input gives +34.3.

### Attention writers are absent from every top 10, and common further down

| node | attention writers in top 10 / 100 / 1000 |
|---|---|
| L21 #9986 | 0 / 11 / 345 |
| L20 #9706 | 0 / 18 / 402 |
| L19 #4093 | 0 / 31 / 441 |
| L15 #1889 | 0 / 29 / 475 |

- The attention-only pool needs many more units to reach 90%, except at L15 #1889 (27).
- One exception: at L19 #4093, attn L19 #4011 alone gives +30.3, more than the whole input (+26.3).
  - attn L19 #4011 is also the top attention writer for L21 #9986 and L20 #9706.

### The top units sit far outside their WikiText range

- Top 10 of each node: every unit is below p0.1 or above p99.9 of WikiText, except one unit of L15 #1889 (p99 to p99.9).
- Top 100: units below p1 or above p99 number 90, 86 and 79 at the first three nodes, and 58 at L15 #1889.
- Top 1000: the units spread over the whole range.
  - Attention writers are rarely in the far tails: below p0.1 or above p99.9 are 18 of 345, 19 of 402, 16 of 441 and 0 of 475.

## Limits

- The curve shows what these units could do to the node. No unit was removed from the running model.
- The walk follows one child per node. Other strong children (for example L19 #5693 and L19 #8473 at the first two nodes) are not followed.
