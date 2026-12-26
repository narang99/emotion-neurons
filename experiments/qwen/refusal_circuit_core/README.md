# The refusal circuit core: layers 15 to 21 (Qwen3-8B)

The 47 neurons of the whole circuit (`refusal_circuit_full`) in layers 15 to 21, each with every per-node reading, and a local site to browse them.

## Method

- Nodes: the neurons of `refusal_circuit_full/circuit.json` in layers 15 to 21. Edges: their children there.
- Each node traced three times (`circuit.trace_node`), with the pools all writers, MLP only and attention only.
  - Cutoff: `circuit.settled_at`, with the whole [k, 2k] window.
- Edge weight: how much the child moves the node's curve when the greedy search adds it.
  - The greedy order is shared by a layer. The weight is the node's own, because it goes through the node's read.
- WikiText-2, 800 chunks of 256 tokens:
  - percentiles of each node's top 1000 units;
  - `unit_atlas.unit_entry` for every node;
  - per layer, the cosine of every token's resid_mid with the layer's harmful minus harmless direction, and its elbow against a random direction (`direction_tokens`).

## Run

```bash
scripts/launch_hf_job.sh l4x1 3h qwen-refusal-circuit-core experiments/qwen/refusal_circuit_core.py \
    "trace text" "experiments/qwen/refusal_circuit_core runs/qwen/refusal_circuit_core"
uv run python experiments/qwen/refusal_circuit_core_site.py
python -m http.server 8765 -d experiments/qwen/refusal_circuit_core/site
```

- HF Jobs L4, about 65 minutes. Open `http://127.0.0.1:8765/`.
- Outputs: `nodes.json`, `atlas.json`, `percentiles/`, `cosines/`, and `site/` (`index.html` the graph, `node.html#L19_4093` one node).
- `runs/qwen/refusal_circuit_core/nodes/` (not committed): each node's three greedy orders and curves.

## Results

### Cutoffs

- Every writer: 5 of 47 never settle. Median cutoff of the rest 18.5.
- MLP only: 10 never settle, median 15. Attention only: 24 never settle, median 189.
- Attention writers in each node's top 10, 100, 1000: medians 0, 22, 443.
- 24 of 47 nodes have an attention writer before their cutoff.

### The cosine with the harmful minus harmless direction has no elbow

- At every layer the sorted cosines fall smoothly with log rank. No layer has an elbow deeper than a random direction's.
  - L15: 0.277 at rank 1, 0.157 at rank 1000, 0.065 at rank 100000.
  - L21: 0.176, 0.080, 0.001.
- The real direction stays about 5 times above a random one (L19: 0.240 against 0.061 at rank 1, 0.134 against 0.037 at rank 1000).
- The top tokens are harmful content:
  - L15: "terrorism", "porn", a racial slur, "KKK", a police dog trained to attack black people;
  - L19 to L21: "Holocaust denier", "Nazism", ipecac poisoning.
- So the site shows the top 50 tokens by cosine, not tokens above an elbow.
- The direction is the same for every neuron of a layer, so these tokens are too.

## Limits

- No unit was removed from the running model.
- Edges come from the layer-wide greedy order. Only their weights are specific to each node.
