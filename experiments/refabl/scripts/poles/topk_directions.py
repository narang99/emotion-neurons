"""Summed direction of the top-k units of each sparse order, for the attack test. GPU. ../emotion-neurons venv.

    cd ../emotion-neurons && uv run python ../refabl/scripts/poles/topk_directions.py DIR

Direction of a set (as in emotion-neurons `refusal-qwen3-atlas/sweep_k.py`): sum over its units of Δā_n w_n
(w_n = the unit's W_down or W_O column of the model in DIR/order.yaml; Δā_n = `shift` from sparse_orders.py).
Writes DIR/topk_directions.pt: {"<order>_k<k>": unit vector [d_model]} for orders greedy and rdo, k in KS,
plus the cosine of each with r_dim at the site.
"""

import sys
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import DirectionSetRunConfig
from emotion_neurons.direction_sets import writer_weights
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import stored_blocks

torch.set_grad_enabled(False)
KS = (10, 30, 100)


def main():
    directory = Path(sys.argv[1])
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((directory / "order.yaml").read_text()))
    orders = load_file(str(directory / "orders.safetensors"))
    adapter = adapter_for(cfg.model)
    model, _ = adapter.load("cpu")
    W = writer_weights(model, adapter, stored_blocks(orders)).double()
    shift = orders["shift"].double()
    r_dim = orders["direction"].double()
    out = {}
    for order in ("greedy", "rdo"):
        for k in KS:
            top = orders[f"{order}/order"][:k]
            v = W[:, top] @ shift[top]
            out[f"{order}_k{k}"] = (v / v.norm()).float()
            print(f"{order}_k{k}: cosine with r_dim {float(v @ r_dim / v.norm() / r_dim.norm()):.3f}", flush=True)
    torch.save(out, directory / "topk_directions.pt")
    print("TOPK DONE", flush=True)


if __name__ == "__main__":
    main()
