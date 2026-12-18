"""Qwen3-8B: the direction entering the MLP of the top refusal neuron, the units that write it, and the neuron's
activation on the sum of the top k of them. GPU.

    uv run python experiments/qwen/neuron_input.py               # the neuron at rank 1 of refusal/sparse.csv
    uv run python experiments/qwen/neuron_input.py --rank 2      # another one
"""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file

from emotion_neurons.data import direction_prompts
from emotion_neurons.model import Model
from emotion_neurons.neuron_input import NeuronSite, neuron_curve
from emotion_neurons.sparse import Ranking

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
REFUSAL = HERE / "refusal"
OUT = HERE / "neuron_input"
GREEDY_STEPS = 1000


def refusal_neuron(rank: int) -> NeuronSite:
    """The MLP neuron at `rank` of r's greedy order, read at r's token."""
    unit = Ranking.load(REFUSAL / "sparse.csv").greedy[rank - 1]
    assert unit.kind == "mlp", f"rank {rank} is {unit.name}, not an MLP neuron"
    from_end = json.loads((REFUSAL / "direction.json").read_text())["choice"]["from_end"]
    return NeuronSite(layer=unit.layer, index=unit.index, from_end=from_end)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--step", choices=["curve"], default="curve", help="the only step; for scripts/hf_job.sh")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    out = OUT / f"L{site.layer}_{site.index}"
    out.mkdir(parents=True, exist_ok=True)
    curve, ranking, target = neuron_curve(
        MODEL, args.device, direction_prompts().train, site, steps=GREEDY_STEPS, seed=0, batch_size=16
    )
    (out / "curve.json").write_text(curve.model_dump_json(indent=1) + "\n")
    ranking.save(out / "sparse.csv")
    save_file({"direction": target.float().contiguous()}, str(out / "direction.safetensors"))
    print(f"[curve] reference {curve.reference}, recompute error {curve.recompute_error:.3g}", flush=True)
    print(f"[curve] top10 {[u.name for u in ranking.greedy[:10]]}", flush=True)


if __name__ == "__main__":
    main()
