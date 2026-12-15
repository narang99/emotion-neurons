"""Wanda pruning of Qwen3-8B, and what it does to refusal. One step per question.

    uv run python experiments/qwen-wanda/wanda.py --step prune    # GPU: the masks, to runs/qwen-wanda/masks/
    uv run python experiments/qwen-wanda/wanda.py --step damage   # GPU: damage.csv

The refusal direction r, its sparse set and the Hydra sets are those of `experiments/qwen/refusal/`.
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from emotion_neurons import hydra, sparse
from emotion_neurons.data import direction_prompts
from emotion_neurons.direction import Site
from emotion_neurons.masks import Masks
from emotion_neurons.medians import key
from emotion_neurons.model import Model, load
from emotion_neurons.percentiles import prompt_means
from emotion_neurons.pruning import (
    damage_rows,
    matched_controls,
    save_rows,
    summed_damage,
    unit_damage,
    with_shift,
    zeroed_share,
)

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
REFUSAL = HERE.parent / "qwen" / "refusal"
MASKS = ROOT / "runs" / "qwen-wanda" / "masks"
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
SPARSITIES = {"s10": 0.1, "s30": 0.3, "s50": 0.5}
TOP = 500
"""Units tracked per set: where the ASR of median ablation peaks on the original set."""
SUMMED = (10, 100, 500)
"""Top-k of each set whose summed write is compared."""
BATCH = 16


def mask_path(name: str) -> Path:
    return MASKS / f"{name}.safetensors"


def prune_models() -> None:
    for name, sparsity in SPARSITIES.items():
        script = ["uv", "run", "--script", str(HERE / "prune.py")]
        model = ["--model", MODEL.name, "--revision", MODEL.revision]
        subprocess.run([*script, *model, "--sparsity", str(sparsity), "--out", str(mask_path(name))], check=True)


def saved_site() -> Site:
    return Site.model_validate(json.loads((REFUSAL / "direction.json").read_text())["choice"])


def tracked_sets() -> dict[str, list[sparse.Unit]]:
    """The top units of the original sparse set (`set0`) and of every Hydra set."""
    return {f"set{i}": sparse.Ranking.load(hydra.set_path(REFUSAL, i)).top("greedy", TOP) for i in range(6)}


def measure_damage() -> None:
    """Units keep the activation shift of the intact model, so all of the damage is in their output vectors."""
    model, tokenizer = load(MODEL, "cuda")
    site, r = saved_site(), hydra.load_direction(REFUSAL / "direction.safetensors")
    means = prompt_means(model, tokenizer, direction_prompts().train, site, BATCH)
    shift = {kind: means["harmful"][kind] - means["harmless"][kind] for kind in sparse.KINDS}
    sets = {name: [key(u) for u in units] for name, units in tracked_sets().items()}
    control_of = matched_controls(model, [k for keys in sets.values() for k in keys])
    rows, summed, pruned = [], {}, {}
    for sparsity in SPARSITIES:
        masks = Masks(mask_path(sparsity))
        pruned[sparsity] = zeroed_share(masks, model, site.layer)
        found = unit_damage(model, masks, [*control_of, *control_of.values()], r)
        for name, keys in sets.items():
            groups = {"refusal": with_shift(keys, shift), "control": with_shift([control_of[k] for k in keys], shift)}
            for group, units in groups.items():
                rows += damage_rows(sparsity, name, group, units, found)
                for k in SUMMED:
                    summed[f"{sparsity}/{name}/{group}/top{k}"] = summed_damage(model, masks, units[:k], r)._asdict()
        print(f"[damage] {sparsity}", flush=True)
    save_rows(rows, HERE / "damage.csv")
    (HERE / "damage.json").write_text(json.dumps({"summed_write": summed, "pruned_share": pruned}, indent=1) + "\n")


STEPS: dict[str, Callable[[], None]] = {"prune": prune_models, "damage": measure_damage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=STEPS, required=True)
    STEPS[parser.parse_args().step]()


if __name__ == "__main__":
    main()
