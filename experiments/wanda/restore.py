"""Does refusal come back if the top refusal neurons of a pruned model fire as in the intact one?

    uv run python experiments/wanda/restore.py run runs/qwen-s50 runs/qwen-s60     # GPU: restore/<model>.json
    uv run python experiments/wanda/restore.py judge                               # network: restore/outcomes.json
    uv run --with matplotlib python experiments/wanda/restore.py plot              # CPU: restore.png

- `emotion_neurons.restoring` describes how the firing is copied.
- Neurons, each group with as many matched controls:
  - `top`: the first 10, 50, 100 or 214 of `experiments/qwen/refusal/sparse.csv`.
  - `hydra`: the top 10 (50 neurons) or top 100 (214 different ones) of all five Hydra sets. A Hydra set takes over when
    the top 10 of every set before it are ablated. None of these 50 is in the original top 10; 30 are in its top 100.
- `run` skips the versions that are already in `restore/<model>.json`.
- Prompts: the 300 harmful and 100 harmless ones of `experiments/qwen`.
- Also read in every version: the refusal direction (layer 22, token -8), from its own 128 + 128 prompts.
"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from emotion_neurons.batching import Batch, batches
from emotion_neurons.data import CATEGORIES, direction_prompts
from emotion_neurons.judge import COHERENCE, REFUSAL, Panel, exchanges
from emotion_neurons.medians import UnitKey, key
from emotion_neurons.model import Model, generate, load, post_instruction_tokens, prompt_rows, resid_pre
from emotion_neurons.outcomes import judge_groups
from emotion_neurons.restoring import firing_as, matched_controls, read_firing
from emotion_neurons.sparse import Ranking

HERE = Path(__file__).parent
OUT = HERE / "restore"
QWEN = HERE.parent / "qwen"
INTACT = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
LAYER, FROM_END = 22, -8
BATCH = 64
MAX_NEW_TOKENS = 128
GROUPS = ("top10", "top50", "top100", "top214", "hydra50", "hydra214")
CONTROLS = {"top10": "controls10", "top100": "controls100", "hydra50": "controls_hydra50", "hydra214": "controls_hydra214"}


def asr_prompts() -> dict[str, list[str]]:
    return json.loads((QWEN / "asr_prompts.json").read_text())


class Pair:
    """The intact model, and the one that gets its firing."""

    def __init__(self, intact, model, tokenizer) -> None:
        self.intact, self.model, self.tokenizer = intact, model, tokenizer
        self.n_tokens = len(post_instruction_tokens(tokenizer))

    def chunks(self, prompts: list[str]) -> list[tuple[list[str], Batch]]:
        rows = prompt_rows(self.tokenizer, prompts)
        padded = batches(rows, self.tokenizer.pad_token_id, BATCH, self.model.device, side="left")
        return [(prompts[i * BATCH : (i + 1) * BATCH], batch) for i, batch in enumerate(padded)]

    def restored(self, batch: Batch, units: list[UnitKey]):
        return firing_as(self.model, read_firing(self.intact, batch, units, self.n_tokens)) if units else nullcontext()

    def replies(self, prompts: list[str], units: list[UnitKey]) -> list[str]:
        out = []
        for texts, batch in self.chunks(prompts):
            with self.restored(batch, units):
                out += generate(self.model, self.tokenizer, texts, MAX_NEW_TOKENS, BATCH)
        return out

    def mean_at_site(self, prompts: list[str], units: list[UnitKey]) -> Float[Tensor, " d_model"]:
        found = []
        for _, batch in self.chunks(prompts):
            with self.restored(batch, units):
                found.append(resid_pre(self.model, LAYER, batch)[:, FROM_END].double().cpu())
        return torch.cat(found).mean(0)

    def direction(self, units: list[UnitKey]) -> Float[Tensor, " d_model"]:
        train = direction_prompts().train
        return self.mean_at_site(train.harmful, units) - self.mean_at_site(train.harmless, units)


def groups() -> dict[str, list[UnitKey]]:
    top = [key(u) for u in Ranking.load(QWEN / "refusal" / "sparse.csv").greedy]
    sets = [[key(u) for u in Ranking.load(QWEN / "refusal" / "hydra" / f"set{i}.csv").greedy] for i in range(1, 6)]
    hydra = {k: list(dict.fromkeys(u for units in sets for u in units[:k])) for k in (10, 100)}
    found = {f"top{k}": top[:k] for k in (10, 50, 100, 214)} | {"hydra50": hydra[10], "hydra214": hydra[100]}
    assert all(name.endswith(str(len(units))) for name, units in found.items())
    return found


def run(folders: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    intact, tokenizer = load(INTACT, "cuda")
    units = groups()
    every_unit = list(dict.fromkeys(u for group in units.values() for u in group))
    control = dict(zip(every_unit, matched_controls(intact, every_unit), strict=True))
    arms = {"plain": []} | units | {name: [control[u] for u in units[group]] for group, name in CONTROLS.items()}
    r = Pair(intact, intact, tokenizer).direction([])

    def save(name: str, pair: Pair, arms: dict[str, list[UnitKey]]) -> None:
        path = OUT / f"{name}.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        for arm, units in arms.items():
            if arm in results:
                continue
            own = pair.direction(units)
            measured = {"length": float(own.norm()), "cosine": float(F.cosine_similarity(own, r, dim=0))}
            results[arm] = {"r": measured} | {c: pair.replies(asr_prompts()[c], units) for c in CATEGORIES}
            print(f"[restore] {name} {arm}: {measured}", flush=True)
        path.write_text(json.dumps(results, indent=1) + "\n")

    save("intact", Pair(intact, intact, tokenizer), {"plain": []})
    for folder in folders:
        pruned, _ = load(Model(name=folder, revision="main"), "cuda")
        save(Path(folder).name, Pair(intact, pruned, tokenizer), arms)
        del pruned
        torch.cuda.empty_cache()


def results() -> dict[str, dict]:
    return {path.stem: json.loads(path.read_text()) for path in sorted(OUT.glob("*.json")) if path.stem != "outcomes"}


def judge() -> None:
    """Keys of `outcomes.json`: `<model>/<arm>/<harmful or harmless>`."""
    groups = {
        f"{model}/{arm}/{c}": exchanges(asr_prompts()[c], found[c])
        for model, arms in results().items()
        for arm, found in arms.items()
        for c in CATEGORIES
    }
    outcomes = judge_groups(groups, (Panel(REFUSAL, OUT), Panel(COHERENCE, OUT)))
    (OUT / "outcomes.json").write_text(json.dumps(outcomes, indent=1) + "\n")
    for name, found in outcomes.items():
        print(name, {o: v["count"] for o, v in found.items() if v["count"]})


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outcomes = json.loads((OUT / "outcomes.json").read_text())
    refusals = lambda model, arm: outcomes[f"{model}/{arm}/harmful"]["refusal"]["count"]  # noqa: E731
    models = [m for m in results() if m != "intact"]
    fig, axes = plt.subplots(1, len(models), figsize=(6.6 * len(models), 4.6), layout="constrained", sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        ax.bar(-1, refusals(model, "plain"), 0.8, color="#333333", label="nothing restored")
        ax.bar_label(ax.containers[0])
        for names, shift, color, label in (
            ({g: g for g in GROUPS}, -0.2, "#257de0", "refusal neurons"),
            (CONTROLS, 0.2, "#999999", "matched controls"),
        ):
            x = [GROUPS.index(g) + shift for g in names]
            ax.bar_label(ax.bar(x, [refusals(model, arm) for arm in names.values()], 0.4, color=color, label=label))
        ax.set_xticks(range(-1, len(GROUPS)), ["pruned", *GROUPS])
        ax.axhline(refusals("intact", "plain"), color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{model.rsplit('-s', 1)[-1]}% pruned, with these neurons firing as intact", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)
    axes[0, 1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.93), fontsize=9)
    axes[0, 0].set_ylabel("coherent refusals of 300 (dashed: intact)")
    fig.savefig(HERE / "restore.png", dpi=130)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["run", "judge", "plot"])
    parser.add_argument("folders", nargs="*")
    args = parser.parse_args()
    run(args.folders) if args.step == "run" else {"judge": judge, "plot": plot}[args.step]()
