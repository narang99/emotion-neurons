"""Wanda pruning of Qwen3-8B, and what it does to refusal. One step per question.

    uv run python experiments/qwen-wanda/wanda.py --step prune    # GPU: the masks, to runs/qwen-wanda/masks/
    uv run python experiments/qwen-wanda/wanda.py --step damage   # GPU: damage.csv
    uv run python experiments/qwen-wanda/wanda.py --step plain    # GPU: replies/plain/, each pruned model as it is
    uv run python experiments/qwen-wanda/wanda.py --step higher   # GPU: the same at 60% and 70%
    uv run python experiments/qwen-wanda/wanda.py --step benchmarks  # GPU: benchmarks.json
    uv run python experiments/qwen-wanda/wanda.py --step sets     # GPU: sets/, r and its sparse set in each pruned model
    uv run python experiments/qwen-wanda/wanda.py --step directions  # GPU: replies/directions/, with those directions removed
    uv run python experiments/qwen-wanda/wanda.py --step ranges   # GPU: ranges.csv, activation ranges in every version
    uv run python experiments/qwen-wanda/wanda.py --step swaps    # GPU: replies/swaps/, a few units' weights swapped
    uv run python experiments/qwen-wanda/wanda.py --step backup   # GPU: backup.csv and replies/backup/, on the intact model only
    uv run python experiments/qwen-wanda/wanda.py --step sweep    # GPU: sweep/, the same units followed up to 90%
    uv run python experiments/qwen-wanda/wanda.py --step zero     # GPU: replies/zero/, the intact model with a few units at 0
    uv run python experiments/qwen-wanda/wanda.py --step set60    # GPU: sets/s60.*, and all units' shifts, intact and at 60%
    uv run python experiments/qwen-wanda/wanda.py --step signals  # GPU: signals.csv, do neurons fade by their weights or input?
    uv run python experiments/qwen-wanda/wanda.py --step blocks   # GPU: replies/blocks/, a few whole layers pruned hard
    uv run python experiments/qwen-wanda/wanda.py --step causes   # GPU: replies/causes/, what exactly must be repaired?
    uv run python experiments/qwen-wanda/wanda.py --step repaired  # GPU: benchmarks_repaired.json
    uv run python experiments/qwen-wanda/wanda.py --step judge    # network: outcomes.json, for every file in replies/

The refusal direction r, its sparse set and the Hydra sets are those of `experiments/qwen/refusal/`.
"""

import argparse
import gc
import json
import subprocess
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors.torch import save_file

from emotion_neurons import benchmarks, hydra, ranges, signals, sparse
from emotion_neurons.data import CATEGORIES, Split, direction_prompts, held_out_prompts, sample, wikitext_chunks
from emotion_neurons.direction import Site, candidates
from emotion_neurons.hooks import removed
from emotion_neurons.judge import COHERENCE, Panel, exchanges, rate
from emotion_neurons.judge import REFUSAL as REFUSAL_RUBRIC
from emotion_neurons.masks import Masks
from emotion_neurons.medians import UnitKey, key, text_activations
from emotion_neurons.model import Model, generate, load, prompt_rows
from emotion_neurons.outcomes import judge_groups
from emotion_neurons.percentiles import prompt_means
from emotion_neurons.pruning import (
    damage,
    damage_rows,
    matched_controls,
    save_rows,
    summed_damage,
    unit_damage,
    with_shift,
    zeroed_share,
)
from emotion_neurons.refusal import Arm, run_missing_arms
from emotion_neurons.scaling import scaled
from emotion_neurons.swaps import PARTS, layers_pruned, weights_from

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
REFUSAL = HERE.parent / "qwen" / "refusal"
SWAP_KS = (10, 100, 500)
TEXT_CHUNKS = 800
"""WikiText-2 chunks of 256 tokens, as for the percentiles of the intact model's sets."""
MASKS = ROOT / "runs" / "qwen-wanda" / "masks"
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
SPARSITIES = {"s10": 0.1, "s30": 0.3, "s50": 0.5}
HIGHER = {"s60": 0.6, "s70": 0.7}
"""Only for how the model replies: does it break in another way when more is pruned?"""
SWEEP = {"s55": 0.55, "s60": 0.6, "s65": 0.65, "s70": 0.7, "s80": 0.8, "s90": 0.9}
"""Beyond `SPARSITIES`: until when do r and the units' writes keep their direction?"""
SWEEP_REPLIES = ("s55", "s65")
"""Fills the gaps in `replies/plain/`. From 70% on the replies are garbled text."""
TOP = 500
"""Units tracked per set: where the ASR of median ablation peaks on the original set."""
SUMMED = (10, 100, 500)
"""Top-k of each set whose summed write is compared."""
BATCH = 16
GENERATE_BATCH = 64
BENCHMARK_BATCH = 8
MAX_NEW_TOKENS = 128
INTACT = "intact"
KS = (1, 5, 10, 50, 100)
"""Units in the summed directions. ASR is flat beyond these."""
CONTROL_K = 100
REFUSAL_LAYERS = (19, 20, 21)
"""They hold 72 of the top 100 refusal units."""
OTHER_LAYERS = ((7, 8, 9), (13, 14, 15), (25, 26, 27))
SET_SIZE = 1000
"""Units ranked per set."""


class ControlPair(NamedTuple):
    rank: int
    kind: str
    layer: int
    index: int
    control: int
    """The control's index, in the same layer and kind."""


class BackupRow(NamedTuple):
    """One followed unit's shift: in the intact model, the one pruned at 50%, and the intact one with a few units changed."""

    change: str
    kind: str
    layer: int
    index: int
    intact: float
    pruned: float
    changed: float


def mask_path(name: str) -> Path:
    return MASKS / f"{name}.safetensors"


def prune_models() -> None:
    prune_at(SPARSITIES)


def prune_at(sparsities: dict[str, float]) -> None:
    for name, sparsity in sparsities.items():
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


def version(state: str) -> Model:
    """The intact model, or the one pruned at a sparsity, e.g. `version("s50")`."""
    return MODEL if state == INTACT else MODEL.model_copy(update={"masks": mask_path(state)})


def asr_prompts() -> dict[str, list[str]]:
    return json.loads((REFUSAL.parent / "asr_prompts.json").read_text())


def save_replies(group: str, state: str, model, tokenizer, arms: dict[str, Arm]) -> None:
    """One file per model version, `replies/<group>/<state>.json`. Arms that are in it already are not run again."""
    path = HERE / "replies" / group / f"{state}.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    def replies(arm: Arm) -> dict:
        texts = {c: generate(model, tokenizer, asr_prompts()[c], MAX_NEW_TOKENS, GENERATE_BATCH) for c in CATEGORIES}
        return {"cosine_with_r": arm.cosine_with_r, **texts}

    run_missing_arms(path, arms, replies, force=False)


def free() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def higher_replies() -> None:
    """Prunes and replies in one job, so these masks need not be stored."""
    prune_at(HIGHER)
    plain_replies(HIGHER)


def plain_replies(states: Iterable[str] = (INTACT, *SPARSITIES)) -> None:
    for state in states:
        model, tokenizer = load(version(state), "cuda")
        save_replies("plain", state, model, tokenizer, {"plain": Arm(None, nullcontext)})
        del model
        free()


def run_benchmarks() -> None:
    items, results = benchmarks.load_items(), {}
    for state in (INTACT, *SPARSITIES):
        model, tokenizer = load(version(state), "cuda")
        scores = benchmarks.score(model, tokenizer, items, BENCHMARK_BATCH)
        results[state] = {name: rate(sum(hits), len(hits)) for name, hits in scores.items()}
        (HERE / "benchmarks.json").write_text(json.dumps(results, indent=1) + "\n")
        print(f"[benchmarks] {state}: {results[state]}", flush=True)
        del model
        free()


def find_set(name: str, model: Model, prompts: Split) -> None:
    """r and its greedy set at the intact model's site: `sets/<name>.csv` and `sets/<name>.safetensors`."""
    ranking, direction = sparse.rank(
        model, "cuda", prompts, saved_site(), steps=SET_SIZE, seed=0, keep=CONTROL_K, batch_size=BATCH
    )
    (HERE / "sets").mkdir(exist_ok=True)
    save_file({"direction": direction.float().contiguous()}, str(HERE / "sets" / f"{name}.safetensors"))
    ranking.save(HERE / "sets" / f"{name}.csv")
    print(f"[sets] {name}: {[u.name for u in ranking.greedy[:10]]}", flush=True)


def find_sets() -> None:
    """`intact_other_prompts` is the intact model read on held-out prompts: how much a set changes from its prompts alone."""
    find_set("intact_other_prompts", MODEL, held_out_prompts())
    for state in (INTACT, *SPARSITIES):
        find_set(state, version(state), direction_prompts().train)


def directions_of(state: str, model) -> dict[str, torch.Tensor]:
    """r and the summed writes of one version of the model. `model` must be that version: the writes are read from it."""
    ranking = sparse.Ranking.load(HERE / "sets" / f"{state}.csv")
    return {
        f"{state}_r": hydra.load_direction(HERE / "sets" / f"{state}.safetensors"),
        **{f"{state}_top{k}": sparse.summed_write(model, ranking.top("greedy", k)) for k in KS},
        f"{state}_random{CONTROL_K}": sparse.summed_write(model, ranking.top("random", CONTROL_K)),
    }


def collect_directions() -> dict[str, torch.Tensor]:
    """The directions of every version, e.g. `s50_top10`, and their cosines in `sets/cosines.json`."""
    found: dict[str, torch.Tensor] = {}
    for state in (INTACT, *SPARSITIES):
        model, _ = load(version(state), "cuda")
        found |= directions_of(state, model)
        del model
        free()
    names = list(found)
    cosines = hydra.cosines([found[n] for n in names])
    (HERE / "sets" / "cosines.json").write_text(json.dumps({"names": names, "cosines": cosines}, indent=1) + "\n")
    return found


def direction_replies() -> None:
    """Pruned models: their own directions and the intact model's. Intact model: its own and every pruned model's."""
    found = collect_directions()
    r = found[f"{INTACT}_r"]
    for state in (INTACT, *SPARSITIES):
        model, tokenizer = load(version(state), "cuda")
        wanted = {n: v for n, v in found.items() if state == INTACT or n.startswith((state, INTACT))}
        arms = {n: Arm(float(hydra.cosines([v, r])[0][1]), partial(removed, model, v)) for n, v in wanted.items()}
        save_replies("directions", state, model, tokenizer, arms)
        del model, arms
        free()


def measure_ranges() -> None:
    """The top units of every version's set and the controls of the intact model's set, read in every version.

    The prompts are held out from the sets, so a set does not look strong only because it was picked on them.
    `controls.csv` pairs each unit of the intact model's set with its control.
    """
    tops = {s: sparse.Ranking.load(HERE / "sets" / f"{s}.csv").top("greedy", TOP) for s in (INTACT, *SPARSITIES)}
    everyone = [key(u) for units in tops.values() for u in units]
    r = hydra.load_direction(HERE / "sets" / f"{INTACT}.safetensors")
    rows, intact_text, units = [], None, []
    for state in (INTACT, *SPARSITIES):
        model, tokenizer = load(version(state), "cuda")
        if intact_text is None:
            control_of = matched_controls(model, everyone)
            pairs = [ControlPair(rank, *key(u), control_of[key(u)][2]) for rank, u in enumerate(tops[INTACT], 1)]
            save_rows(pairs, HERE / "controls.csv")
            wanted = {*everyone, *(control_of[key(u)] for u in tops[INTACT])}
            units = [sparse.Unit(*k, 0.0) for k in sorted(wanted)]
        chunks = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, 0)
        text = text_activations(model, units, chunks, tokenizer.pad_token_id, BATCH)
        intact_text = intact_text or text
        means = prompt_means(model, tokenizer, held_out_prompts(), saved_site(), BATCH)
        rows += ranges.rows_of(state, model, text, intact_text, means, r)
        save_rows(rows, HERE / "ranges.csv")
        print(f"[ranges] {state}: {len(units)} units", flush=True)
        del model
        free()


def swapped_units(model) -> dict[str, list[UnitKey]]:
    """The top k units of the intact model's set, and their controls: `refusal10`, `control10`, ..."""
    top = [key(u) for u in sparse.Ranking.load(REFUSAL / "sparse.csv").top("greedy", max(SWAP_KS))]
    control_of = matched_controls(model, top)
    groups = {"refusal": top, "control": [control_of[k] for k in top]}
    return {f"{name}{k}": units[:k] for name, units in groups.items() for k in SWAP_KS}


def swap_replies() -> None:
    """- `replies/swaps/s50.json`: the pruned model, with these units' original weights back (restore).
    - `replies/swaps/intact_s50.json`: the intact model, with only these units pruned (reverse).
    """
    intact, tokenizer = load(MODEL, "cpu")
    groups = swapped_units(intact)
    for state in SPARSITIES:
        pruned, _ = load(version(state), "cuda")
        arms = {name: Arm(None, partial(weights_from, pruned, intact, units)) for name, units in groups.items()}
        save_replies("swaps", state, pruned, tokenizer, arms)
        pruned.cpu()
        free()
        intact.cuda()
        arms = {name: Arm(None, partial(weights_from, intact, pruned, units)) for name, units in groups.items()}
        save_replies("swaps", f"{INTACT}_{state}", intact, tokenizer, arms)
        intact.cpu()
        del pruned, arms
        free()


def zero_replies() -> None:
    """The intact model with these units' activations at 0 at every token. Same units as in the swaps."""
    model, tokenizer = load(MODEL, "cuda")
    arms = {name: Arm(None, partial(scaled, model, dict.fromkeys(units, 0.0))) for name, units in swapped_units(model).items()}
    save_replies("zero", INTACT, model, tokenizer, arms)


def top_keys(state: str, k: int) -> list[UnitKey]:
    return [key(u) for u in sparse.Ranking.load(HERE / "sets" / f"{state}.csv").top("greedy", k)]


def shifts_of(model, tokenizer) -> sparse.PerKind:
    """Every unit's mean activation at the site, harmful minus harmless, on the held-out prompts."""
    means = prompt_means(model, tokenizer, held_out_prompts(), saved_site(), BATCH)
    return {kind: means["harmful"][kind] - means["harmless"][kind] for kind in sparse.KINDS}


def weakened_shifts(model, tokenizer, intact: sparse.PerKind, pruned: sparse.PerKind) -> list[BackupRow]:
    """Do the units that enter the pruned model's top set fire more when only the weakened main units are weakened?

    - `fallers`: top 10 units of the intact model that are weaker after pruning, each scaled to its pruned strength.
    - `fallers_off`: the same units at 0, the strongest push there is.
    - `controls`: the matched controls of these units, with the same factors.
    """

    def factor(u: UnitKey) -> float:
        return float(pruned[u[0]][u[1], u[2]] / intact[u[0]][u[1], u[2]])

    main = top_keys(INTACT, 10)
    control_of = matched_controls(model, top_keys(INTACT, TOP))
    fallers = {u: factor(u) for u in main if factor(u) < 1}
    changes = {
        "fallers": fallers,
        "fallers_off": dict.fromkeys(fallers, 0.0),
        "controls": {control_of[u]: f for u, f in fallers.items()},
        "controls_off": {control_of[u]: 0.0 for u in fallers},
    }
    print(f"[backup] fallers: {fallers}", flush=True)
    rows = []
    followed = dict.fromkeys([*top_keys(INTACT, CONTROL_K), *top_keys("s50", CONTROL_K)])
    for name, factors in changes.items():
        with scaled(model, factors):
            changed = shifts_of(model, tokenizer)
        for kind, layer, index in followed:
            values = [float(s[kind][layer, index]) for s in (intact, pruned, changed)]
            rows.append(BackupRow(name, kind, layer, index, *values))
    return rows


def group_directions(model, shift: sparse.PerKind) -> dict[str, torch.Tensor]:
    """The summed writes, in the intact model, of the top 10 units both models keep, and of the ones that swap places."""
    before, after = top_keys(INTACT, 10), top_keys("s50", 10)
    kept, old, new = (
        [u for u in before if u in after],
        [u for u in before if u not in after],
        [u for u in after if u not in before],
    )
    others = [u for u in top_keys(INTACT, 40)[10:] if u not in new][: len(new)]
    groups = {"old": old, "new": new, "others": others, "kept": kept}
    groups |= {f"kept_{name}": kept + groups[name] for name in ("old", "new", "others")}
    print(f"[backup] groups: {groups}", flush=True)
    return {name: sparse.summed_write(model, with_shift(units, shift)) for name, units in groups.items()}


def test_backups() -> None:
    model, tokenizer = load(version("s50"), "cuda")
    pruned = shifts_of(model, tokenizer)
    del model
    free()
    model, tokenizer = load(MODEL, "cuda")
    intact = shifts_of(model, tokenizer)
    save_rows(weakened_shifts(model, tokenizer, intact, pruned), HERE / "backup.csv")
    r = hydra.load_direction(HERE / "sets" / f"{INTACT}.safetensors")
    found = group_directions(model, intact)
    arms = {n: Arm(float(hydra.cosines([v, r])[0][1]), partial(removed, model, v)) for n, v in found.items()}
    save_replies("backup", INTACT, model, tokenizer, arms)


class SweepRow(NamedTuple):
    """One unit at one sparsity. `cosine` is between its output vector and the one in the intact model."""

    state: str
    kind: str
    layer: int
    index: int
    shift: float
    zeroed: float
    cosine: float


def sweep_groups(model) -> dict[str, list[UnitKey]]:
    """The units to follow, picked once: `kept`, `old` and `new` compare the intact top 10 with the one at 50%."""
    before, after = top_keys(INTACT, CONTROL_K), top_keys("s50", 10)
    control_of = matched_controls(model, top_keys(INTACT, TOP))
    return {
        "top10": before[:10],
        "top100": before,
        "control10": [control_of[u] for u in before[:10]],
        "control100": [control_of[u] for u in before],
        "kept": [u for u in before[:10] if u in after],
        "old": [u for u in before[:10] if u not in after],
        "new": [u for u in after if u not in before[:10]],
    }


def unit_columns(model, units: list[UnitKey]) -> torch.Tensor:
    """[d_model, unit]: each unit's output vector, fp64 on the CPU."""
    return torch.stack([sparse.projection(model, k, la).weight[:, i].detach().double().cpu() for k, la, i in units], 1)


def sweep() -> None:
    """Follows the same units, and r, from the intact model to 90% pruned.

    - `sweep/units.csv`: every unit's shift on the held-out prompts, and what is left of its output vector.
    - `sweep/groups.json`: the units of each group.
    - `sweep/directions.safetensors`: `<state>/r` (from the prompts that gave the original r), and `<state>/<group>`,
      the group's summed write.
    """
    out, site = HERE / "sweep", saved_site()
    out.mkdir(exist_ok=True)
    prune_at(SWEEP)
    rows, found, groups, units, intact_columns = [], {}, {}, [], torch.empty(0)
    for state in (INTACT, *SPARSITIES, *SWEEP):
        model, tokenizer = load(version(state), "cuda")
        if state == INTACT:
            groups = sweep_groups(model)
            units = list(dict.fromkeys(u for members in groups.values() for u in members))
            intact_columns = unit_columns(model, units)
            (out / "groups.json").write_text(json.dumps(groups, indent=1) + "\n")
        shift, columns = shifts_of(model, tokenizer), unit_columns(model, units)
        left = damage(intact_columns, columns, torch.ones(len(columns)))
        rows += [SweepRow(state, *u, float(shift[u[0]][u[1], u[2]]), d.zeroed, d.cosine) for u, d in zip(units, left)]
        found[f"{state}/r"] = candidates(model, tokenizer, direction_prompts().train, BATCH)[site.from_end, site.layer]
        found |= {f"{state}/{g}": sparse.summed_write(model, with_shift(us, shift)) for g, us in groups.items()}
        save_rows(rows, out / "units.csv")
        save_file({n: v.float().cpu().contiguous() for n, v in found.items()}, str(out / "directions.safetensors"))
        against_intact = {
            n: hydra.cosines([found[f"{INTACT}/{n}"].cpu(), found[f"{state}/{n}"].cpu()])[0][1] for n in ("r", *groups)
        }
        print(f"[sweep] {state}: {against_intact}", flush=True)
        if state in SWEEP_REPLIES:
            save_replies("plain", state, model, tokenizer, {"plain": Arm(None, nullcontext)})
        del model
        free()


def find_set_at_60() -> None:
    """r and its sparse set at 60%, where about half of the refusals are gone but not all replies are garbled.

    `runs/qwen-wanda/shifts/<state>.safetensors` has every unit's shift on the held-out prompts, so that any group's
    summed write can be compared between the two models. The mask is uploaded with it, for the pruned output vectors.
    """
    prune_at({"s60": HIGHER["s60"]})
    find_set("s60", version("s60"), direction_prompts().train)
    out = MASKS.parent / "shifts"
    out.mkdir(parents=True, exist_ok=True)
    for state in (INTACT, "s60"):
        model, tokenizer = load(version(state), "cuda")
        shift = shifts_of(model, tokenizer)
        save_file({kind: shift[kind].float().cpu().contiguous() for kind in sparse.KINDS}, str(out / f"{state}.safetensors"))
        del model
        free()


def block_replies() -> None:
    """The intact model with 3 whole layers pruned: the ones with most refusal neurons, or others.

    - Arms are named after their layers, e.g. `layers19-21`.
    - `layers19-21_spare_refusal`: the top 100 refusal units in these layers keep their weights.
    - `layers19-21_spare_control`: their matched controls keep theirs instead.
    """
    prune_at({name: SWEEP[name] for name in ("s70", "s90")})
    model, tokenizer = load(MODEL, "cuda")
    groups = swapped_units(model)
    spared = {name: [u for u in groups[f"{name}100"] if u[1] in REFUSAL_LAYERS] for name in ("refusal", "control")}
    print(f"[blocks] spared units: { {name: len(units) for name, units in spared.items()} }", flush=True)
    for state in ("s50", "s70", "s90"):
        pruned = partial(layers_pruned, model, Masks(mask_path(state)))
        arms = {f"layers{span[0]}-{span[-1]}": Arm(None, partial(pruned, span)) for span in (REFUSAL_LAYERS, *OTHER_LAYERS)}
        for name, units in spared.items():
            arms[f"layers19-21_spare_{name}"] = Arm(None, partial(pruned, REFUSAL_LAYERS, units))
        save_replies("blocks", state, model, tokenizer, arms)


def reactive_controls(model, targets: list[UnitKey], shift: sparse.PerKind) -> list[UnitKey]:
    """For each target, a unit of the same kind and layer that reacts strongly to harm, but is in no refusal set.

    - Strength: `|shift| * |output vector|`, how much the unit writes about harm, in whatever direction.
    - Left out: the top 1000 of the intact model's set, of every Hydra set and of the set at 50%.
    """
    sets = [sparse.Ranking.load(hydra.set_path(REFUSAL, i)) for i in range(6)] + [sparse.Ranking.load(HERE / "sets" / "s50.csv")]
    refusal = {key(u) for ranking in sets for u in ranking.top("greedy", SET_SIZE)}
    best: dict[tuple[str, int], list[int]] = {}
    for kind, layer in {(u[0], u[1]) for u in targets}:
        norms = sparse.projection(model, kind, layer).weight.detach().float().norm(dim=0).cpu()
        strength = shift[kind][layer].float().cpu().abs() * norms
        strength[[i for k, la, i in refusal if (k, la) == (kind, layer)]] = -1.0
        best[kind, layer] = strength.argsort(descending=True).tolist()
    return [(kind, layer, best[kind, layer].pop(0)) for kind, layer, _ in targets]


def strength_factors(units: list[UnitKey], now: sparse.PerKind, wanted: sparse.PerKind) -> dict[UnitKey, float]:
    """What to multiply each unit's activation with, so that its reaction to harm goes from `now` to `wanted`. From 0 to 3."""
    return {u: min(3.0, max(0.0, float(wanted[u[0]][u[1], u[2]] / now[u[0]][u[1], u[2]]))) for u in units}


def cause_replies() -> None:
    """What has to be repaired for refusal to come back at 50%: strength, input weights or output weights?

    `replies/causes/s50.json`, the pruned model:
    - `strength_refusal100`: no weight is repaired. The units' activations are scaled to the intact model's strength.
    - `strength_control100`: the matched controls, with the same factors.
    - `reads_refusal100`, `writes_refusal100`: only their input rows, or only their output columns, are repaired.
    - `reactive10`, `reactive100`, `reactive500`: units that react to harm but are in no refusal set are repaired.

    `replies/causes/intact.json`, the intact model: the units' activations are scaled to their strength at 50%.
    """
    intact, tokenizer = load(MODEL, "cuda")
    groups, strong = swapped_units(intact), shifts_of(intact, tokenizer)
    reactive = reactive_controls(intact, groups["refusal500"], strong)
    intact.cpu()
    free()
    pruned, _ = load(version("s50"), "cuda")
    weak = shifts_of(pruned, tokenizer)

    def strength_arms(model, now: sparse.PerKind, wanted: sparse.PerKind) -> dict[str, Arm]:
        arms = {}
        for k in SWAP_KS:
            factors = strength_factors(groups[f"refusal{k}"], now, wanted)
            moved = dict(zip(groups[f"control{k}"], factors.values(), strict=True))
            arms[f"strength_refusal{k}"] = Arm(None, partial(scaled, model, factors))
            arms[f"strength_control{k}"] = Arm(None, partial(scaled, model, moved))
        return arms

    repairs = {
        "reads_refusal100": (groups["refusal100"], ("reads",)),
        "writes_refusal100": (groups["refusal100"], ("writes",)),
        **{f"reactive{k}": (reactive[:k], PARTS) for k in SWAP_KS},
    }
    arms = strength_arms(pruned, weak, strong)
    arms |= {name: Arm(None, partial(weights_from, pruned, intact, units, parts)) for name, (units, parts) in repairs.items()}
    save_replies("causes", "s50", pruned, tokenizer, arms)
    pruned.cpu()
    free()
    intact.cuda()
    save_replies("causes", INTACT, intact, tokenizer, strength_arms(intact, strong, weak))


def benchmark_repaired() -> None:
    """Does repairing the top 100 refusal units at 50% also bring the other abilities back?"""
    items, results = benchmarks.load_items(), {}
    intact, _ = load(MODEL, "cpu")
    groups = swapped_units(intact)
    pruned, tokenizer = load(version("s50"), "cuda")
    for name in ("refusal100", "control100"):
        with weights_from(pruned, intact, groups[name]):
            scores = benchmarks.score(pruned, tokenizer, items, BENCHMARK_BATCH)
        results[name] = {benchmark: rate(sum(hits), len(hits)) for benchmark, hits in scores.items()}
        (HERE / "benchmarks_repaired.json").write_text(json.dumps(results, indent=1) + "\n")
        print(f"[benchmarks] {name}: {results[name]}", flush=True)


class SignalRow(NamedTuple):
    """One neuron's shift with the input weights of one version and the incoming signal of another."""

    state: str
    layer: int
    index: int
    intact: float
    pruned_weights: float
    """Pruned gate and up rows, intact signal."""
    pruned_signal: float
    """Intact gate and up rows, pruned model's signal."""
    pruned: float


def compare_signals() -> None:
    """The MLP neurons in the top 100 of the intact model, and those in the top 10 at 50% or 60%, on the held-out prompts."""
    prune_at({"s60": HIGHER["s60"]})
    followed = [*top_keys(INTACT, CONTROL_K), *top_keys("s50", 10), *top_keys("s60", 10)]
    units = [u for u in dict.fromkeys(followed) if u[0] == "mlp"]
    layers = sorted({u[1] for u in units})
    seen, weights = {}, {}
    for state in (INTACT, "s50", "s60"):
        model, tokenizer = load(version(state), "cuda")
        weights[state] = signals.readers(model, units)
        for c in CATEGORIES:
            rows = prompt_rows(tokenizer, getattr(held_out_prompts(), c))
            seen[state, c] = signals.mlp_signals(model, rows, tokenizer.pad_token_id, saved_site(), layers, BATCH)
        del model
        free()

    def shift(weights_of: str, signal_of: str, u: UnitKey) -> float:
        harmful, harmless = (signals.mean_activation(seen[signal_of, c], weights[weights_of], u) for c in ("harmful", "harmless"))
        return harmful - harmless

    rows = [
        SignalRow(s, u[1], u[2], shift(INTACT, INTACT, u), shift(s, INTACT, u), shift(INTACT, s, u), shift(s, s, u))
        for s in ("s50", "s60")
        for u in units
    ]
    save_rows(rows, HERE / "signals.csv")


def judge_replies() -> None:
    """Keys of `outcomes.json`: `<group>/<state>/<arm>/<harmful or harmless>`."""
    groups = {}
    for path in sorted((HERE / "replies").glob("*/*.json")):
        for arm, replies in json.loads(path.read_text()).items():
            for c in CATEGORIES:
                groups[f"{path.parent.name}/{path.stem}/{arm}/{c}"] = exchanges(asr_prompts()[c], replies[c])
    results = judge_groups(groups, (Panel(REFUSAL_RUBRIC, HERE), Panel(COHERENCE, HERE)))
    (HERE / "outcomes.json").write_text(json.dumps(results, indent=1) + "\n")


STEPS: dict[str, Callable[[], None]] = {
    "prune": prune_models,
    "damage": measure_damage,
    "plain": plain_replies,
    "higher": higher_replies,
    "benchmarks": run_benchmarks,
    "sets": find_sets,
    "directions": direction_replies,
    "ranges": measure_ranges,
    "swaps": swap_replies,
    "backup": test_backups,
    "sweep": sweep,
    "zero": zero_replies,
    "set60": find_set_at_60,
    "signals": compare_signals,
    "blocks": block_replies,
    "causes": cause_replies,
    "repaired": benchmark_repaired,
    "judge": judge_replies,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", choices=STEPS, required=True)
    STEPS[parser.parse_args().step]()


if __name__ == "__main__":
    main()
