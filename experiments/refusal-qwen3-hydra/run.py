"""Fixed-site Qwen3-8B Hydra experiment. Run from the repo root."""

import json
import runpy
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from emotion_neurons.ablation import set_ablation
from emotion_neurons.batching import batches
from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig, Replacement
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_sets import capture_site, writer_weights
from emotion_neurons.directions import ablation_hooks, hooked, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.pool import pool_replacement, stored_blocks, unit_name
from emotion_neurons.refusal_ablation import cosine, refusal_replies, split_half_floor
from emotion_neurons.sparse import greedy_set

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"
POLES = HERE.parent / "refusal-qwen3-sparse-poles"
BAND = HERE.parent / "refusal-qwen3-band-direction"
RUNS = Path("runs/refusal-qwen3-hydra")
K = 10
RANKS = 3000


def split_means(values, labels):
    return torch.stack([values[labels].mean(0, dtype=torch.float64), values[~labels].mean(0, dtype=torch.float64)])


def rank(weights, shift, target, excluded):
    parts = (weights * shift.float().to(weights.device)).contiguous()
    parts[:, excluded] = 0
    order = greedy_set(parts, target.float().to(weights.device), RANKS)
    assert not torch.isin(order.order, excluded).any()
    return order


def cached_means():
    flat = load_file(str(POLES / "units.safetensors"))["units/flat"]
    path = Path("runs/refusal-qwen3-sparse-poles/sorted_text.safetensors")
    with safe_open(path, framework="pt") as source:
        values = source.get_tensor("sorted")
        # Sum by token chunks so that the mmap stays in fp16 and only one chunk is promoted.
        total = torch.zeros(len(flat), dtype=torch.float64)
        for chunk in values.split(4096):
            total += chunk.sum(0, dtype=torch.float64)
    return flat, total / len(values), len(values)


def matched_random(selected, candidates, excluded, blocks, seed):
    generator = torch.Generator().manual_seed(seed)
    available = candidates[torch.randperm(len(candidates), generator=generator)]
    names = {i: unit_name(i, blocks) for i in available.tolist() if i not in excluded}
    controls = []
    for i in selected.tolist():
        name = unit_name(i, blocks)
        chosen = next(j for j, n in names.items() if (n["writer"], n["layer"]) == (name["writer"], name["layer"]))
        controls.append(chosen)
        del names[chosen]
    return torch.tensor(controls)


def projection_metrics(vector, val, val_labels):
    scores = val @ (vector / vector.norm())
    gaps = scores[val_labels, None] - scores[None, ~val_labels]
    return {
        "val_auc": float(((gaps > 0).double() + 0.5 * (gaps == 0)).mean()),
        "val_projection_gap": float(scores[val_labels].mean() - scores[~val_labels].mean()),
    }


def direction_metrics(vector, base, train, train_labels, val, val_labels):
    floor = split_half_floor(train[train_labels], train[~train_labels], splits=20)
    return {
        "norm": float(vector.norm()),
        "norm_ratio": float(vector.norm() / base.norm()),
        "cosine": cosine(vector, base),
        "split_half_cosine_mean": floor.mean,
        "split_half_cosine_min": floor.min,
    } | projection_metrics(vector, val, val_labels)


def causal_summary(refusals, size):
    """Paired differences in refusal counts and percentile bootstrap intervals."""
    hits = {arm: torch.isin(torch.arange(size), torch.tensor(rows["harmful"])).float() for arm, rows in refusals.items()}
    resampled = torch.randint(size, (100_000, size), generator=torch.Generator().manual_seed(0))

    def summary(delta):
        intervals = torch.quantile(delta[resampled].mean(1), torch.tensor([0.025, 0.975]))
        return {"prompt_difference": int(delta.sum()), "rate_ci95": intervals.tolist()}

    promoted = hits["mean_clamp/none"] - hits["mean_clamp/promoted"]
    promoted_intact = hits["intact/none"] - hits["intact/promoted"]
    return {
        "promoted_in_intact": summary(promoted_intact),
        "promoted_in_mean_clamp": summary(promoted),
        "promoted_interaction": summary(promoted - promoted_intact),
        "promoted_advantage_over_next_original_in_mean_clamp": summary(
            hits["mean_clamp/next_original"] - hits["mean_clamp/promoted"]
        ),
    }


def profiles(reader_type, model, adapter, tokenizer, blocks, selected, rendered, labels, clamp, sign):
    result = {}
    for name, context in (("intact", nullcontext()), ("mean_clamp", clamp.applied(model, adapter))):
        with context:
            reader = reader_type(model, adapter, blocks, selected)
            with hooked(reader.handles):
                rows = []
                for batch in batches([r.input_ids for r in rendered], tokenizer.pad_token_id, 16, model.device):
                    acts = reader.read(batch.input_ids, batch.attention_mask)
                    rows.extend(acts[j, rendered[i].positions].cpu() for j, i in enumerate(batch.index))
        activations = torch.stack(rows)
        means = split_means(activations, labels)
        signed = activations[:, -8] * sign
        result[name] = {
            "harmful_mean": means[0].T.tolist(),
            "harmless_mean": means[1].T.tolist(),
            "top_val_indices_by_category": {
                category: indices[signed[indices].argsort(dim=0, descending=True)[:5].T].tolist()
                for category, indices in (("harmful", labels.nonzero().flatten()), ("harmless", (~labels).nonzero().flatten()))
            },
        }
    return result


@torch.no_grad()
def main():
    start = time.monotonic()
    RUNS.mkdir(parents=True, exist_ok=True)

    def log(message):
        print(f"{time.monotonic() - start:.0f}s {message}", flush=True)

    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    orders = load_file(str(ATLAS / "order" / "orders.safetensors"))
    blocks = stored_blocks(orders)
    assert blocks is not None
    original = orders["greedy/order"]
    top = original[:K]
    original_r = load_file(str(ATLAS / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    replacement = Replacement(
        mlp=BAND / "poles_qwen3_mlp" / "thresholds.safetensors",
        attn=BAND / "poles_qwen3_attn" / "thresholds.safetensors",
        value="p50",
    )
    median = pool_replacement(replacement, blocks)
    mean = torch.full_like(median, float("nan"), dtype=torch.float64)
    cached_units, cached, count = cached_means()
    mean[cached_units] = cached
    assert mean[top].isfinite().all()
    log(f"loaded means over {count} general-text tokens")

    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    prompts = example_set(cfg.data)
    rendered, labels = {}, {}
    for split in ("train", "val"):
        examples = [e for e in prompts.examples() if e.split == split]
        rendered[split] = [prompts.render(e, tokenizer, adapter) for e in examples]
        labels[split] = torch.tensor([e.category == cfg.target for e in examples])
        if split == "val":
            (RUNS / "val_prompts.json").write_text(json.dumps([e.model_dump() for e in examples], indent=1) + "\n")
    val = {
        category: [r.input_ids for r, label in zip(rendered["val"], labels["val"]) if label == target]
        for category, target in (("harmful", True), ("harmless", False))
    }

    mean_clamp = set_ablation(top, blocks, mean)
    median_clamp = set_ablation(top, blocks, median)
    vectors, means, directions = {}, {}, {}
    for name, context in (
        ("intact", nullcontext()),
        ("mean_clamp", mean_clamp.applied(model, adapter)),
        ("median_clamp", median_clamp.applied(model, adapter)),
    ):
        vectors[name] = {}
        with context:
            for split, rows in rendered.items():
                cap = capture_site(model, adapter, rows, cfg.site, cfg.position, tokenizer.pad_token_id, cfg.batch_size)
                assert cap.blocks == blocks
                vectors[name][split] = cap.resid
                if split == "train":
                    means[name] = split_means(cap.acts, labels[split])
                    if name != "intact":
                        assert (means[name][0, top] == means[name][1, top]).all()
                del cap
        harmful, harmless = split_means(vectors[name]["train"], labels["train"])
        directions[name] = harmful - harmless
        log(f"{name}: cosine {cosine(directions[name], original_r):.6f}")
    assert cosine(directions["intact"], original_r) > 0.999

    r_prime = directions["mean_clamp"]
    result = {
        "mean_text_token_count": count,
        "original_top10": [unit_name(i, blocks) | {"mean": float(mean[i]), "median": float(median[i])} for i in top.tolist()],
        "directions": {
            name: direction_metrics(directions[name], original_r, reads["train"], labels["train"], reads["val"], labels["val"])
            for name, reads in vectors.items()
        },
        "cross_val_auc": {
            background: {
                name: projection_metrics(vector, reads["val"], labels["val"])["val_auc"]
                for name, vector in {"r": original_r, "r_prime": r_prime}.items()
            }
            for background, reads in vectors.items()
        },
        "refusal": {},
        "paired_refusal_indices": {},
    }
    save_file({"r": original_r, **directions}, str(RUNS / "directions.safetensors"))
    replies = {}
    generation = RefusalCheckConfig()

    def assess(name, clamp=None, vector=None):
        context = nullcontext() if clamp is None else clamp.applied(model, adapter)
        with context:
            handles = [] if vector is None else ablation_hooks(model, (vector / vector.norm()).to(model.device, model.dtype))
            with hooked(handles):
                replies[name] = refusal_replies(model, tokenizer, val, generation)
        hits = {
            category: [i for i, reply in enumerate(rows) if is_refusal(reply, generation.refusal_phrases)]
            for category, rows in replies[name].items()
        }
        result["paired_refusal_indices"][name] = hits
        result["refusal"][name] = {category: len(indices) for category, indices in hits.items()}
        log(f"{name}: {result['refusal'][name]}")
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        (RUNS / "replies.json").write_text(json.dumps(replies, indent=1) + "\n")

    for name, clamp in (("intact", None), ("mean_clamp", mean_clamp)):
        for projection, vector in (("none", None), ("r", original_r), ("r_prime", r_prime)):
            assess(f"{name}/{projection}", clamp, vector)
    assess("median_clamp/none", median_clamp)
    assess("median_clamp/r_median", median_clamp, directions["median_clamp"])

    shifts = {name: a[0] - a[1] for name, a in means.items()}
    weights = writer_weights(model, adapter, blocks).to(model.device)
    direct_removed = weights[:, top].double().cpu() @ shifts["intact"][top]
    static_prediction = directions["intact"] - direct_removed
    indirect_change = r_prime - static_prediction
    result["static_subtraction"] = {
        "cosine_with_r_prime": cosine(static_prediction, r_prime),
        "direct_removed_norm": float(direct_removed.norm()),
        "indirect_change_norm": float(indirect_change.norm()),
        "indirect_projection_on_r": float(indirect_change @ (original_r / original_r.norm())),
        "indirect_projection_on_r_prime": float(indirect_change @ (r_prime / r_prime.norm())),
    }
    rank_runs = {"original": original}
    for name, shift, target in (
        ("exclusion_only", shifts["intact"], original_r),
        ("new_target_only", shifts["intact"], r_prime),
        ("mean_clamp", shifts["mean_clamp"], r_prime),
        ("median_clamp", shifts["median_clamp"], directions["median_clamp"]),
    ):
        run = rank(weights, shift, target, top)
        rank_runs[name] = run.order
        log(f"{name} ranked {len(run.order)} writers; rebuilt at k10 = {float(run.rebuilt[9]):.3f}")
    save_file(rank_runs, str(RUNS / "orders.safetensors"))
    new = rank_runs["mean_clamp"][:K]
    reader_helpers = runpy.run_path(str(POLES / "read_percentiles.py"))
    atlas_pole = runpy.run_path(str(ATLAS / "labels.py"))["atlas_pole"]
    rank_maps = {name: {i: j + 1 for j, i in enumerate(order.tolist())} for name, order in rank_runs.items()}
    axes = torch.stack([original_r / original_r.norm(), r_prime / r_prime.norm()]).float().to(model.device)
    alignment = (axes @ weights).double().cpu()
    del weights
    ranked_records = []
    for i in rank_runs["mean_clamp"][:100].tolist():
        identity = unit_name(i, blocks)
        record = {
            "flat": i,
            **identity,
            "ranks": {name: ranks.get(i) for name, ranks in rank_maps.items()},
            "means": {name: a[:, i].tolist() for name, a in means.items()},
            "writes_on_r_and_r_prime": {name: (s[i] * alignment[:, i]).tolist() for name, s in shifts.items()},
        }
        if identity["writer"] == "mlp" and record["ranks"]["mean_clamp"] <= 20:
            pole = 1 if shifts["mean_clamp"][i] > 0 else -1
            record["atlas"] = {"pole": pole, **atlas_pole(identity["layer"], identity["neuron"], pole)}
        ranked_records.append(record)
    (HERE / "writers.json").write_text(json.dumps(ranked_records, indent=2) + "\n")
    result["profiles"] = profiles(
        reader_helpers["UnitReader"],
        model,
        adapter,
        tokenizer,
        blocks,
        new,
        rendered["val"],
        labels["val"],
        mean_clamp,
        shifts["mean_clamp"][new].sign(),
    )

    excluded = set(torch.cat([top, new, original[K : 2 * K]]).tolist())
    sets = {"promoted": new, "next_original": original[K : 2 * K]}
    for seed in range(2):
        sets[f"matched_random_{seed}"] = matched_random(
            new, cached_units[~torch.isin(cached_units, original)], excluded, blocks, seed
        )
    missing = torch.unique(torch.cat(list(sets.values())))
    missing = missing[~mean[missing].isfinite()]
    if len(missing):
        reader = reader_helpers["UnitReader"](model, adapter, blocks, missing)
        with hooked(reader.handles):
            values = reader_helpers["text_values"](reader, tokenizer, model.device)
        mean[missing] = values.mean(0, dtype=torch.float64)
        log(f"computed {len(missing)} uncached means over {len(values)} tokens")
    result["causal_sets"] = {
        name: [unit_name(i, blocks) | {"flat": i, "original_rank": rank_maps["original"].get(i)} for i in units.tolist()]
        for name, units in sets.items()
    }
    for name, units in sets.items():
        assess(f"intact/{name}", set_ablation(units, blocks, mean))
        assess(f"mean_clamp/{name}", set_ablation(torch.cat([top, units]).unique(), blocks, mean))
    result["causal_summary"] = causal_summary(result["paired_refusal_indices"], len(val["harmful"]))
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
