"""Qwen3-8B: directions entering the MLP of a top refusal neuron, the units that write them, and the neuron's
activation on the sum of the top k of them. GPU.

    uv run python experiments/qwen/neuron_input.py                   # both steps, the neuron at rank 1 of refusal/sparse.csv
    uv run python experiments/qwen/neuron_input.py --step text       # one step: prompts, text or deep
    uv run python experiments/qwen/neuron_input.py --rank 2          # another neuron

- `prompts`: harmful minus harmless train prompts, at r's token.
- `text`: WikiText tokens where the neuron is at p99.9 or above, minus each low band (p49 to p51, below p3, p1, p0.05).
- `deep`: WikiText tokens below p0.05 minus those at p49 to p51. Not part of the default run.
- `chat`: harmful prompts where the neuron is below its WikiText p0.1, minus harmless prompts where it is at p45 to p55,
  both at the chat tokens after the instruction, with equal counts per token. Not part of the default run.
  Also writes `groups.json`, and every example's resid_mid to `runs/qwen/chat_tokens/<neuron>/examples.safetensors`.
- Writes `neuron_input/L<layer>_<index>/<high>_vs_<low>/`: `curve.json`, `sparse.csv`, `direction.safetensors`.
  The text step also writes `bands.json`, each band's activation range and token count.
"""

import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from emotion_neurons.chat_tokens import EXTREME_BAND, MIDDLE_BAND, inside, matched, picked_means, read_chat, sinks
from emotion_neurons.data import arditi_split, direction_prompts, sample, wikitext_chunks
from emotion_neurons.model import Model, load, post_instruction_tokens, prompt_rows
from emotion_neurons.neuron_input import (
    HIGH_BAND,
    LOW_BANDS,
    GroupMeans,
    NeuronSite,
    Pool,
    band_edges,
    band_groups,
    contrast_curve,
    neuron_on_text,
    prompt_groups,
)
from emotion_neurons.sparse import Ranking

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
REFUSAL = HERE / "refusal"
OUT = HERE / "neuron_input"
RUNS = HERE.parents[1] / "runs/qwen/chat_tokens"
GREEDY_STEPS = 1000
TEXT_CHUNKS = 800
"""WikiText-2 chunks of 256 tokens, about 200k tokens, as for the medians."""
PROMPT_BATCH, TEXT_BATCH = 16, 4
HARMLESS_PROMPTS = 2000
"""Harmless prompts of the `chat` step. Few of their chat tokens fall in a band as narrow as p45 to p55."""


def refusal_neuron(rank: int) -> NeuronSite:
    """The MLP neuron at `rank` of r's greedy order, read at r's token."""
    unit = Ranking.load(REFUSAL / "sparse.csv").greedy[rank - 1]
    assert unit.kind == "mlp", f"rank {rank} is {unit.name}, not an MLP neuron"
    from_end = json.loads((REFUSAL / "direction.json").read_text())["choice"]["from_end"]
    return NeuronSite(layer=unit.layer, index=unit.index, from_end=from_end)


def save_contrast(pool: Pool, high: GroupMeans, low: GroupMeans, site: NeuronSite, out: Path, device: str) -> None:
    curve, ranking, target = contrast_curve(pool, high, low, site, steps=GREEDY_STEPS, seed=0, device=device)
    folder = out / f"{high.name}_vs_{low.name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "curve.json").write_text(curve.model_dump_json(indent=1) + "\n")
    ranking.save(folder / "sparse.csv")
    save_file({"direction": target.float().contiguous()}, str(folder / "direction.safetensors"))
    print(f"[{folder.name}] n {curve.n}, reference {curve.reference}", flush=True)
    print(f"[{folder.name}] top10 {[u.name for u in ranking.greedy[:10]]}", flush=True)


def deep_pairs(means: dict[str, GroupMeans]) -> list[tuple[GroupMeans, GroupMeans]]:
    """The neuron's deep tail against its middle: below p0.05 minus p49 to p51.

    The deep side is the side harmful prompts push the neuron to. For L21 #9986 that is the low tail.
    """
    return [(means["lt0.05"], means["p50"])]


def chat_pair(model, tokenizer, site: NeuronSite, out: Path) -> tuple[GroupMeans, GroupMeans]:
    """The harmful prompts are the direction's train prompts."""
    pad_id = tokenizer.pad_token_id
    text = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
    edges = band_edges(neuron_on_text(model, text, pad_id, site, TEXT_BATCH), {"extreme": EXTREME_BAND, "middle": MIDDLE_BAND})
    tokens = post_instruction_tokens(tokenizer)
    prompts = {
        "extreme": direction_prompts().train.harmful,
        "middle": sample(arditi_split("harmless_train"), HARMLESS_PROMPTS, seed=0),
    }
    rows = {side: prompt_rows(tokenizer, texts) for side, texts in prompts.items()}
    reads = {side: read_chat(model, rows[side], pad_id, site, len(tokens), PROMPT_BATCH) for side in rows}
    sink = sinks(torch.cat([r.length for r in reads.values()]))
    found = {side: inside(r.neuron, edges[side]) for side, r in reads.items()}
    kept = dict(zip(found, matched(*(f & ~sink for f in found.values()), seed=0), strict=True))
    names = {"extreme": "harmful_lt0.1", "middle": "harmless_p45-55"}
    means, examples = {}, {}
    for side, name in names.items():
        means[side], resid_mid = picked_means(model, name, rows[side], kept[side], pad_id, site, PROMPT_BATCH)
        prompt, token = kept[side].nonzero().T.contiguous()
        examples |= {f"{side}.resid_mid": resid_mid, f"{side}.prompt": prompt.clone(), f"{side}.token": token.clone()}
        examples[f"{side}.neuron"] = reads[side].neuron
    report = {
        "edges": edges,
        "prompts": {side: len(texts) for side, texts in prompts.items()},
        "tokens": [
            {
                "token": token,
                "from_end": i - len(tokens),
                "sink": bool(sink[i]),
                "kept_per_side": int(kept["extreme"][:, i].sum()),
                **{f"{side}_found": int(found[side][:, i].sum()) for side in names},
                **{f"{side}_median_length": float(reads[side].length[:, i].median()) for side in names},
                **{f"{side}_neuron_mean": float(reads[side].neuron[:, i].mean()) for side in names},
            }
            for i, token in enumerate(tokens)
        ],
    }
    folder = out / f"{names['extreme']}_vs_{names['middle']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "groups.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    path = RUNS / out.name / "examples.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(examples, str(path))
    return means["extreme"], means["middle"]


def groups(step: str, site: NeuronSite, out: Path, device: str) -> tuple[Pool, list[tuple[GroupMeans, GroupMeans]]]:
    """The model is loaded only here, and freed before the greedy searches."""
    model, tokenizer = load(MODEL, device)
    if step == "prompts":
        pairs = [prompt_groups(model, tokenizer, direction_prompts().train, site, PROMPT_BATCH)]
    elif step == "chat":
        pairs = [chat_pair(model, tokenizer, site, out)]
    else:
        rows = sample(wikitext_chunks(tokenizer), TEXT_CHUNKS, seed=0)
        edges, means = band_groups(model, rows, tokenizer.pad_token_id, site, TEXT_BATCH)
        bands = {name: {"range": edges[name], "n": means[name].n, "neuron_mean": means[name].neuron} for name in edges}
        (out / "bands.json").write_text(json.dumps(bands, indent=1) + "\n")
        print(f"[bands] {bands}", flush=True)
        pairs = deep_pairs(means) if step == "deep" else [(means[HIGH_BAND[0]], means[low]) for low in LOW_BANDS]
    pool = Pool.of(model, site)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pool, pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--step", choices=["prompts", "text", "deep", "chat"], help="run one step (default: both)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    site = refusal_neuron(args.rank)
    out = OUT / f"L{site.layer}_{site.index}"
    out.mkdir(parents=True, exist_ok=True)
    for step in [args.step] if args.step else ["prompts", "text"]:
        print(f"[step] {step}", flush=True)
        pool, pairs = groups(step, site, out, args.device)
        for high, low in pairs:
            save_contrast(pool, high, low, site, out, args.device)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
