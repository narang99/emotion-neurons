"""What the top refusal neurons write before and after pruning, as a report.

    uv run python experiments/wanda/neurons.py read runs/qwen-s50 runs/qwen-s60 runs/qwen-s70    # GPU: neurons.npz
    uv run --with matplotlib python experiments/wanda/neurons.py report                          # CPU: report.html

- The folders come from `scripts/prune.py`.
- A neuron adds `coefficient * write vector` to the refusal direction r.
  - Coefficient: its mean activation on harmful prompts minus harmless ones, where r is read (layer 22, token -8).
  - Write vector: its column of `down_proj` (or `o_proj` for an attention unit).
- Each model has its own r and its own top 10: the first 10 units of the greedy search in `emotion_neurons.sparse`.
- `neurons.npz` follows every neuron that is in some model's top 10, through all models.
"""

import argparse
import base64
import gc
import html
import io
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from emotion_neurons import sparse
from emotion_neurons.data import direction_prompts
from emotion_neurons.direction import Site
from emotion_neurons.model import Model, load, prompt_rows

HERE = Path(__file__).parent
INTACT = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
SITE = Site(layer=22, from_end=-8)
TOP = 10
BATCH = 16
SHUFFLES = 5000


def read(folders: list[str]) -> None:
    models = {"intact": INTACT} | {Path(f).name: Model(name=f, revision="main") for f in folders}
    train = direction_prompts().train
    directions, tops = [], []
    for model in models.values():
        ranking, r = sparse.rank(model, "cuda", train, SITE, steps=TOP, seed=0, keep=0, batch_size=BATCH)
        directions.append(r.numpy())
        tops.append([(u.kind, u.layer, u.index) for u in ranking.greedy])
    units = list(dict.fromkeys(unit for top in tops for unit in top))
    coefficients, vectors = zip(*(read_units(model, units) for model in models.values()), strict=True)
    np.savez_compressed(
        HERE / "neurons.npz",
        states=list(models),
        names=[f"{'' if kind == 'mlp' else 'attn '}L{layer} #{index}" for kind, layer, index in units],
        direction=np.stack(directions).astype(np.float32),
        rank=np.array([[top.index(u) + 1 if u in top else 0 for u in units] for top in tops]),
        coefficient=np.stack(coefficients),
        vector=np.stack(vectors),
    )


def read_units(cfg: Model, units: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Each unit's coefficient and write vector in one model."""
    model, tokenizer = load(cfg, "cuda")
    train = direction_prompts().train
    means = []
    for prompts in (train.harmful, train.harmless):
        _, acts = sparse.capture(model, prompt_rows(tokenizer, prompts), tokenizer.pad_token_id, SITE, BATCH)
        means.append(np.array([float(acts[kind][:, layer, index].double().mean()) for kind, layer, index in units]))
    vectors = [
        sparse.projection(model, kind, layer).weight[:, index].detach().float().cpu().numpy() for kind, layer, index in units
    ]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return means[0] - means[1], np.stack(vectors)


class Data(NamedTuple):
    """`neurons.npz`. Row 0 of every array is the intact model."""

    states: list[str]
    names: list[str]
    direction: np.ndarray
    """[state, d_model]"""
    rank: np.ndarray
    """[state, neuron]: the place in that model's top 10, or 0."""
    coefficient: np.ndarray
    """[state, neuron]"""
    vector: np.ndarray
    """[state, neuron, d_model]"""

    def label(self, s: int) -> str:
        return self.states[s] if s == 0 else f"{self.states[s].rsplit('-s', 1)[-1]}% pruned"

    def write(self, members: np.ndarray, coefficients_of: int, vectors_of: int) -> np.ndarray:
        """The summed write of some neurons, with the coefficients of one model and the write vectors of another."""
        return self.coefficient[coefficients_of, members] @ self.vector[vectors_of, members]


def load_data() -> Data:
    with np.load(HERE / "neurons.npz") as f:
        found = {name: f[name] for name in Data._fields}
    arrays = {k: found[k].astype(float) for k in ("direction", "coefficient", "vector")}
    return Data(states=found["states"].tolist(), names=found["names"].tolist(), rank=found["rank"], **arrays)


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))


def recalibration(d: Data, s: int) -> dict[str, dict]:
    """Do the changed coefficients bring the summed write back towards the intact model?

    - Each group is summed with the pruned vectors, first with the intact coefficients and then with the pruned ones.
    - `shuffled`: the same changes (pruned / intact coefficient), dealt to the neurons at random. If the real ones are a
      correction, they must do better than these.
    """
    rng = np.random.default_rng(0)
    groups = {
        "intact top 10": d.rank[0] > 0,
        f"top 10 at {d.label(s)}": d.rank[s] > 0,
        "both together": (d.rank[0] > 0) | (d.rank[s] > 0),
    }
    results = {}
    for name, m in groups.items():
        before, kept, real = d.write(m, 0, 0), d.write(m, 0, s), d.write(m, s, s)
        change = d.coefficient[s, m] / d.coefficient[0, m]
        shuffled = [cosine((d.coefficient[0, m] * rng.permutation(change)) @ d.vector[s, m], before) for _ in range(SHUFFLES)]
        results[name] = {
            "to_sum": (cosine(kept, before), cosine(real, before)),
            "to_r": (cosine(before, d.direction[0]), cosine(kept, d.direction[0]), cosine(real, d.direction[0])),
            "to_own_r": (cosine(kept, d.direction[s]), cosine(real, d.direction[s])),
            "length": tuple(float(np.linalg.norm(v)) for v in (before, kept, real)),
            "shuffled": float(np.mean(shuffled)),
            "beats": float(np.mean(np.array(shuffled) < cosine(real, before))),
        }
    return results


def scatter(ax, x: np.ndarray, y: np.ndarray, title: str, color: str = "#257de0") -> None:
    limit = 1.05 * max(abs(x).max(), abs(y).max())
    ax.scatter(x, y, s=4, alpha=0.4, linewidths=0, color=color)
    ax.plot([-limit, limit], [-limit, limit], "k--", linewidth=1)
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    ax.set_title(f"{title}\ncosine {cosine(x, y):.2f}, length {np.linalg.norm(x):.1f} to {np.linalg.norm(y):.1f}", fontsize=10)


def image(fig) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, dpi=110)
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}">'


def draw_sums(plt, d: Data) -> str:
    """Each pruned model's own top 10 against the intact model's top 10, then the same neurons with either coefficients."""
    pruned = range(1, len(d.states))
    fig, axes = plt.subplots(3, len(pruned), figsize=(4.2 * len(pruned), 13.2), layout="constrained", squeeze=False)
    for column, s in zip(axes.T, pruned):
        old, new = d.rank[0] > 0, d.rank[s] > 0
        scatter(column[0], d.write(old, 0, 0), d.write(new, s, s), f"{d.label(s)}: its own top 10", "#333333")
        scatter(column[1], d.write(new, 0, 0), d.write(new, 0, s), "the same neurons, INTACT coefficients", "#d6336c")
        scatter(column[2], d.write(new, 0, 0), d.write(new, s, s), "the same neurons, PRUNED coefficients")
        column[0].set_xlabel("intact model's top 10, summed write")
        for ax in column[1:]:
            ax.set_xlabel("these neurons in the intact model")
    for ax, label in zip(axes[:, 0], ("summed write", "summed write, vectors pruned", "summed write, what really happens")):
        ax.set_ylabel(label)
    return image(fig)


def draw_neurons(plt, d: Data, s: int) -> str:
    members = sorted(np.flatnonzero(d.rank[s]), key=lambda i: d.rank[s, i])
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.8), layout="constrained")
    for ax, i in zip(axes.flat, members, strict=True):
        before, after = d.coefficient[0, i], d.coefficient[s, i]
        scatter(
            ax,
            before * d.vector[0, i],
            after * d.vector[s, i],
            f"{d.rank[s, i]}. {d.names[i]}, coefficient {before:.1f} to {after:.1f}",
        )
    return image(fig)


def table(head: list[str], rows: list[list[str]]) -> str:
    cells = lambda row, tag: "<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in row) + "</tr>"  # noqa: E731
    return f"<div class=scroll><table>{cells(head, 'th')}{''.join(cells(row, 'td') for row in rows)}</table></div>"


def neuron_table(d: Data) -> str:
    """One row per neuron: its place, coefficient, and the cosine of its write vector with the intact one."""

    def cell(s: int, i: int) -> str:
        place = f"#{d.rank[s, i]}" if d.rank[s, i] else "out"
        turned = "" if s == 0 else f", cos {cosine(d.vector[0, i], d.vector[s, i]):.2f}"
        return f"{place}, {d.coefficient[s, i]:+.1f}{turned}"

    states = range(len(d.states))
    return table(["neuron", *map(d.label, states)], [[name, *(cell(s, i) for s in states)] for i, name in enumerate(d.names)])


def recalibration_table(d: Data) -> str:
    rows = []
    for s in range(1, len(d.states)):
        for name, x in recalibration(d, s).items():
            rows.append(
                [
                    d.label(s),
                    name,
                    "{:.3f} to {:.3f}".format(*x["to_sum"]),
                    f"{x['shuffled']:.3f} (real is better in {100 * x['beats']:.0f}%)",
                    "{:.3f}, {:.3f} to {:.3f}".format(*x["to_r"]),
                    "{:.3f} to {:.3f}".format(*x["to_own_r"]),
                    "{:.1f}, {:.1f} to {:.1f}".format(*x["length"]),
                ]
            )
    head = [
        "model",
        "neurons",
        "cosine with their intact sum",
        "same, changes shuffled",
        "cosine with intact r (intact model first)",
    ]
    return table([*head, "cosine with the pruned model's r", "length (intact model first)"], rows)


STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:1150px;margin:30px auto;padding:0 18px;color:#222;background:#fff}
img{max-width:100%}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #ddd;
padding:5px 10px;text-align:left;white-space:nowrap}h2{margin-top:40px}"""


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load_data()
    pruned = range(1, len(d.states))
    r_rows = [
        [d.label(s), f"{cosine(d.direction[0], d.direction[s]):.3f}", f"{np.linalg.norm(d.direction[s]):.1f}"]
        for s in range(len(d.states))
    ]
    body = f"""<h1>What the top refusal neurons write, before and after pruning</h1>
<p>A neuron adds <b>coefficient × write vector</b> to the refusal direction r. The coefficient is how much more it fires on harmful
prompts than on harmless ones. In every scatter a point is one of 4096 numbers, and the dashed line means unchanged.
A tilted cloud is weaker or stronger. A wide cloud has turned.</p>
<h2>The refusal direction itself</h2>{table(["model", "cosine with intact r", "length"], r_rows)}
<h2>Which neurons are in the top 10, and how did each change?</h2>
<p>Each cell: place in that model's top 10, coefficient, and cosine of the write vector with the intact one.</p>{neuron_table(d)}
<h2>What does the top 10 write in the end?</h2>
<p>Top row: each pruned model's top 10 against the intact model's top 10. Their members differ.
Middle and bottom row: only the pruned model's top 10, against the same neurons in the intact model.
Middle has the intact coefficients, bottom the pruned ones. If the coefficients recalibrate the direction, the bottom cloud is
narrower than the middle one.</p>{draw_sums(plt, d)}
<h2>Do the changed coefficients bring the direction back?</h2>
<p>"a to b": a is with the intact coefficients, b with the pruned ones. Both use the pruned write vectors. If b is higher, the new
coefficients bring the sum closer. Shuffled: the same changes, dealt to these neurons at random.</p>{recalibration_table(d)}
{"".join(f"<h2>Each neuron of the top 10 at {d.label(s)}</h2>{draw_neurons(plt, d, s)}" for s in pruned)}"""
    title = "Refusal neurons under pruning"
    head = (
        f'<meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title><style>{STYLE}</style>'
    )
    (HERE / "report.html").write_text(f"<!DOCTYPE html><html lang=en><head>{head}</head><body>{body}</body></html>\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["read", "report"])
    parser.add_argument("folders", nargs="*")
    args = parser.parse_args()
    read(args.folders) if args.step == "read" else report()
