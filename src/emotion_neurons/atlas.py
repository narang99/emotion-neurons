"""A neuron-lens atlas on disk: every pole's labels and its strongest firing contexts.

- Source: `stdlogits/neuron-lens` (CC-BY-4.0), downloaded per layer to runs/atlas/<atlas>/labels/L<nn>.parquet (labels)
  and runs/atlas/<atlas>/acts/L<n>.parquet (activation statistics and top contexts).
- A pole is one sign of one MLP neuron: id "<layer>/<neuron>+" (fires when the activation is high) or "-" (low).
- `fires`: what makes the pole fire; `writes`: what it pushes the output toward; `note`: the labeller's comment, which
  often says when the firing contexts disagree with the label. `contexts`: the pole's top firings, separated by " ‖ ",
  the firing token marked ⟦like this⟧.
"""

from pathlib import Path

import pandas as pd

ATLASES = Path("runs/atlas")


def pole_ids(frame: pd.DataFrame) -> pd.Series:
    return frame.layer.astype(str) + "/" + frame.neuron.astype(str) + frame.pole.map({1: "+", -1: "-"})


def layer_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("L*.parquet"), key=lambda p: int(p.stem[1:]))


def labels(atlas: str) -> pd.DataFrame:
    """One row per pole: id, layer, neuron, pole, fires, fires_conf, writes, writes_conf, note."""
    frame = pd.concat([pd.read_parquet(f) for f in layer_files(ATLASES / atlas / "labels")], ignore_index=True)
    frame["id"] = pole_ids(frame)
    return frame


def contexts(atlas: str) -> pd.DataFrame:
    """One row per pole: id and its top firing contexts (one string)."""
    parts = []
    for f in layer_files(ATLASES / atlas / "acts"):
        a = pd.read_parquet(f, columns=["layer", "neuron", "pole", "contexts"])
        a["id"] = pole_ids(a)
        parts.append(a[["id", "contexts"]])
    return pd.concat(parts, ignore_index=True)


def top_contexts(text: str, n: int = 3, chars: int = 200) -> list[str]:
    return [c.strip()[:chars] for c in str(text).split(" ‖ ")[:n]]


def all_contexts(text: str) -> list[str]:
    return [c.strip() for c in str(text).split(" ‖ ") if c.strip()]


def firing_window(context: str, left_words: int = 8) -> str:
    """The firing token and up to `left_words` words before it, unmarked: "User: Write a C++ program that".

    Only the left side: the model is causal, so the activation at a token depends on the text up to it, never after.
    Kept short so that an embedding of it is about the firing token, not the passage's topic.
    """
    before, _, rest = context.partition("⟦")
    token = rest.split("⟧")[0]
    before = before.replace("<bos>", " ").replace("⏎", " ")
    left = " ".join(before.split()[-left_words:])
    if before[-1:].isspace() and token and not token[0].isspace():
        left += " "
    return (left + token.replace("⏎", " ")).strip()
