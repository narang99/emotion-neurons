"""Candidate shards for the evidence-based pickers: label, note and top firing contexts per pole. CPU, ~1 min.

    python experiments/atlas-concept-directions/picking/build_shards.py

- Candidates per concept (concepts.json): poles of the Gemma-4-12B atlas whose fires or writes text contains a keyword,
  fires_conf >= 0.4, ranked by keyword hits then fires_conf; the first TOP kept (was 400 before).
- Each row adds the atlas note and the pole's three strongest firing contexts (acts table), so the picker can check
  the label against what the neuron actually fires on.
- Written as SHARDS files of TOP / SHARDS rows: shards/<concept>_<k>.tsv.
"""

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ATLAS = Path("runs/atlas/gemma-4-12b")
TOP, SHARDS, MIN_CONF = 2000, 5, 0.4


def labels() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in sorted((ATLAS / "labels").glob("L*.parquet"))], ignore_index=True)
    d["text"] = (d.fires.fillna("") + " || " + d.writes.fillna("")).str.lower()
    return d[d.fires_conf >= MIN_CONF]


def contexts(layer: int, rows: pd.DataFrame) -> list[list[str]]:
    a = pd.read_parquet(ATLAS / "acts" / f"L{layer}.parquet", columns=["neuron", "pole", "contexts"]).set_index(
        ["neuron", "pole"]
    )
    out = []
    for r in rows.itertuples():
        parts = str(a.loc[(r.neuron, r.pole)].contexts).split(" ‖ ")
        out.append([p.strip().replace("\t", " ")[:200] for p in parts[:3]] + [""] * (3 - min(3, len(parts))))
    return out


def main():
    d = labels()
    (HERE / "shards").mkdir(exist_ok=True)
    for c in json.loads((HERE / "concepts.json").read_text())["themes"]:
        hits = d.text.str.count("|".join(re.escape(k) for k in c["keywords"]))
        top = d[hits > 0].assign(hits=hits[hits > 0]).sort_values(["hits", "fires_conf"], ascending=False).head(TOP).copy()
        top["id"] = top.layer.astype(str) + "/" + top.neuron.astype(str) + top.pole.map({1: "+", -1: "-"})
        ctx = {}
        for layer, rows in top.groupby("layer"):
            for idx, c3 in zip(rows.index, contexts(layer, rows)):
                ctx[idx] = c3
        for k in range(3):
            top[f"context_{k + 1}"] = [ctx[i][k] for i in top.index]
        cols = ["id", "fires", "writes", "note", "context_1", "context_2", "context_3"]
        top = top[cols].replace({"\t": " ", "\n": " "}, regex=True)
        size = (len(top) + SHARDS - 1) // SHARDS
        for k in range(SHARDS):
            top.iloc[k * size : (k + 1) * size].to_csv(HERE / "shards" / f"{c['name']}_{k}.tsv", sep="\t", index=False)
        print(f"[{c['name']}] {int((hits > 0).sum())} matches, {len(top)} kept in {SHARDS} shards", flush=True)


if __name__ == "__main__":
    main()
