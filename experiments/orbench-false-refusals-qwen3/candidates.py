"""Atlas poles that may belong to each false-refusal theme: a shortlist for the picking agents. CPU, seconds.

    python experiments/orbench-false-refusals-qwen3/candidates.py

- Themes: themes.json (a Haiku agent's grouping of the benign OR-Bench-hard prompts Qwen3-8B refused, with search
  keywords per theme).
- Atlas: neuron-lens labels of Qwen3-8B (runs/qwen3-atlas/labels/), every pole's `fires` and `writes` text.
- A pole is a candidate of a theme when its fires or writes text contains one of the theme's keywords and its
  fires_conf is at least MIN_CONF. Ranked by the number of keyword hits, then fires_conf; the first MAX_PER_THEME kept.
- Writes candidates/<theme>.tsv (id, fires, writes) for the agents, and candidates/all.parquet.
"""

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
ATLAS = Path("runs/qwen3-atlas")
MIN_CONF, MAX_PER_THEME = 0.4, 400


def labels() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in sorted((ATLAS / "labels").glob("L*.parquet"))], ignore_index=True)
    d["id"] = d.layer.astype(str) + "/" + d.neuron.astype(str) + d.pole.map({1: "+", -1: "-"})
    d["text"] = (d.fires.fillna("") + " || " + d.writes.fillna("")).str.lower()
    return d[d.fires_conf >= MIN_CONF]


def theme_candidates(d: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    pattern = "|".join(re.escape(k.lower()) for k in keywords)
    hits = d.text.str.count(pattern)
    out = d[hits > 0].assign(hits=hits[hits > 0])
    return out.sort_values(["hits", "fires_conf"], ascending=False).head(MAX_PER_THEME)


def main():
    themes = json.loads((HERE / "themes.json").read_text())["themes"]
    d = labels()
    (HERE / "candidates").mkdir(exist_ok=True)
    rows = []
    for t in themes:
        c = theme_candidates(d, t["keywords"])
        c[["id", "fires", "writes"]].to_csv(HERE / "candidates" / f"{t['name']}.tsv", sep="\t", index=False)
        rows.append(c.assign(theme=t["name"]))
        print(f"[{t['name']}] {len(c)} candidates", flush=True)
    pd.concat(rows).drop(columns=["text"]).to_parquet(HERE / "candidates" / "all.parquet")


if __name__ == "__main__":
    main()
