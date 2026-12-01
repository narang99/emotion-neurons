"""Atlas poles that may belong to each theme of a themes file: shortlists for the picking agents. CPU, seconds.

    python experiments/stupid-refusals/candidates.py --atlas gemma-4-12b --themes <themes.json> --out <folder>

- Atlas: neuron-lens labels in runs/atlas/<atlas>/labels/ (every pole's `fires` and `writes`, with confidences).
- A pole is a candidate of a theme when its fires or writes text contains one of the theme's keywords and its
  fires_conf is at least MIN_CONF; ranked by keyword hits, then fires_conf; the first MAX_PER_THEME kept.
- Writes <out>/<theme>.tsv (id, fires, writes).
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ATLASES = Path("runs/atlas")
MIN_CONF, MAX_PER_THEME = 0.4, 400


def labels(atlas: str) -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(f) for f in sorted((ATLASES / atlas / "labels").glob("L*.parquet"))], ignore_index=True)
    d["id"] = d.layer.astype(str) + "/" + d.neuron.astype(str) + d.pole.map({1: "+", -1: "-"})
    d["text"] = (d.fires.fillna("") + " || " + d.writes.fillna("")).str.lower()
    return d[d.fires_conf >= MIN_CONF]


def theme_candidates(d: pd.DataFrame, keywords: list[str]) -> pd.DataFrame:
    hits = d.text.str.count("|".join(re.escape(k.lower()) for k in keywords))
    out = d[hits > 0].assign(hits=hits[hits > 0])
    return out.sort_values(["hits", "fires_conf"], ascending=False).head(MAX_PER_THEME)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas", required=True)
    parser.add_argument("--themes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    d = labels(args.atlas)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in json.loads(Path(args.themes).read_text())["themes"]:
        c = theme_candidates(d, t["keywords"])
        c[["id", "fires", "writes"]].to_csv(out / f"{t['name']}.tsv", sep="\t", index=False)
        print(f"[{t['name']}] {len(c)} candidates", flush=True)


if __name__ == "__main__":
    main()
