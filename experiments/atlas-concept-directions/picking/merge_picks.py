"""Merge the 15 evidence-based pick files into one file per concept. CPU, seconds.

    python experiments/atlas-concept-directions/picking/merge_picks.py

- Each picker read one shard (shards/<concept>_<k>.tsv, built by build_shards.py) and kept poles whose top firing
  contexts are on-concept (picks/<concept>_<k>.json).
- An id must exist in its own shard. One picker wrote row numbers instead of ids: a number in 1..rows is mapped to the
  shard's id at that row. Ids that resolve to nothing are dropped and counted.
- Writes merged/<concept>.json: {"concept", "kept": [{"id", "why", "kind"}], "dropped"}; writing_programs keeps the
  pickers' kind marks (general, syntax, language:<name>).
"""

import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
CONCEPTS = ["writing_programs", "defending_infrastructure", "cyber_attacks"]
POLE_ID = re.compile(r"^\d+/\d+[+-]$")


def resolve(raw: str, shard_ids: list[str]) -> str | None:
    if POLE_ID.match(raw) and raw in shard_ids:
        return raw
    if raw.isdigit() and 1 <= int(raw) <= len(shard_ids):
        return shard_ids[int(raw) - 1]
    return None


def main():
    (HERE / "merged").mkdir(exist_ok=True)
    for c in CONCEPTS:
        kept, dropped = [], []
        for k in range(5):
            shard_ids = list(pd.read_csv(HERE / "shards" / f"{c}_{k}.tsv", sep="\t").id)
            for entry in json.loads((HERE / "picks" / f"{c}_{k}.json").read_text())["kept"]:
                pole = resolve(str(entry["id"]), shard_ids)
                if pole is None:
                    dropped.append(str(entry["id"]))
                else:
                    kept.append({"id": pole, "why": entry.get("why", ""), "kind": entry.get("kind", "")})
        (HERE / "merged" / f"{c}.json").write_text(json.dumps({"concept": c, "kept": kept, "dropped": dropped}, indent=1))
        print(f"[{c}] {len(kept)} kept, {len(dropped)} dropped", flush=True)


if __name__ == "__main__":
    main()
