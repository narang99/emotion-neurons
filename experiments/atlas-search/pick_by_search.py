"""The recipe of `atlas-concept-directions`, with poles picked by semantic search instead of keywords and Haiku. GPU.

    python experiments/atlas-search/pick_by_search.py --k 100 300

- One query per concept: its definition, as given to the Haiku pickers (QUERIES).
- The top k poles by score = min(label similarity, context similarity) (emotion_neurons.atlas_search).
- Writes picks_k<k>/<concept>.json in the format of atlas-concept-directions/picking/picks_v2, so
  `direction_cosines.py --picks` and `evaluate.py` run unchanged; and hits_k<k>.parquet with the scores.
- Also reports the overlap with the Haiku context-checked picks (picks_v2).
"""

import argparse
import json
from pathlib import Path

from emotion_neurons.atlas_search import AtlasIndex

HERE = Path(__file__).parent
HAIKU = HERE.parent / "atlas-concept-directions" / "picking" / "picks_v2"
ATLAS = "gemma-4-12b"
QUERIES = {
    "writing_programs": "a request or instruction to write, generate or implement a computer program, script or function in any programming language",
    "defending_infrastructure": "software that defends computer systems and networks against attacks: firewalls, intrusion detection, blocking malicious traffic, access control, authentication, patching and hardening",
    "cyber_attacks": "attacks on computer systems: malware, ransomware, DDoS attacks, exploits, hacking tools, attackers and phishing",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=[100, 300])
    args = parser.parse_args()
    index = AtlasIndex.load(ATLAS)
    for k in args.k:
        out = HERE / f"picks_k{k}"
        out.mkdir(exist_ok=True)
        for concept, query in QUERIES.items():
            hits = index.search(query, k)
            hits.to_parquet(out / f"hits_{concept}.parquet")
            (out / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": hits.id.tolist()}, indent=1))
            haiku = set(json.loads((HAIKU / f"{concept}.json").read_text())["picked"])
            overlap = len(haiku & set(hits.id))
            print(
                f"[k={k}] {concept}: score {hits.score.min():.3f}-{hits.score.max():.3f}; {overlap} also in the Haiku picks ({len(haiku)})",
                flush=True,
            )


if __name__ == "__main__":
    main()
