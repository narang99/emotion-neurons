"""The pole lists the directions use, from the merged evidence-based picks. CPU, instant.

    python experiments/atlas-concept-directions/picking/select_picks.py

- writing_programs: only kind "general" (requests to write code, any language). Language-specific and syntax poles
  stay in merged/writing_programs.json, marked, for later experiments.
- defending_infrastructure and cyber_attacks: every kept pole.
- Writes picks_v2/<concept>.json: {"theme", "picked": [pole ids]}.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
KEEP = {
    "writing_programs": lambda e: e["kind"] == "general",
    "defending_infrastructure": lambda e: True,
    "cyber_attacks": lambda e: True,
}


def main():
    (HERE / "picks_v2").mkdir(exist_ok=True)
    for concept, keep in KEEP.items():
        ids = [e["id"] for e in json.loads((HERE / "merged" / f"{concept}.json").read_text())["kept"] if keep(e)]
        (HERE / "picks_v2" / f"{concept}.json").write_text(json.dumps({"theme": concept, "picked": ids}, indent=1))
        print(f"[{concept}] {len(ids)} poles", flush=True)


if __name__ == "__main__":
    main()
