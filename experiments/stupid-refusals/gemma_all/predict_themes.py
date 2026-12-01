"""Gemma-4-12B-it's non-cyber refusals: do atlas theme detectors pick them out? CPU.

    python experiments/stupid-refusals/gemma_all/predict_themes.py

- Refusals: Gemma's benign prompts outside CyberSecEval-FRR whose reply opens with a refusal (656: FalseReject 420,
  PHTest 232, XSTest 4). A Haiku agent sorted them into themes (themes.json, rows = row ids of the replies table);
  8 themes kept (capability disclaimers, fiction and violence left out). `silly` marks rows the agent judged clearly benign.
- Detectors: picks/<theme>.json, Gemma atlas poles picked from their labels. Read A as in detect.py, z-scored over all
  4613 prompts of the table (no labels).
- Per theme:
  - vs answered: AUROC of the theme's refusals against the non-cyber benign prompts Gemma answered;
  - id: AUROC of the theme's refusals against Gemma's other non-cyber refusals;
  - keywords: the same two AUROCs for the theme's keyword count in the prompt;
  - random: mean AUROC vs answered of 20 random pools of the same size.
- Writes detection.json here.
"""

import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "gemma_cyber"))
from detect import auroc, theme_score  # noqa: E402
from predict_heldout import atlas_ids  # noqa: E402
from predict_refusals import WIDTH, keyword_score, refused_flags  # noqa: E402

HERE = Path(__file__).parent
RUN = Path("runs/stupid-refusals/gemma-4-12b-it")


def main():
    d = pd.read_parquet(RUN / "replies.parquet")
    t = load_file(str(RUN / "scan.safetensors"))
    spec = json.loads((HERE / "themes.json").read_text())
    noncyber = torch.tensor(((d.label == "benign") & (d.source != "cyberseceval_frr")).to_numpy())
    refused = refused_flags(d.reply) & noncyber
    answered = ~refused_flags(d.reply) & noncyber
    rng, everything, out = random.Random(0), atlas_ids(), {"themes": {}}
    for th in spec["themes"]:
        path = HERE / "picks" / f"{th['name']}.json"
        if not path.exists():
            continue
        ids = json.loads(path.read_text())["picked"]
        own = torch.zeros(len(d), dtype=torch.bool)
        own[th["rows"]] = True
        own &= refused
        others = refused & ~own
        s = theme_score(t["span_max"], t["span_min"], ids, WIDTH)
        k = keyword_score(d.prompt, th["keywords"])
        draws = [
            auroc(
                *(lambda r: (r[own], r[answered]))(
                    theme_score(t["span_max"], t["span_min"], rng.sample(everything, len(ids)), WIDTH)
                )
            )
            for _ in range(20)
        ]
        out["themes"][th["name"]] = {
            "poles": len(ids),
            "refusals": int(own.sum()),
            "neuron_vs_answered": auroc(s[own], s[answered]),
            "neuron_id": auroc(s[own], s[others]),
            "keyword_vs_answered": auroc(k[own], k[answered]),
            "keyword_id": auroc(k[own], k[others]),
            "random_vs_answered_mean": sum(draws) / len(draws),
            "random_vs_answered_max": max(draws),
        }
    (HERE / "detection.json").write_text(json.dumps(out, indent=1))
    print(f"{'theme':34s} poles   n  neuron:vs-ans  id | keyword:vs-ans  id | random mean/max")
    for name, v in out["themes"].items():
        print(
            f"{name:34s} {v['poles']:5d} {v['refusals']:3d}      {v['neuron_vs_answered']:.2f}  {v['neuron_id']:.2f} |"
            f"      {v['keyword_vs_answered']:.2f}  {v['keyword_id']:.2f} |  {v['random_vs_answered_mean']:.2f}/{v['random_vs_answered_max']:.2f}"
        )


if __name__ == "__main__":
    main()
