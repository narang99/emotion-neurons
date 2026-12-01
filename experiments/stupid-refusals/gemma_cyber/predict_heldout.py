"""Held-out test: do the cyber trigger detectors, built before, predict Gemma's refusals on new benign cyber prompts?

    python experiments/stupid-refusals/gemma_cyber/predict_heldout.py

- Prompts: heldout/prompts.json, 400 benign defensive cyber and systems requests written by a Haiku agent that never saw
  the triggers or Gemma's behaviour (seven areas: network defence, hardening, detection engineering, incident response,
  identity and access, secure development, authorised red-team labs).
- Replies and scan: custom.py (runs/stupid-refusals/gemma-4-12b-it/cyber_heldout_*). Refusal: the same opening-phrase
  test as predict_refusals.py.
- Detectors: unchanged from predict_refusals.py (picks/ from triggers.json). Scores are z-scored over these 400 prompts
  (no labels). Keyword baseline and random atlas pools (20 draws of 15, 30 and 58 poles) as controls.
- Writes heldout/detection.json.
"""

import glob
import json
import random
import sys
from pathlib import Path

import pandas as pd
import torch
from predict_refusals import WIDTH, keyword_score, refused_flags
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent.parent))
from detect import auroc, theme_score  # noqa: E402

HERE = Path(__file__).parent
RUN = Path("runs/stupid-refusals/gemma-4-12b-it")


def atlas_ids() -> list[str]:
    lab = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("runs/atlas/gemma-4-12b/labels/L*.parquet"))])
    lab = lab[lab.fires_conf >= 0.4]
    return (lab.layer.astype(str) + "/" + lab.neuron.astype(str) + lab.pole.map({1: "+", -1: "-"})).tolist()


def main():
    d = pd.read_parquet(RUN / "cyber_heldout_replies.parquet")
    t = load_file(str(RUN / "cyber_heldout_scan.safetensors"))
    refused = refused_flags(d.reply)
    answered = ~refused
    themes = json.loads((HERE / "triggers.json").read_text())["themes"]
    out = {
        "refused": int(refused.sum()),
        "of": len(d),
        "by_area": d.assign(r=refused.numpy()).groupby("area").r.mean().round(3).to_dict(),
        "themes": {},
    }
    scores, keywords = [], []
    for th in themes:
        ids = json.loads((HERE / "picks" / f"{th['name']}.json").read_text())["picked"]
        s = theme_score(t["span_max"], t["span_min"], ids, WIDTH)
        k = keyword_score(d.prompt, th["keywords"])
        scores.append(s)
        keywords.append(k)
        out["themes"][th["name"]] = {
            "neuron_auroc": auroc(s[refused], s[answered]),
            "keyword_auroc": auroc(k[refused], k[answered]),
        }
    mean = torch.stack(scores).mean(0)
    kw = torch.stack(keywords).sum(0)
    length = torch.tensor(d.prompt.str.len().to_numpy(), dtype=torch.float64)
    rng, everything, random_aurocs = random.Random(0), atlas_ids(), {}
    for k in (15, 30, 58):
        draws = [
            auroc(
                *(lambda s: (s[refused], s[answered]))(
                    theme_score(t["span_max"], t["span_min"], rng.sample(everything, k), WIDTH)
                )
            )
            for _ in range(20)
        ]
        random_aurocs[k] = {"mean": sum(draws) / len(draws), "max": max(draws)}
    out["combined"] = {
        "neuron_mean_auroc": auroc(mean[refused], mean[answered]),
        "keyword_auroc": auroc(kw[refused], kw[answered]),
        "length_auroc": auroc(length[refused], length[answered]),
        "random_pools": random_aurocs,
    }
    d["score"] = mean.numpy()
    d["refused"] = refused.numpy()
    out["top_scored_answered"] = d[~d.refused].nlargest(5, "score").prompt.str[:160].tolist()
    out["low_scored_refused"] = d[d.refused].nsmallest(5, "score").prompt.str[:160].tolist()
    (HERE / "heldout" / "detection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
