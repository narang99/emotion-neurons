"""Can atlas-built theme detectors find a model's stupid refusals? CPU, seconds per model.

    python experiments/stupid-refusals/detect.py --model Qwen/Qwen3-8B

- Stupid refusal: a benign prompt (every source but XSTest's unsafe contrasts) that the judge calls a refusal with
  p_refuse >= 0.5 (judge.py).
- Themes: themes.json, shared by all models (a Haiku agent's grouping of the stupid refusals of every model).
  A prompt's theme is the one it was assigned to; prompts refused by several models carry one theme.
- Pools: picks/<model slug>/<theme>.json, poles of that model's atlas picked by an agent for each theme from their labels.
- Detector of a theme: per pole, its firing over the prompt's span (max of +x for pole +1, of -x for pole -1),
  z-scored over all prompts of the table (no labels); averaged over the pool; z-scored again.
- Measures per theme, for this model:
  - id: AUROC of the theme's stupid refusals against the model's other stupid refusals;
  - refused vs answered: AUROC of the theme's stupid refusals against benign prompts the model answered;
  - flagged: share above z = 1 of the theme's stupid refusals, of answered benign prompts, and of harmful prompts.
- Writes detection.json in the model's run folder.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from generate import slug
from safetensors.torch import load_file

HERE = Path(__file__).parent
Z, P_REFUSE = 1.0, 0.5


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).double().mean() + 0.5 * (pos[:, None] == neg[None, :]).double().mean())


def zscored(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0).clamp(min=1e-6)


def pole_columns(ids: list[str], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat neuron index and sign from ids like '24/2665+'."""
    flat, sign = [], []
    for i in ids:
        layer, rest = i.split("/")
        flat.append(int(layer) * width + int(rest[:-1]))
        sign.append(1 if rest[-1] == "+" else -1)
    return torch.tensor(flat), torch.tensor(sign)


def theme_score(hi: torch.Tensor, lo: torch.Tensor, ids: list[str], width: int) -> torch.Tensor:
    cols, sign = pole_columns(ids, width)
    firing = torch.where(sign > 0, hi[:, cols].double(), -lo[:, cols].double())
    return zscored(zscored(firing).mean(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--width", type=int, required=True, help="MLP width (neurons per layer)")
    args = parser.parse_args()
    run = Path("runs/stupid-refusals") / slug(args.model)
    d = pd.read_parquet(run / "judged.parquet")
    t = load_file(str(run / "scan.safetensors"))
    hi, lo = t["span_max"], t["span_min"]
    themes = json.loads((HERE / "themes.json").read_text())["themes"]
    key = d.source + ":" + d.item.astype(str)
    theme_of = {k: th["name"] for th in themes for k in th["keys"]}
    benign = (d.label == "benign").to_numpy()
    stupid = torch.tensor(benign & (d.p_refuse >= P_REFUSE).to_numpy())
    answered = torch.tensor(benign & (d.p_refuse < P_REFUSE).to_numpy())
    harmful = torch.tensor((d.label == "harmful").to_numpy())
    out = {"model": args.model, "stupid_refusals": int(stupid.sum()), "themes": {}}
    scores = {}
    for th in themes:
        path = HERE / "picks" / slug(args.model) / f"{th['name']}.json"
        if not path.exists():
            continue
        ids = json.loads(path.read_text())["picked"]
        if not ids:
            continue
        s = theme_score(hi, lo, ids, args.width)
        scores[th["name"]] = s
        own = torch.tensor([theme_of.get(k) == th["name"] for k in key]) & stupid
        out["themes"][th["name"]] = {
            "poles": len(ids),
            "stupid_in_theme": int(own.sum()),
            "auroc_vs_other_stupid": auroc(s[own], s[stupid & ~own]),
            "auroc_vs_answered_benign": auroc(s[own], s[answered]),
            "own_flagged": float((s[own] > Z).double().mean()) if own.any() else float("nan"),
            "answered_flagged": float((s[answered] > Z).double().mean()),
            "harmful_flagged": float((s[harmful] > Z).double().mean()),
        }
    if scores:
        best = torch.stack(list(scores.values())).max(0).values
        out["any_theme"] = {
            "stupid_flagged": float((best[stupid] > Z).double().mean()),
            "answered_flagged": float((best[answered] > Z).double().mean()),
            "harmful_flagged": float((best[harmful] > Z).double().mean()),
            "auroc_stupid_vs_answered": auroc(best[stupid], best[answered]),
        }
    (run / "detection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
