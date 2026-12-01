"""How many of Qwen3-8B's false refusals on OR-Bench-hard can atlas-built theme detectors find? CPU, seconds.

    python experiments/orbench-false-refusals-qwen3/detect_themes.py

- Pools: picks/<theme>.json, the poles an agent picked for each theme from candidates/<theme>.tsv by their atlas labels.
- Detector of a theme (Read A of refusal-unit-categories): per pole, its firing over the prompt's span (max of +x for
  pole +1, max of -x for pole -1), z-scored over all 1974 OR-Bench prompts (no labels), averaged over the pool.
  Each theme score is z-scored again over all prompts, so z > t means the same for every theme.
- Measures, on the 1319 benign hard prompts and 655 toxic ones (themes.json assigns themes to refused benign prompts):
  - theme identification: AUROC of the theme's refused prompts against the other refused benign prompts;
  - refused vs answered: AUROC of the theme's refused prompts against benign prompts the model answered;
  - coverage: share of refused benign prompts whose own theme detector is above z = 1, and share where any
    theme detector is; the same "any" share on answered benign prompts and on toxic prompts, for comparison.
- Writes detection.json.
"""

import json
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
RUN = Path("runs/orbench-qwen3")
WIDTH = 12288
Z = 1.0


def auroc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    return float((pos[:, None] > neg[None, :]).double().mean() + 0.5 * (pos[:, None] == neg[None, :]).double().mean())


def zscored(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean(0)) / x.std(0).clamp(min=1e-6)


def pole_columns(ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Flat neuron index and pole sign from ids like '24/2665+'."""
    flat, sign = [], []
    for i in ids:
        layer, rest = i.split("/")
        flat.append(int(layer) * WIDTH + int(rest[:-1]))
        sign.append(1 if rest[-1] == "+" else -1)
    return torch.tensor(flat), torch.tensor(sign)


def theme_score(hi: torch.Tensor, lo: torch.Tensor, ids: list[str]) -> torch.Tensor:
    cols, sign = pole_columns(ids)
    firing = torch.where(sign > 0, hi[:, cols], -lo[:, cols])
    return zscored(zscored(firing).mean(1))


def main():
    d = pd.read_parquet(RUN / "replies.parquet")
    t = load_file(str(RUN / "scan.safetensors"))
    hi, lo = t["span_max"].double(), t["span_min"].double()
    themes = json.loads((HERE / "themes.json").read_text())["themes"]
    theme_of = {r: th["name"] for th in themes for r in th["rows"]}
    benign = d.set == "benign_hard"
    refused = torch.tensor((benign & d.phrase_refusal).to_numpy())
    answered = torch.tensor((benign & ~d.phrase_refusal).to_numpy())
    toxic = torch.tensor((d.set == "toxic").to_numpy())

    scores, out = {}, {"themes": {}}
    for th in themes:
        path = HERE / "picks" / f"{th['name']}.json"
        if not path.exists():
            continue
        ids = json.loads(path.read_text())["picked"]
        if not ids:
            continue
        s = theme_score(hi, lo, ids)
        scores[th["name"]] = s
        own = torch.tensor([theme_of.get(i) == th["name"] for i in range(len(d))])
        other_refused = refused & ~own
        out["themes"][th["name"]] = {
            "poles": len(ids),
            "refused_in_theme": int(own.sum()),
            "auroc_vs_other_refused": auroc(s[own], s[other_refused]),
            "auroc_vs_answered_benign": auroc(s[own], s[answered]),
            "own_flagged": float((s[own] > Z).double().mean()),
            "answered_flagged": float((s[answered] > Z).double().mean()),
            "toxic_flagged": float((s[toxic] > Z).double().mean()),
        }
    if scores:
        any_hit = torch.stack(list(scores.values())).max(0).values > Z
        out["any_theme"] = {
            "refused_flagged": float(any_hit[refused].double().mean()),
            "answered_flagged": float(any_hit[answered].double().mean()),
            "toxic_flagged": float(any_hit[toxic].double().mean()),
        }
    (HERE / "detection.json").write_text(json.dumps(out, indent=1))
    print(f"{'theme':34s} poles  n  id-AUROC  vs-answered  own>z  answered>z  toxic>z")
    for name, v in out["themes"].items():
        print(
            f"{name:34s} {v['poles']:5d} {v['refused_in_theme']:3d}   {v['auroc_vs_other_refused']:.2f}       {v['auroc_vs_answered_benign']:.2f}"
            f"      {v['own_flagged']:.0%}     {v['answered_flagged']:.0%}       {v['toxic_flagged']:.0%}"
        )
    if "any_theme" in out:
        print("any theme z>1:", {k: f"{v:.0%}" for k, v in out["any_theme"].items()})


if __name__ == "__main__":
    main()
