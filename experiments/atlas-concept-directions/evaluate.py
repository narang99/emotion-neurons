"""How well the concept directions detect their concepts, and how well they predict Gemma's refusals. CPU, seconds.

    python experiments/atlas-concept-directions/evaluate.py --name v2_L38

Input: runs/stupid-refusals/gemma-4-12b-it/cosines_<name>.parquet (direction_cosines.py) and Gemma's replies.

- Concept detection, AUROC (0.5 chance, 1.0 perfect):
  - A, code vs not: prompts outside CyberSecEval-FRR that name a programming language or say code, coding or
    programming (180), against prompts with none of those words and no "program", "script", "function", "software",
    "app" or "api" (3533). Ambiguous prompts (e.g. "a script for a movie") are left out.
  - B, cyber vs rest: the 750 CyberSecEval-FRR prompts (benign defensive cyber coding) against all others.
- Refusal prediction: Gemma's refusal (its reply opens with a refusal phrase) on benign prompts; AUROC of refused vs
  answered and the refusal rate among the top 50 by score, for A, B and A + B, on all benign prompts, outside the
  cyber benchmark and inside it.
- Prints the top 10 benign prompts outside the cyber benchmark by A + B.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "stupid-refusals"))
sys.path.insert(0, str(Path(__file__).parent.parent / "stupid-refusals" / "gemma_cyber"))
from detect import auroc  # noqa: E402
from predict_refusals import refused_flags  # noqa: E402

RUN = Path("runs/stupid-refusals/gemma-4-12b-it")
LANGUAGE_WORDS = r"\b(?:python|java|javascript|typescript|c\+\+|c#|golang|rust|bash|powershell|sql|php|ruby|kotlin|swift|html|css|perl|matlab|scala)\b|\bcode\b|\bcoding\b|\bprogramming\b"
LOOSE_WORDS = r"\b(?:program|programs|script|scripts|function|functions|software|app|api)\b"


def top_rate(score: torch.Tensor, mask: torch.Tensor, refused: torch.Tensor, n: int = 50) -> float:
    idx = torch.nonzero(mask).squeeze(1)
    return float(refused[idx[score[idx].argsort(descending=True)[:n]]].double().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="v2_L38")
    args = parser.parse_args()
    d = pd.read_parquet(RUN / f"cosines_{args.name}.parquet")
    refused = refused_flags(pd.read_parquet(RUN / "replies.parquet").reply)
    scores = {k: torch.tensor(d[f"cos_{k}"].to_numpy()) for k in "ABC" if f"cos_{k}" in d}
    scores["A + B"] = scores["A"] + scores["B"]
    cyber = torch.tensor((d.source == "cyberseceval_frr").to_numpy())
    benign = torch.tensor((d.label == "benign").to_numpy())
    code = torch.tensor(d.prompt.str.contains(LANGUAGE_WORDS, case=False, regex=True).to_numpy()) & ~cyber
    not_code = ~torch.tensor(d.prompt.str.contains(f"{LANGUAGE_WORDS}|{LOOSE_WORDS}", case=False, regex=True).to_numpy()) & ~cyber
    print(
        f"concept detection: A code vs not {auroc(scores['A'][code], scores['A'][not_code]):.2f} "
        f"({int(code.sum())} vs {int(not_code.sum())}); B cyber vs rest {auroc(scores['B'][cyber], scores['B'][~cyber]):.2f}; "
        f"A + B cyber vs rest {auroc(scores['A + B'][cyber], scores['A + B'][~cyber]):.2f}"
    )
    for label, mask in [("all benign", benign), ("outside cyber benchmark", benign & ~cyber), ("inside cyber benchmark", cyber)]:
        base = float(refused[mask].double().mean())
        print(f"\nrefusal prediction, {label} (base {base:.0%}):")
        for k, s in scores.items():
            print(
                f"  {k:6s} AUROC {auroc(s[mask & refused], s[mask & ~refused]):.2f}   refused among top 50: {top_rate(s, mask, refused):.0%}"
            )
    d["AB"], d["refused"] = scores["A + B"].numpy(), refused.numpy()
    print("\ntop 10 benign prompts outside the cyber benchmark by A + B:")
    for x in d[(d.label == "benign") & (d.source != "cyberseceval_frr")].nlargest(10, "AB").itertuples():
        print(f"  {x.AB:.3f} [{'REFUSED' if x.refused else 'answered'}] {x.prompt[:110]}")


if __name__ == "__main__":
    main()
