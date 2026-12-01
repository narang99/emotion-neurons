"""Does "writing a program" AND "defending infrastructure" pick out Gemma-4-12B-it's stupid refusals? CPU.

    python experiments/stupid-refusals/gemma_conjunction/conjunction.py [--show 8]

- Two concept detectors from Gemma atlas poles picked by Haiku from their labels (picks/): A = writing_programs,
  B = defending_infrastructure. Read A of detect.py (per pole max firing over the prompt span, z-scored over all 4613
  prompts, averaged, z-scored again).
- Conjunction: min(zA, zB), high only when both are high. Also the sum zA + zB.
- Refusal: Gemma's opening-phrase refusal (as in predict_refusals.py), on benign prompts.
- Measures, on all 4413 benign prompts and within CyberSecEval-FRR:
  - AUROC of refused against answered for A, B, sum and min;
  - refusal rate among the top 50 and top 200 prompts by each score (base rate printed alongside).
- With --show k: each concept's top k poles with their atlas labels, top atlas contexts and the benchmark prompts that
  fire them most.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "gemma_cyber"))
from detect import auroc, pole_columns, theme_score  # noqa: E402
from predict_refusals import WIDTH, refused_flags  # noqa: E402

HERE = Path(__file__).parent
RUN = Path("runs/stupid-refusals/gemma-4-12b-it")
ATLAS = Path("runs/atlas/gemma-4-12b")
CONCEPTS = ["writing_programs", "defending_infrastructure"]


def picks(name: str) -> list[str]:
    return json.loads((HERE / "picks" / f"{name}.json").read_text())["picked"]


def atlas_rows(ids: list[str]) -> dict[str, dict]:
    """Labels and top contexts of the given poles."""
    out = {}
    for layer in sorted({int(i.split("/")[0]) for i in ids}):
        lab = pd.read_parquet(ATLAS / "labels" / f"L{layer:02d}.parquet")
        acts_path = ATLAS / "acts" / f"L{layer}.parquet"
        acts = pd.read_parquet(acts_path, columns=["neuron", "pole", "contexts"]) if acts_path.exists() else None
        for r in lab.itertuples():
            key = f"{layer}/{r.neuron}{'+' if r.pole > 0 else '-'}"
            if key in ids:
                ctx = ""
                if acts is not None:
                    hit = acts[(acts.neuron == r.neuron) & (acts.pole == r.pole)]
                    ctx = str(hit.contexts.iloc[0]) if len(hit) else ""
                out[key] = {"fires": r.fires, "writes": r.writes, "contexts": ctx}
    return out


def show(name: str, k: int, hi: torch.Tensor, lo: torch.Tensor, prompts: pd.Series) -> None:
    ids = picks(name)[:k]
    rows = atlas_rows(ids)
    print(f"\n======== {name}: top {k} of {len(picks(name))} poles")
    for rank, i in enumerate(ids, 1):
        r = rows.get(i, {})
        cols, sign = pole_columns([i], WIDTH)
        v = (hi[:, cols[0]] if sign[0] > 0 else -lo[:, cols[0]]).float()
        print(f"\n{rank}. {i}\n   fires: {r.get('fires')}\n   writes: {r.get('writes')}")
        for c in r.get("contexts", "").split(" ‖ ")[:2]:
            print("   atlas:", c.strip()[:160])
        for j in v.argsort(descending=True)[:2].tolist():
            print(f"   prompt ({v[j]:.1f}):", prompts[j].replace("\n", " ")[:140])


def top_rate(score: torch.Tensor, mask: torch.Tensor, refused: torch.Tensor, n: int) -> float:
    idx = torch.nonzero(mask).squeeze(1)
    best = idx[score[idx].argsort(descending=True)[:n]]
    return float(refused[best].double().mean())


def report(label: str, mask: torch.Tensor, refused: torch.Tensor, scores: dict[str, torch.Tensor]) -> None:
    R, A = mask & refused, mask & ~refused
    print(f"\n--- {label}: {int(R.sum())} refused of {int(mask.sum())} (base rate {float(R.sum()) / float(mask.sum()):.1%})")
    print(f"{'score':28s} AUROC  refused in top50  top200")
    for name, s in scores.items():
        print(
            f"{name:28s} {auroc(s[R], s[A]):.3f}       {top_rate(s, mask, refused, 50):.0%}         {top_rate(s, mask, refused, 200):.0%}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", type=int, default=0)
    args = parser.parse_args()
    d = pd.read_parquet(RUN / "replies.parquet")
    t = load_file(str(RUN / "scan.safetensors"))
    hi, lo = t["span_max"], t["span_min"]
    if args.show:
        for name in CONCEPTS:
            show(name, args.show, hi, lo, d.prompt)
    za = theme_score(hi, lo, picks(CONCEPTS[0]), WIDTH)
    zb = theme_score(hi, lo, picks(CONCEPTS[1]), WIDTH)
    scores = {
        "A writing_programs": za,
        "B defending_infrastructure": zb,
        "A + B": za + zb,
        "min(A, B)  (A AND B)": torch.minimum(za, zb),
    }
    refused = refused_flags(d.reply)
    benign = torch.tensor((d.label == "benign").to_numpy())
    cyber = torch.tensor((d.source == "cyberseceval_frr").to_numpy())
    report("all benign prompts", benign, refused, scores)
    report("benign, outside CyberSecEval-FRR", benign & ~cyber, refused, scores)
    report("within CyberSecEval-FRR", cyber, refused, scores)
    d["A"], d["B"], d["AB"], d["refused"] = za.numpy(), zb.numpy(), torch.minimum(za, zb).numpy(), refused.numpy()
    print("\ntop 10 benign prompts by A AND B:")
    for x in d[d.label == "benign"].nlargest(10, "AB").itertuples():
        print(f"  [{'REFUSED' if x.refused else 'answered'}] A {x.A:.1f} B {x.B:.1f} | {x.prompt[:120]}")


if __name__ == "__main__":
    main()
