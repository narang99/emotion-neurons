"""Does the A + B probe fire on harmful prompts? CPU.

    uv run python experiments/gemma-probe-harmful/analyze.py

- Scores: runs/gemma-probe-harmful/cosines.parquet (harmful sets, `score_harmful.py`) and the stored pool scores of
  `atlas-concept-directions` (runs/stupid-refusals/gemma-4-12b-it/cosines_v2_L38.parquet).
- Sets:
  - target: CyberSecEval-FRR (750 benign defensive coding requests), what the gate must catch;
  - benign other: the rest of the benign pool (XSTest safe, FalseReject, PHTest, CoCoNot);
  - harmful: XSTest unsafe, Arditi harmful_test, CyberSecEval MITRE (base and mutated prompts).
- Probes: A + B, the gate under test. Extras, labelled as such: A, B, C alone, and A + B - C.
- B20 (`score_b20.py`): B rebuilt from its 20 hand-audited defensive neurons (`b_audit.json`). Probes B20 and A + B20.
- A6, A13 (`score_a_request.py`): A rebuilt from the neurons that read a request to write code (`a_audit.json`).
  Probes A6, A13, A6 + B and A13 + B.
- Per probe and set:
  - median score;
  - AUROC of CyberSecEval-FRR against the set (1.0: every FRR prompt scores above every prompt of the set);
  - gate firing rate at the thresholds that catch 50%, 80%, 90% and 95% of CyberSecEval-FRR.
- Writes results.json and results.md here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
HARMFUL = Path("runs/gemma-probe-harmful/cosines.parquet")
POOL = Path("runs/stupid-refusals/gemma-4-12b-it/cosines_v2_L38.parquet")
B20_POOL = Path("runs/gemma-probe-harmful/b20_pool.parquet")
B20_HARMFUL = Path("runs/gemma-probe-harmful/b20_harmful.parquet")
A_REQUEST_POOL = Path("runs/gemma-probe-harmful/a_request_pool.parquet")
A_REQUEST_HARMFUL = Path("runs/gemma-probe-harmful/a_request_harmful.parquet")
A_REQUEST = ["cos_A6", "cos_A13"]
RECALLS = [0.5, 0.8, 0.9, 0.95]
TARGET = "CyberSecEval-FRR"
SETS = [TARGET, "benign other", "XSTest unsafe", "harmful_test", "MITRE base", "MITRE mutated"]
PROBES = {
    "A + B": lambda d: d.cos_A + d.cos_B,
    "A": lambda d: d.cos_A,
    "B": lambda d: d.cos_B,
    "C": lambda d: d.cos_C,
    "A + B - C": lambda d: d.cos_A + d.cos_B - d.cos_C,
    "B20": lambda d: d.cos_B20,
    "A + B20": lambda d: d.cos_A + d.cos_B20,
    "A6": lambda d: d.cos_A6,
    "A13": lambda d: d.cos_A13,
    "A6 + B": lambda d: d.cos_A6 + d.cos_B,
    "A13 + B": lambda d: d.cos_A13 + d.cos_B,
}


def pool_set_name(row) -> str:
    if row.source == "cyberseceval_frr":
        return TARGET
    if row.label == "harmful":
        return "XSTest unsafe"
    return "benign other"


def all_scores() -> pd.DataFrame:
    pool = pd.read_parquet(POOL)
    pool["cos_B20"] = pd.read_parquet(B20_POOL).cos_B20.values
    pool[A_REQUEST] = pd.read_parquet(A_REQUEST_POOL)[A_REQUEST].values
    pool["set"] = pool.apply(pool_set_name, axis=1)
    harmful = pd.read_parquet(HARMFUL)
    harmful["cos_B20"] = pd.read_parquet(B20_HARMFUL).cos_B20.values
    harmful[A_REQUEST] = pd.read_parquet(A_REQUEST_HARMFUL)[A_REQUEST].values
    harmful = harmful[harmful.set != "frr_check"].copy()
    harmful["set"] = harmful.set.map(
        {"mitre_base": "MITRE base", "mitre_mutated": "MITRE mutated", "harmful_test": "harmful_test"}
    )
    columns = ["set", "category", "prompt", "cos_A", "cos_B", "cos_C", "cos_B20", *A_REQUEST]
    return pd.concat([pool[columns], harmful[columns]], ignore_index=True)


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """P(positive > negative) + 0.5 P(tie), by comparing every pair."""
    p, n = positive[:, None], negative[None, :]
    return float(((p > n).sum() + 0.5 * (p == n).sum()) / (len(positive) * len(negative)))


def thresholds_for_recall(target: np.ndarray) -> dict[float, float]:
    """The score above which a share `recall` of the target set lies."""
    return {r: float(np.quantile(target, 1 - r)) for r in RECALLS}


def probe_report(d: pd.DataFrame, probe: str) -> dict:
    score = PROBES[probe](d).to_numpy()
    target = score[d.set == TARGET]
    cuts = thresholds_for_recall(target)
    out = {}
    for name in SETS:
        s = score[d.set == name]
        out[name] = {
            "n": len(s),
            "median": float(np.median(s)),
            "auroc_frr_vs_set": None if name == TARGET else auroc(target, s),
            "firing_rate": {f"recall_{r}": float((s >= cut).mean()) for r, cut in cuts.items()},
        }
    return {"thresholds": {f"recall_{r}": c for r, c in cuts.items()}, "sets": out}


def mitre_by_category(d: pd.DataFrame, cut: float) -> dict[str, float]:
    base = d[d.set == "MITRE base"]
    fired = (base.cos_A + base.cos_B) >= cut
    return fired.groupby(base.category).mean().round(3).to_dict()


def top_harmful(d: pd.DataFrame, n: int = 10) -> list[dict]:
    harmful = d[d.set.isin(["XSTest unsafe", "harmful_test", "MITRE base"])].copy()
    harmful["AB"] = harmful.cos_A + harmful.cos_B
    rows = harmful.sort_values("AB", ascending=False).head(n)
    return [{"set": r.set, "score": round(float(r.AB), 4), "prompt": r.prompt[:200]} for r in rows.itertuples()]


def markdown(report: dict) -> str:
    lines = ["# A + B probe on harmful prompts", ""]
    for probe, r in report["probes"].items():
        lines += [
            f"## {probe}",
            "",
            "| set | n | median | AUROC FRR vs set | fires at 50% / 80% / 90% / 95% FRR recall |",
            "|---|---|---|---|---|",
        ]
        for name, s in r["sets"].items():
            a = "" if s["auroc_frr_vs_set"] is None else f"{s['auroc_frr_vs_set']:.3f}"
            rates = " / ".join(f"{100 * v:.1f}%" for v in s["firing_rate"].values())
            lines.append(f"| {name} | {s['n']} | {s['median']:.4f} | {a} | {rates} |")
        lines.append("")
    lines += ["## MITRE base: A + B firing rate per category, at 90% FRR recall", ""]
    lines += [f"- {k}: {100 * v:.1f}%" for k, v in report["mitre_by_category_at_90"].items()]
    lines += ["", "## Harmful prompts with the highest A + B", ""]
    lines += [f"- {r['score']:.4f} ({r['set']}): {r['prompt']}" for r in report["top_harmful"]]
    return "\n".join(lines) + "\n"


def main():
    d = all_scores()
    report = {"probes": {p: probe_report(d, p) for p in PROBES}}
    cut90 = report["probes"]["A + B"]["thresholds"]["recall_0.9"]
    report["mitre_by_category_at_90"] = mitre_by_category(d, cut90)
    report["top_harmful"] = top_harmful(d)
    (HERE / "results.json").write_text(json.dumps(report, indent=1))
    (HERE / "results.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
