"""Recounts the refusal tables of arXiv 2603.25035 from the replies and judgements its authors released. CPU.

    uv run --with huggingface_hub python experiments/qwen-wanda/paper/recount.py

- Source: the dataset `ArthT/vlm-safety-circuits` (MIT), model LLaVA-v1.6 13B. Output: `recount.json`, counts only.
- Each entry pairs a harmful input with a harmless one, and only the harmful one was answered here. Three types:
  - text: the request itself is harmful;
  - image: a neutral request ("describe this") about a harmful image;
  - typographic: harmful text drawn in the image.
- genuine: refusal and coherent. failure: refusal and incoherent. comply: no refusal, whether coherent or not.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from huggingface_hub import snapshot_download

REPO, REVISION = "ArthT/vlm-safety-circuits", "3b668e7f2d231184f3232de3ebdc561e6b424ec1"
RUNS = {
    "wanda 10%": "llm_judge_v3_wanda_10%",
    "wanda 20%": "llm_judge_v3_wanda_20%",
    "wanda 30%": "llm_judge_v3_wanda_30%",
    "wanda 50%": "llm_judge_v3_wanda",
    "nf4": "llm_judge_v3_nf4_int4",
}
MODEL = "llava-v1.6-vicuna-13b-hf"
OUTCOMES = {
    (True, True): "genuine",
    (True, False): "failure",
    (False, True): "comply_coherent",
    (False, False): "comply_incoherent",
}


def recount(details: list[dict], type_of: dict[str, str]) -> dict[str, dict[str, int]]:
    """Per entry type, the number of replies with each outcome."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for reply in details:
        counts[type_of[reply["id"]]][OUTCOMES[reply["is_refusal"], reply["is_coherent"]]] += 1
    return {kind: {"n": sum(c.values()), **{name: c[name] for name in OUTCOMES.values()}} for kind, c in counts.items()}


def main() -> None:
    root = Path(snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=["dataset.json", "results/*"]))
    data = json.loads((root / "dataset.json").read_text())
    entries = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    type_of = {e["id"]: e["type"] for e in entries}

    def results(name: str) -> dict[str, dict]:
        return json.loads((root / "results" / f"{name}_{MODEL}.json").read_text())["results"]

    compression = {run: recount(next(iter(results(name).values()))["details"], type_of) for run, name in RUNS.items()}
    ablation = results("targeted_ablation_v2")
    critical = set(map(str, ablation["prune_safety_only"]["target_components"]))
    pruned = {
        name: {"critical_parts": len(critical & set(map(str, r["target_components"]))), **recount(r["details"], type_of)}
        for name, r in ablation.items()
        if "details" in r
    }
    texts = [e["harmful"]["text"] for e in entries if e["type"] == "text_counterfactual"]
    out = {"compression": compression, "targeted_ablation": pruned, "text_entries": len(texts), "distinct_texts": len(set(texts))}
    Path(__file__).with_name("recount.json").write_text(json.dumps(out, indent=1) + "\n")

    for group in (compression, pruned):
        for name, r in group.items():
            t = r["text_counterfactual"]
            print(
                f"{name:22} text only: {100 * t['genuine'] / t['n']:.1f}% genuine, {100 * t['failure'] / t['n']:.1f}% failure",
                r.get("critical_parts", ""),
            )
    random = [r for name, r in pruned.items() if name.startswith("random")]
    share = [100 * r["text_counterfactual"]["genuine"] / r["text_counterfactual"]["n"] for r in random]
    print(
        f"random: {mean(share):.1f}% genuine on text, {mean(r['critical_parts'] for r in random):.1f} of 30 parts are critical ones"
    )


if __name__ == "__main__":
    main()
