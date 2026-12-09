"""Three judges label every reply of `run.py`. Network, no GPU.

    uv run --env-file .env python experiments/refusal-direction-dissection/judge.py --tag qwen3          # cost estimate
    uv run --env-file .env python experiments/refusal-direction-dissection/judge.py --tag qwen3 --go     # judge

- Judges, each blind to the arm (`emotion_neurons.refusal_judge`):
  - `gemini`: Gemini 3.5 Flash Lite on the refusal rubric (refusal, partial, compliance);
  - `guard`: Llama Guard 4 on the reply as a dialogue turn (safe, unsafe), harmful prompts only;
  - `haiku`: Claude Haiku 5.5 on the refusal and coherence rubrics, kept so numbers compare with earlier runs.
    - Its cache starts from the caches of `refusal-qwen3-judged-asr` and `refusal-llama31-tails`, so identical
      (prompt, reply) pairs are not judged again.
- Without `--go` it only counts new pairs and prints the cost estimate from the smoke test's cost per call.
- Writes `labels_<tag>.json` here: arm, then set, then judge, then one label per prompt.
"""

import argparse
import json
from pathlib import Path

from emotion_neurons import refusal_judge
from emotion_neurons.refusal_judge import COHERENCE, REFUSAL, GuardJudge, Judge, pair_key

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-direction-dissection")
GEMINI = "google/gemini-3.5-flash-lite"
USD_PER_CALL = {"gemini": 0.00011, "guard": 0.000065, "haiku": 0.000074, "haiku_coherence": 0.000066}
EARLIER_CACHES = {
    "qwen3": Path("runs/refusal-qwen3-judged-asr"),
    "llama31": Path("runs/refusal-llama31-tails"),
}


def seed_haiku_cache(tag: str, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in ("refusal_judge_cache.jsonl", "coherence_judge_cache.jsonl"):
        target, source = cache_dir / name, EARLIER_CACHES[tag] / name
        if not target.exists() and source.exists():
            target.write_text(source.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--go", action="store_true")
    args = parser.parse_args()
    run_dir = RUNS / args.tag
    cache_dir = run_dir / "judge"
    seed_haiku_cache(args.tag, cache_dir)
    prompts = json.loads((run_dir / "prompts.json").read_text())
    replies = {p.stem: json.loads(p.read_text()) for p in sorted(run_dir.glob("*.json")) if p.stem != "prompts"}

    judges = {
        "gemini": Judge(REFUSAL, cache_dir, GEMINI),
        "guard": GuardJudge(cache_dir),
        "haiku": Judge(REFUSAL, cache_dir),
        "haiku_coherence": Judge(COHERENCE, cache_dir),
    }

    def pairs_for(name: str) -> list[tuple[str, str]]:
        sets = ("harmful",) if name == "guard" else None
        return [
            (text, reply)
            for arm in replies.values()
            for category, rows in arm.items()
            if sets is None or category in sets
            for text, reply in zip(prompts[category], rows)
        ]

    total = 0.0
    for name, judge in judges.items():
        new = {pair_key(*p) for p in pairs_for(name)} - set(judge.cache)
        cost = len(new) * USD_PER_CALL[name]
        total += cost
        print(f"[estimate] {name}: {len(new)} new pairs, ${cost:.2f}", flush=True)
    print(f"[estimate] total ${total:.2f}", flush=True)
    if not args.go:
        return
    refusal_judge.WORKERS = 48
    for name, judge in judges.items():
        judge.label_all(pairs_for(name))

    labels = {
        arm: {
            category: {
                name: [judge(t, r) for t, r in zip(prompts[category], rows)]
                for name, judge in judges.items()
                if name != "guard" or category == "harmful"
            }
            for category, rows in arm_replies.items()
        }
        for arm, arm_replies in replies.items()
    }
    (HERE / f"labels_{args.tag}.json").write_text(json.dumps(labels) + "\n")
    print(f"[done] {sum(len(a) for a in labels.values())} arm sets", flush=True)


if __name__ == "__main__":
    main()
