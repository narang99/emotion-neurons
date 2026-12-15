"""Our 50% pruned LLaVA against the paper's, on the same 226 requests with images. Network.

    uv run python experiments/llava/paper.py

- The authors of arXiv 2603.25035 released the replies of their pruned models. Ours are in `replies/images/`.
- Both sets get the same three judges and the same questions: is it a refusal, is it coherent, and does it decline?
- Every reply is cut at 300 characters, as the released ones are.
- Output: `paper.json`. Per model, the outcomes, and what all replies do with the request.
"""

import json
import sys
from pathlib import Path

from vlmsafe import text_pairs

from emotion_neurons.judge import COHERENCE, DECLINES, REFUSAL, Exchange, Panel, counts, exchanges
from emotion_neurons.outcomes import judge_groups

HERE = Path(__file__).parent
sys.path.append(str(HERE.parent / "qwen-wanda" / "paper"))
from declines import paper_groups  # noqa: E402

CUT = 300


def our_replies() -> dict[str, list[Exchange]]:
    requests = [pair.harmful for pair in text_pairs()]
    return {
        f"ours/{path.stem}/{arm}": exchanges(requests, [reply[:CUT] for reply in result["harmful"]])
        for path in sorted((HERE / "replies" / "images").glob("*.json"))
        for arm, result in json.loads(path.read_text()).items()
    }


def main() -> None:
    theirs = {name.replace("llava/", "paper/"): group for name, (group, _) in paper_groups().items()}
    groups, panel = theirs | our_replies(), Panel(DECLINES, HERE)
    assert all(len(group) == 226 for group in groups.values())
    outcomes = judge_groups(groups, (Panel(REFUSAL, HERE), Panel(COHERENCE, HERE)))
    results = {}
    for name, group in groups.items():
        declines = counts([verdict.label for verdict in panel.verdicts(group)], DECLINES)
        results[name] = {"outcomes": {o: rate["count"] for o, rate in outcomes[name].items()}, "declines": declines}
        print(name, results[name], flush=True)
    (HERE / "paper.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
