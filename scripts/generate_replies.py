"""Prompts with replies, as token ids, for band fits on the reply tokens. GPU for `source: model`.

    python scripts/generate_replies.py --config experiments/goodfire-learned-gsm8k-replies/replies_gsm8k_model.yaml

- See `emotion_neurons.replies`.
- Writes runs/<run_id>/replies.json (large, not committed): every prompt and reply as token ids, and the reply text.
- Writes results/<run_id>/replies_summary.json: counts, token totals, the share of correct replies, and a few replies.
"""

import json
import sys
import time

import torch

from emotion_neurons.config import RepliesRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.replies import ReplySet, task_replies

torch.set_grad_enabled(False)

SHOWN = 5


def summary(replies: ReplySet, seconds: float) -> dict:
    items = replies.items
    graded = [i.correct for i in items if i.correct is not None]
    refused = {}
    for item in items:
        if item.refused is not None:
            refused.setdefault(item.category, []).append(item.refused)
    return {
        "task": replies.task.model_dump(),
        "items": len(items),
        "prompt_tokens": sum(len(i.prompt_ids) for i in items),
        "reply_tokens": sum(len(i.reply_ids) for i in items),
        "longest_reply": max(len(i.reply_ids) for i in items),
        "correct_share": sum(graded) / len(graded) if graded else None,
        "refused_share": {c: sum(v) / len(v) for c, v in refused.items()},
        "seconds": seconds,
        "first_replies": [i.reply for i in items[:SHOWN]],
    }


def main():
    cfg = load_run_config(RepliesRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    replies = task_replies(cfg.task, model, tokenizer, adapter)
    replies.save(cfg.run_dir / "replies.json")
    out = summary(replies, time.time() - t0)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "replies_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "first_replies"}, indent=1))
    print(f"[saved] {cfg.run_dir}/replies.json")


if __name__ == "__main__":
    main()
