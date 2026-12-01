"""KL(intact || ablated) along GSM8K replies, by position in the reply. GPU.

    python scripts/reply_kl.py --config experiments/goodfire-learned-gsm8k-replies/reply_kl.yaml

- See `replies.kl_by_reply_position`. Teacher-forced on two texts per band:
  - the intact model's replies: how far the band moves the model on the text it would write intact;
  - the band's own replies (written under the band, `benchmarks.py`): the text the model reads when it is scored.
- If the KL on its own replies grows with the position, the ablated model drifts into text the fit never saw (#72).
- Writes results/<run_id>/reply_kl.json.
"""

import json
import sys
import time

import torch

from emotion_neurons.ablation import MeanAblation, load_poles
from emotion_neurons.benchmarks.gsm8k import Gsm8kBenchmark
from emotion_neurons.benchmarks.multiple_choice import encode
from emotion_neurons.config import ReplyKLRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.replies import Reply, kl_by_reply_position

torch.set_grad_enabled(False)


def test_replies(prompts: list[list[int]], path, tokenizer) -> list[Reply]:
    texts = json.loads(path.read_text())["gsm8k"]
    assert len(texts) == len(prompts), f"{path}: {len(texts)} replies for {len(prompts)} prompts"
    items = [Reply(prompt_ids=p, reply_ids=encode(tokenizer, t.rstrip()), reply=t.rstrip()) for p, t in zip(prompts, texts)]
    return [i for i in items if i.reply_ids]


def main():
    cfg = load_run_config(ReplyKLRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    bench = Gsm8kBenchmark(cfg.gsm8k)
    bench.prepare(tokenizer)
    intact = test_replies(bench.prompts, cfg.intact_replies, tokenizer)

    out = {"bin_size": cfg.bin_size, "arms": {}}
    for arm in cfg.arms:
        poles = load_poles(arm.thresholds, arm.low, arm.high, model.device, arm.replacement)
        ablation = MeanAblation(poles, "band", list(range(arm.start, model.config.num_hidden_layers)))
        texts = {"intact replies": intact, "own replies": test_replies(bench.prompts, arm.replies, tokenizer)}
        out["arms"][arm.name] = {
            text: kl_by_reply_position(
                model, adapter, ablation, replies, tokenizer.pad_token_id, cfg.batch_size, cfg.bin_size
            ).model_dump()
            for text, replies in texts.items()
        }
        for text, r in out["arms"][arm.name].items():
            print(f"[{arm.name}] {text}: " + ", ".join(f"{k:.3f}" for k in r["mean_kl"]), flush=True)

    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "reply_kl.json").write_text(json.dumps(out, indent=1))
    print(f"[total] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
