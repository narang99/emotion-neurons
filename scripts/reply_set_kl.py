"""KL(intact || ablated) at the reply tokens of reply sets, teacher-forced, per band. GPU.

    python scripts/reply_set_kl.py --config experiments/goodfire-learned-own-replies/reply_set_kl.yaml

- A reply set is a generate_replies.py run: prompts with the intact model's replies.
- Held-out sets measure how well a band keeps the model on a task's own text: refusal val replies, chat replies
  past the training rows, GSM8K test replies.
- Per band and set: the KL per reply token, and per bin of reply positions (`replies.kl_by_reply_position`).
- Writes results/<run_id>/reply_set_kl.json.
"""

import json
import sys
import time

import torch

from emotion_neurons.ablation import MeanAblation, load_poles
from emotion_neurons.config import ReplySetKLRunConfig, load_run_config
from emotion_neurons.models import adapter_for
from emotion_neurons.replies import ReplySet, kl_by_reply_position

torch.set_grad_enabled(False)


def main():
    cfg = load_run_config(ReplySetKLRunConfig, sys.argv[1:])
    t0 = time.time()
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load(cfg.device)
    sets = {name: ReplySet.load(path).items for name, path in cfg.reply_sets.items()}
    out = {"bin_size": cfg.bin_size, "bands": {}}
    for band, spec in cfg.bands.items():
        poles = load_poles(spec.thresholds, spec.low, spec.high, model.device, spec.replacement)
        ablation = MeanAblation(poles, "band", list(range(spec.start, model.config.num_hidden_layers)))
        out["bands"][band] = {}
        for name, replies in sets.items():
            r = kl_by_reply_position(model, adapter, ablation, replies, tokenizer.pad_token_id, cfg.batch_size, cfg.bin_size)
            out["bands"][band][name] = {"kl": r.overall(), **r.model_dump()}
            print(f"[{band}] {name}: kl {r.overall():.4f}, {time.time() - t0:.0f}s", flush=True)
    cfg.result_dir.mkdir(parents=True, exist_ok=True)
    (cfg.result_dir / "reply_set_kl.json").write_text(json.dumps(out, indent=1))
    print(f"[total] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
