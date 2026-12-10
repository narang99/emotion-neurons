"""Merge a LoRA adapter into Qwen3-8B and save a plain model folder, so that tools outside refabl
(../emotion-neurons) can load the trained model with AutoModelForCausalLM.from_pretrained(path).
Usage: merge_adapter.py ADAPTER_DIR OUT_DIR"""

import sys

from refabl.model import load_policy, load_tokenizer

adapter, out = sys.argv[1:3]
model = load_policy(adapter=adapter, device="cpu")
model.save_pretrained(out, safe_serialization=True)
load_tokenizer(padding_side="right").save_pretrained(out)
print("MERGED", out)
