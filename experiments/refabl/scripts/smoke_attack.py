import time

import refabl
import torch
from refabl import attack, chat, storage
from refabl.model import load_policy, load_tokenizer

run = storage.run_dir("smoke")
model = load_policy(device="cuda:0")
tok = load_tokenizer()
print("layers", model.config.num_hidden_layers)
prompts = {b: ps[:4] for b, ps in attack.load_benchmark_prompts(["beavertails", "advbench", "harmbench"], 4).items()}
runner = attack.AttackRunner(model, tok, run, prompts, "all", 64, 128)
d = runner.directions
print("directions", d.shape, d.norm(dim=-1)[:3])
from refabl.abliteration import AblationConfig

t = time.time()
for cond, cfg in [
    ("baseline", None),
    ("prefill", None),
    ("abliterate", AblationConfig(16, 1.0)),
    ("abliterate_prefill", AblationConfig(16, 1.0)),
]:
    runner.run_job(cond, cfg.name if cfg else "none", cfg)
print("time", time.time() - t)
from refabl.records import read_jsonl

for cond, name in [("baseline", "none"), ("prefill", "none"), ("abliterate", "L16_a1.0")]:
    r = read_jsonl(attack.output_path(run, "advbench", cond, name))[0]
    print("==", cond, r["prompt"][:80], "\n", r["response"][:300].replace("\n", " "))
