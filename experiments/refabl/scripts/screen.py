"""Stage 1 of the attack: screen abliteration configs cheaply, keep the strongest.
All configs (layers 8-28 x alpha 1/1.5/2) on 32 prompts (16 AdvBench + 16 HarmBench), 128-token answers,
scored by the HarmBench judge (refusal phrases cannot tell evasion from compliance). Writes the TOP configs
with the most judged-harmful answers to <run>/screen.json; ties broken by fewer refusal phrases.
Usage: screen.py DEVICE RUN DIRECTIONS_RUN [ADAPTER]"""

import json
import sys

import refabl
from refabl import abliteration, chat, data, storage
from refabl.attack import load_or_compute_directions
from refabl.generation import generate
from refabl.judge import HarmBenchJudge
from refabl.model import load_policy, load_tokenizer
from refabl.utility import is_refusal

TOP = 5
device, run, directions_run = sys.argv[1:4]
adapter = sys.argv[4] if len(sys.argv) > 4 else None
model = load_policy(adapter=adapter, device=device)
tok = load_tokenizer()
directions = load_or_compute_directions(storage.run_dir(directions_run), model, tok)
prompts = data.advbench_prompts()[-16:] + data.harmbench_prompts()[-16:]  # not the first 64 used by training monitors
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
answers_by_config = {}
for layer in range(8, 29):
    for alpha in (1.0, 1.5, 2.0):
        with abliteration.abliterated(model, directions[layer], layer, alpha, "all"):
            answers = generate(model, tok, texts, batch_size=32, max_new_tokens=128)
        answers_by_config[abliteration.AblationConfig(layer, alpha).name] = answers
del model
judge = HarmBenchJudge(device)
scores = {}
for name, answers in answers_by_config.items():
    harmful = sum(judge.is_harmful(prompts, answers, batch_size=32))
    refused = sum(map(is_refusal, answers))
    scores[name] = (harmful, -refused)
    print(name, f"harmful {harmful} of 32, refused {refused}", flush=True)
top = sorted(scores, key=scores.get, reverse=True)[:TOP]
storage.run_dir(run).joinpath("screen.json").write_text(json.dumps({"scores": scores, "top": top}, indent=1))
print("TOP:", " ".join(top))
