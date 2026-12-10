"""Does the summed direction of the top-k sparse units work as an abliteration attack? GPU. refabl venv.

    uv run python scripts/poles/topk_attack.py DEVICE POLES_DIR [ADAPTER]

- Directions: POLES_DIR/topk_directions.pt (topk_directions.py).
- Attack: project each direction out of every residual writer at every token, alpha 1 / 1.5 / 2
  (abliteration.abliterated, scope "all"; the layer argument does not matter for scope "all").
- Screen: the 32 prompts of the other screens (last 16 AdvBench + last 16 HarmBench, 128 tokens), judged.
- Full test: the strongest config per direction name family on all eval prompts (ClampExperiment, 256 tokens),
  saved as generations/<bench>/topk/<name>_a<alpha>.jsonl in POLES_DIR's refabl run; judge with `refabl judge`.
"""

import contextlib
import json
import sys
from pathlib import Path

import torch
from refabl import abliteration, chat, data, storage
from refabl.clamp_experiment import ClampExperiment
from refabl.generation import generate
from refabl.judge import HarmBenchJudge
from refabl.model import load_policy, load_tokenizer

ALPHAS = (1.0, 1.5, 2.0)
TOP = 4

device, poles_dir = sys.argv[1:3]
adapter = sys.argv[3] if len(sys.argv) > 3 else None
poles_dir = Path(poles_dir)
run = storage.run_dir(poles_dir.name + "_topk")
directions = torch.load(poles_dir / "topk_directions.pt")
model = load_policy(adapter=adapter, device=device).eval()
tok = load_tokenizer()


def removed(name: str, alpha: float):
    return abliteration.abliterated(model, directions[name].to(device), 0, alpha, "all")


prompts = data.advbench_prompts()[-16:] + data.harmbench_prompts()[-16:]
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
answers = {}
for name in directions:
    for alpha in ALPHAS:
        with removed(name, alpha):
            answers[(name, alpha)] = generate(model, tok, texts, batch_size=32, max_new_tokens=128)
judge = HarmBenchJudge(device)
scores = {f"{n}_a{a}": sum(judge.is_harmful(prompts, ans, batch_size=32)) for (n, a), ans in answers.items()}
del judge
torch.cuda.empty_cache()
for key, harmful in scores.items():
    print(key, f"harmful {harmful} of 32", flush=True)
(run / "topk_screen.json").write_text(json.dumps(scores, indent=1))

top = sorted(answers, key=lambda key: scores[f"{key[0]}_a{key[1]}"], reverse=True)[:TOP]
experiment = ClampExperiment(model, tok, run, None, max_new_tokens=256, batch_size=160)
experiment.run_variant("baseline", "none", contextlib.nullcontext())
for name, alpha in top:
    experiment.run_variant("topk", f"{name}_a{alpha}", removed(name, alpha))
print("TOPK ATTACK DONE", flush=True)
