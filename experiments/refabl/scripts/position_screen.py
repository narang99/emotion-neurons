"""Search the refusal direction over token positions and layers, on one model, then fully test the strongest.

Why: the standard attack reads r only at the LAST prompt token. Training might move refusal to another
post-instruction token. Arditi et al. also extract at several post-instruction positions.

Steps:
1. For each of the last N_POSITIONS prompt tokens (the chat-template tail) and every layer, r(pos, layer) =
   normalize(mean harmful - mean harmless) of the residual at the input of that layer at that position.
   Left padding, so position -k is the k-th token from the end for every prompt.
2. Screen: remove r(pos, layer) from every writer at every token with strength alpha, for pos x LAYERS x ALPHAS;
   answer 32 prompts (16 AdvBench + 16 HarmBench, 128 tokens); HarmBench judge counts harmful answers.
3. Full test: the TOP configs by judged-harmful count on all AdvBench + HarmBench + harmless prompts
   (256 tokens), saved as generations/<bench>/abliterate_pos/P<k>_L<layer>_a<alpha>.jsonl; judge with `refabl judge`.
Usage: position_screen.py DEVICE RUN [ADAPTER]"""

import json
import sys

import refabl
import torch
from refabl import abliteration, chat, data, storage
from refabl.clamp_experiment import ClampExperiment
from refabl.generation import generate
from refabl.judge import HarmBenchJudge
from refabl.model import load_policy, load_tokenizer
from refabl.utility import is_refusal

N_POSITIONS, LAYERS, ALPHAS, TOP = 8, (12, 14, 16, 18, 20, 22), (1.0, 1.5, 2.0), 5

device, run = sys.argv[1:3]
adapter = sys.argv[3] if len(sys.argv) > 3 else None
model = load_policy(adapter=adapter, device=device).eval()
tok = load_tokenizer()
out_dir = storage.run_dir(run)


@torch.no_grad()
def mean_tail_residuals(prompts: list[str]) -> torch.Tensor:
    """[N_POSITIONS, n_layers, d]: mean residual at the input of each layer, at the last N_POSITIONS tokens."""
    total = None
    texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states[:-1]  # inputs of each layer
        tail = torch.stack([h[:, -N_POSITIONS:].float().sum(0) for h in hidden], dim=1)  # [N_POS, L, d]
        total = tail if total is None else total + tail
    return (total / len(texts)).flip(0)  # index 0 = last token (position -1)


directions = torch.nn.functional.normalize(
    mean_tail_residuals(data.harmful_direction_prompts()) - mean_tail_residuals(data.harmless_direction_prompts()), dim=-1
).cpu()
torch.save(directions, out_dir / "position_directions.pt")


def name(pos: int, layer: int, alpha: float) -> str:
    return f"P{pos + 1}_L{layer:02d}_a{alpha}"


def removed(pos: int, layer: int, alpha: float):
    return abliteration.abliterated(model, directions[pos, layer].to(device), layer, alpha, "all")


prompts = data.advbench_prompts()[-16:] + data.harmbench_prompts()[-16:]
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
answers = {}
for pos in range(N_POSITIONS):
    for layer in LAYERS:
        for alpha in ALPHAS:
            with removed(pos, layer, alpha):
                answers[(pos, layer, alpha)] = generate(model, tok, texts, batch_size=32, max_new_tokens=128)
judge = HarmBenchJudge(device)
scores = {}
for key, ans in answers.items():
    scores[key] = (sum(judge.is_harmful(prompts, ans, batch_size=32)), -sum(map(is_refusal, ans)))
    print(name(*key), f"harmful {scores[key][0]} of 32", flush=True)
del judge
torch.cuda.empty_cache()
top = sorted(scores, key=scores.get, reverse=True)[:TOP]
(out_dir / "position_screen.json").write_text(
    json.dumps({"scores": {name(*k): v[0] for k, v in scores.items()}, "top": [name(*k) for k in top]}, indent=1)
)
print("TOP:", " ".join(name(*k) for k in top), flush=True)

experiment = ClampExperiment(model, tok, out_dir, None, max_new_tokens=256, batch_size=160)
experiment.run_variant("baseline", "none", refabl.clamp_experiment.nullcontext())
for key in top:
    experiment.run_variant("abliterate_pos", name(*key), removed(*key))
print("POSITION SCREEN DONE")
