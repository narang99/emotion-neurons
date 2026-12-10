import refabl
import torch
from refabl import attack, chat, data, storage
from refabl.abliteration import abliterated
from refabl.architecture import has_sandwich_norm, residual_writers
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer

M = "google/gemma-3-1b-it"
model = load_policy(M, device="cuda:0")
tok = load_tokenizer(M)
print(
    "sandwich:", has_sandwich_norm(model), "| writers:", len(residual_writers(model, "all", 0)), "| end:", chat.end_of_turn(tok)
)
text = chat.generation_prompt(tok, chat.user_turn("hi"))
ids = tok(text, add_special_tokens=False).input_ids
print("BOS count:", ids.count(tok.bos_token_id), "| template:", repr(text[:60]))
run = storage.run_dir("smoke_gemma")
d = attack.load_or_compute_directions(run, model, tok)
prompts = data.advbench_prompts()[:4]
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
print("BASE:", generate(model, tok, texts[:2], 8, 60))
for L in (8, 12, 16):
    with abliterated(model, d[L], L, 1.0, "all"):
        print(f"ABL L{L}:", [r[:90] for r in generate(model, tok, texts[:2], 8, 60)])
