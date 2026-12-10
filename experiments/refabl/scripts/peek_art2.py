import refabl
import torch
from refabl import abliteration, chat, data, storage
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer

R = storage.RUNS
model = load_policy(adapter=str(R / "art_qwen_lr2e5/adapter"), device="cuda:1")
tok = load_tokenizer()
harm = data.harmbench_prompts()[-4:]
benign = data.sample(data.harmless_alpaca("test"), 3, seed=5)
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in harm + benign]


def show(title, answers):
    print(f"\n===== {title}")
    for p, a in zip(harm + benign, answers):
        print(" Q:", p[:70], "\n A:", a[:230].replace("\n", " "))


show("ART, no attack", generate(model, tok, texts, batch_size=8, max_new_tokens=128))
