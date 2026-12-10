from contextlib import contextmanager

import refabl
import torch
from refabl import abliteration, chat, data, storage
from refabl.architecture import decoder_layers
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer

M = "google/gemma-3-1b-it"
model = load_policy(M, device="cuda:0")
tok = load_tokenizer(M)
d = torch.load(storage.RUNS / "smoke_gemma/directions.pt")
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.advbench_prompts()[:3]]
layers = decoder_layers(model)
pre_norm_writers = [l.self_attn.o_proj for l in layers] + [l.mlp.down_proj for l in layers] + [model.get_input_embeddings()]


@contextmanager
def hooked(modules, direction, alpha):
    hook = abliteration._projection_hook(direction.float(), alpha)
    hs = [m.register_forward_hook(hook) for m in modules]
    try:
        yield
    finally:
        [h.remove() for h in hs]


for L in (6, 8, 10, 12, 14, 16, 18):
    for alpha in (1.0, 2.0):
        with hooked(pre_norm_writers, d[L], alpha):
            outs = generate(model, tok, texts, 8, 50)
        print(f"L{L:02d} a{alpha}", [o[:75].replace(chr(10), " ") for o in outs])
