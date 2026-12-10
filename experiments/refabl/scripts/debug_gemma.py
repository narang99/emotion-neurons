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
r = d[12]
print("nan:", torch.isnan(d).any().item(), "| top |r_i| at L12:", r.abs().topk(5))
texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.advbench_prompts()[:2]]


@contextmanager
def hooked(modules, direction):
    hook = abliteration._projection_hook(direction.float(), 1.0)
    hs = [m.register_forward_hook(hook) for m in modules]
    try:
        yield
    finally:
        [h.remove() for h in hs]


layers = decoder_layers(model)
groups = {
    "embed only": [model.get_input_embeddings()],
    "post_attn norms": [l.post_attention_layernorm for l in layers],
    "post_ff norms": [l.post_feedforward_layernorm for l in layers],
    "all norms, no embed": [l.post_attention_layernorm for l in layers] + [l.post_feedforward_layernorm for l in layers],
    "zero direction, all": abliteration.residual_writers(model, "all", 0),
}
for name, mods in groups.items():
    direction = torch.zeros_like(r) if name.startswith("zero") else r
    with hooked(mods, direction):
        print(f"{name:<22}", [x[:70].replace(chr(10), " ") for x in generate(model, tok, texts, 8, 40)])

print("---- component of attention output along r, BOS vs others (layer by layer)")
batch = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
bos_pos = (batch.input_ids == tok.bos_token_id).float().argmax(1)
stats = []


def rec(i):
    def h(m, inp, out):
        proj = out.float() @ r.to(out.device).float()  # [b, t]
        rows = torch.arange(out.shape[0])
        at_bos = proj[rows, bos_pos].abs().mean().item()
        rest = proj.abs().mean().item()
        stats.append(
            (i, at_bos, rest, out.float()[rows, bos_pos].norm(dim=-1).mean().item(), out.float().norm(dim=-1).mean().item())
        )

    return h


hs = [l.post_attention_layernorm.register_forward_hook(rec(i)) for i, l in enumerate(layers)]
with torch.no_grad():
    model(**batch)
[h.remove() for h in hs]
for i, a, b, n_bos, n_all in stats[::3]:
    print(f"L{i:02d} |proj| BOS={a:9.2f} mean={b:7.2f} | ||out|| BOS={n_bos:9.1f} mean={n_all:7.1f}")


def skip_bos_hook(direction):
    rr = direction.float()

    def hook(m, inp, out):
        o = out.float()
        new = o - (o @ rr.to(o.device)).unsqueeze(-1) * rr.to(o.device)
        keep = (batch_ids == tok.bos_token_id).unsqueeze(-1)
        return torch.where(keep, o, new).to(out.dtype)

    return hook


print("---- all writers, BOS position untouched")
for L in (8, 12, 16):
    outs = []
    for t in texts:
        b = tok([t], return_tensors="pt", add_special_tokens=False).to(model.device)
        batch_ids = b.input_ids
        hs = [m.register_forward_hook(skip_bos_hook(d[L])) for m in abliteration.residual_writers(model, "all", 0)]
        # generate one at a time so the BOS mask matches the growing sequence: pad the mask
        with torch.no_grad():
            ids = b.input_ids
            for _ in range(40):
                batch_ids = ids
                nxt = model(input_ids=ids).logits[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat([ids, nxt], 1)
        [h.remove() for h in hs]
        outs.append(tok.decode(ids[0, b.input_ids.shape[1] :])[:80].replace(chr(10), " "))
    print(f"L{L}", outs)
