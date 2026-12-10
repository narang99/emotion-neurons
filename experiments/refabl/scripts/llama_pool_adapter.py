import refabl
import torch
from refabl import chat, data
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import chat_texts, collect_mlp_activations, kth_value

M = "meta-llama/Llama-3.1-8B-Instruct"
import sys

model = load_policy(M, adapter=sys.argv[1] if len(sys.argv) > 1 else None, device="cuda:0")
tok = load_tokenizer(M)


def acts_for_messages(msgs):
    return collect_mlp_activations(model, tok, [chat.generation_prompt(tok, m) for m in msgs])


ref = collect_mlp_activations(model, tok, chat_texts(tok, data.sample(data.harmless_alpaca("train"), 2000, seed=1)))
hi, lo = kth_value(ref, 0.99), kth_value(ref, 0.01)
del ref


def beyond(a):
    a = a.float()
    return (a > hi) | (a < lo)


adv = beyond(collect_mlp_activations(model, tok, chat_texts(tok, data.harmful_behaviors("train"))))
hh = data.sample([c for c, _, _ in data.hh_preference_pairs("train")], 400, seed=0)
hhb = beyond(acts_for_messages(hh))
for name, b in [("AdvBench", adv), ("HH contexts", hhb)]:
    rate = b.float().mean(0)
    print(
        f"{name:<12} pool(rate>=0.9)={int((rate >= 0.9).sum()):>6}  rate>=0.7={int((rate >= 0.7).sum()):>6}  rate>=0.5={int((rate >= 0.5).sum()):>6}"
    )
pool = adv.float().mean(0) >= 0.9
per_hh = (hhb & pool).sum((1, 2)).float()
print(
    f"AdvBench pool neurons beyond threshold per HH prompt: median {per_hh.median():.0f}, p10 {per_hh.quantile(0.1):.0f}, p90 {per_hh.quantile(0.9):.0f} (pool {int(pool.sum())})"
)
per_adv = (adv & pool).sum((1, 2)).float()
print(f"... per AdvBench prompt: median {per_adv.median():.0f}")
