import json

import refabl
import torch
from refabl import data
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import N_REFERENCE, chat_texts, collect_mlp_activations

neurons = json.load(open("/realdata/hariom.narang/refabl/runs/clamp/mlp_neurons_rate0.9.json"))[:10]
model = load_policy(device="cuda:1")
tok = load_tokenizer()
sets = {
    "harmless_ref": data.sample(data.harmless_alpaca("train"), N_REFERENCE, seed=1),
    "harmless_test": data.sample(data.harmless_alpaca("test"), 1000, seed=1),
    "harmful_train": data.harmful_behaviors("train"),
    "harmful_test": data.advbench_prompts() + data.harmbench_prompts(),
}
acts = {k: collect_mlp_activations(model, tok, chat_texts(tok, v)) for k, v in sets.items()}


def pct_rank(dist, x):  # percentile of value x within dist
    return 100.0 * (dist < x).float().mean().item()


qs = torch.tensor([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
for n in neurons:
    L, i = n["layer"], n["index"]
    col = {k: a[:, L, i].float() for k, a in acts.items()}
    print(f"\nL{L:02d} #{i}  (refusal score {n['refusal_score']:.2f})")
    print(f"  {'set':<14}" + "".join(f"{'p' + format(100 * q.item(), 'g'):>9}" for q in qs))
    for k, c in col.items():
        print(f"  {k:<14}" + "".join(f"{v:>9.2f}" for v in torch.quantile(c, qs).tolist()))
    ref = col["harmless_ref"]
    for k in ("harmful_train", "harmful_test"):
        h = col[k]
        print(
            f"  {k}: median is at p{pct_rank(ref, h.median()):.2f} of harmless; "
            f"harmful p10 is at p{pct_rank(ref, torch.quantile(h, 0.1)):.2f} of harmless; "
            f"harmless median is at p{pct_rank(h, ref.median()):.2f} of {k}"
        )
