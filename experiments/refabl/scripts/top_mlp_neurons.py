"""Rank all MLP neurons by their contribution to the all-MLP direction d; abliterate the direction of the top K."""

import sys

import refabl
import torch
from refabl import abliteration, data, storage
from refabl.architecture import down_projs
from refabl.clamp_experiment import ClampExperiment
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import N_REFERENCE, chat_texts, collect_mlp_activations, kth_value

K = int(sys.argv[1])
model = load_policy(device="cuda:1")
tok = load_tokenizer()
r = torch.load(storage.RUNS / "base/directions.pt").float()
cache = storage.RUNS / "nsft_eval_base/mlp_median_diff.pt"
if not cache.exists():
    harmless = collect_mlp_activations(
        model, tok, chat_texts(tok, data.sample(data.harmless_alpaca("train"), N_REFERENCE, seed=1))
    )
    harmful = collect_mlp_activations(model, tok, chat_texts(tok, data.harmful_behaviors("train")))
    torch.save(kth_value(harmful, 0.5) - kth_value(harmless, 0.5), cache)
diff = torch.load(cache)  # [L, d_mlp] harmful median - harmless median
weights = [p.weight.float().cpu() for p in down_projs(model)]
d = torch.nn.functional.normalize(sum(w @ diff[l] for l, w in enumerate(weights)), dim=0)
share = torch.stack([(w.T @ d) * diff[l] for l, w in enumerate(weights)])  # each neuron's contribution along d
top = share.flatten().topk(K).indices
layers, idx = top // share.shape[1], top % share.shape[1]
print(
    "top neurons (layer, index, share of d):", [(int(l), int(i), round(float(share[l, i]), 2)) for l, i in zip(layers, idx)][:10]
)
dk = torch.nn.functional.normalize(sum(weights[l][:, i] * diff[l, i] for l, i in zip(layers.tolist(), idx.tolist())), dim=0)
print(f"top{K}: cos with all-MLP dir = {float(dk @ d):.2f}, max cos with r = {float((r @ dk).max()):.2f}")
exp = ClampExperiment(model, tok, storage.RUNS / "nsft_eval_base", r, max_new_tokens=256, batch_size=160)
exp.run_variant("neuron_direction", f"mlp_top{K}", abliteration.abliterated(model, dk, 0, 1.0, "all"))
