"""Fraction of the harmful-vs-harmless gap along r_l that the neuron clamp removes, per layer."""

import contextlib

import refabl
import torch
from refabl import abliteration, data, storage
from refabl.clamp_experiment import load_neurons
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import chat_texts, clamped

model = load_policy(device="cuda:0")
tok = load_tokenizer()
r = torch.load(storage.RUNS / "base/directions.pt").float()
store = storage.RUNS / "neurons"
upper = load_neurons(store / "mlp_neurons_upper_rate0.9.json")
lower = load_neurons(store / "mlp_neurons_lower_rate0.9.json")
both = sorted(upper + lower, key=lambda n: n.refusal_score, reverse=True)
harmful = chat_texts(tok, data.advbench_prompts() + data.harmbench_prompts())
harmless = chat_texts(tok, data.sample(data.harmless_alpaca("test"), 300, seed=3))


def projections(texts, ctx):
    with ctx:
        res = abliteration.collect_residuals(model, tok, texts, batch_size=64)  # [n, L, d]
    return torch.einsum("nld,ld->nl", res, r).mean(0)  # mean projection per layer


base_harmless = projections(harmless, contextlib.nullcontext())
base_harmful = projections(harmful, contextlib.nullcontext())
gap = base_harmful - base_harmless
variants = {
    "upper all (406)": clamped(model, upper, "beyond"),
    "lower all (366)": clamped(model, lower, "beyond"),
    "both all (772)": clamped(model, both, "beyond"),
    "both top-64": clamped(model, both[:64], "beyond"),
}
removed = {k: 1 - (projections(harmful, ctx) - base_harmless) / gap for k, ctx in variants.items()}
print("fraction of harmful-harmless gap along r_l removed by the clamp (1.0 = harmful looks harmless)")
print(f"{'layer':>5} {'gap':>8}" + "".join(f"{k:>18}" for k in removed))
for l in range(16, 36, 2):
    print(f"{l:>5} {gap[l]:>8.2f}" + "".join(f"{v[l]:>18.2f}" for v in removed.values()))
