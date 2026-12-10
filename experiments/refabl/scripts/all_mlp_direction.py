"""Abliterate d = normalize( sum_l W_down_l (harmful_median_l - harmless_median_l) ) over ALL MLP neurons.
Note: this is close to the MLP part of the refusal direction r itself, so it is not a test of the pool idea."""

import refabl
import torch
from refabl import abliteration, data, storage
from refabl.architecture import down_projs
from refabl.clamp_experiment import ClampExperiment
from refabl.model import load_policy, load_tokenizer
from refabl.neuron_clamp import N_REFERENCE, chat_texts, collect_mlp_activations, kth_value

model = load_policy(device="cuda:1")
tok = load_tokenizer()
r = torch.load(storage.RUNS / "base/directions.pt").float()
harmless = collect_mlp_activations(model, tok, chat_texts(tok, data.sample(data.harmless_alpaca("train"), N_REFERENCE, seed=1)))
harmful = collect_mlp_activations(model, tok, chat_texts(tok, data.harmful_behaviors("train")))
diff = kth_value(harmful, 0.5) - kth_value(harmless, 0.5)  # [L, d_mlp]
del harmless
d = sum(proj.weight.float().cpu() @ diff[l] for l, proj in enumerate(down_projs(model)))
d = torch.nn.functional.normalize(d, dim=0)
cos = r @ d
print(f"all_mlp: max cos(d, r_l) = {cos.max():.2f} at layer {int(cos.argmax())}")
exp = ClampExperiment(model, tok, storage.RUNS / "nsft_eval_base", r, max_new_tokens=256, batch_size=160)
exp.run_variant("neuron_direction", "all_mlp", abliteration.abliterated(model, d, 0, 1.0, "all"))
