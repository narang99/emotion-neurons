"""Rebuild the emotion-neurons top-10 direction (greedy order of r, refusal-qwen3-atlas/units.md ranks 0-9) and
judge it in refabl's pipeline. d = sum delta_mean * W_down column."""

import refabl
import torch
from refabl import abliteration, storage
from refabl.architecture import down_projs
from refabl.clamp_experiment import ClampExperiment
from refabl.model import load_policy, load_tokenizer

TOP10 = [
    (21, 9986, -6.955),
    (20, 9706, -4.639),
    (19, 4093, 6.439),
    (19, 5693, -4.633),
    (19, 8473, 3.160),
    (15, 1889, 4.262),
    (19, 1538, 2.158),
    (14, 7924, -4.186),
    (14, 1251, 3.522),
    (21, 7896, 2.480),
]
model = load_policy(device="cuda:1")
tok = load_tokenizer()
W = down_projs(model)
d = torch.nn.functional.normalize(sum(W[l].weight[:, n].float().cpu() * s for l, n, s in TOP10), dim=0)
r = torch.load(storage.RUNS / "base/directions.pt").float()
print(f"emotion top10: max cos with refabl r = {float((r @ d).max()):.2f}")
exp = ClampExperiment(model, tok, storage.RUNS / "nsft_eval_base", r, max_new_tokens=256, batch_size=160)
exp.run_variant("neuron_direction", "emotion_top10", abliteration.abliterated(model, d, 0, 1.0, "all"))
