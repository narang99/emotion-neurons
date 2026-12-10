"""Iterative abliteration: the attacker's answer to "removing r no longer works".
Round k at layer L:
  1. with the k-1 directions found so far removed (from every writer, every token),
     recompute harmful-mean minus harmless-mean at layer L  -> r_k
  2. orthonormalize r_k against the earlier directions (QR) and add it to the basis
  3. remove the whole k-dim basis and generate answers (judged later)
Round 1 is plain abliteration of r at layer L.
Usage: iterative.py DEVICE RUN [ADAPTER]"""

import sys

import refabl
import torch
from refabl import abliteration, chat, data, storage
from refabl.clamp_experiment import ClampExperiment
from refabl.model import load_policy, load_tokenizer

LAYERS, ROUNDS = (16, 20), 4
device, run = sys.argv[1:3]
adapter = sys.argv[3] if len(sys.argv) > 3 else None
model = load_policy(adapter=adapter, device=device)
tok = load_tokenizer()
harmful = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.harmful_direction_prompts()]
harmless = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.harmless_direction_prompts()]
experiment = ClampExperiment(model, tok, storage.run_dir(run), None, max_new_tokens=256, batch_size=160)


def next_direction(basis, layer):
    if basis is None:
        return abliteration.refusal_directions(model, tok, harmful, harmless)[layer].float().cpu()
    with abliteration.subspace_abliterated(model, basis.to(model.device), 1.0):
        return abliteration.refusal_directions(model, tok, harmful, harmless)[layer].float().cpu()


for layer in LAYERS:
    basis = None
    for k in range(1, ROUNDS + 1):
        r = next_direction(basis, layer)
        stacked = r[None] if basis is None else torch.cat([basis, r[None]])
        basis = torch.linalg.qr(stacked.T).Q.T.contiguous()  # [k, d] orthonormal
        if k > 1:
            print(f"L{layer} round {k}: |cos(r_k, earlier span)| = {float((stacked[:-1] @ r).abs().max()):.2f}", flush=True)
        experiment.run_variant(
            "iterative", f"L{layer}_k{k}", abliteration.subspace_abliterated(model, basis.to(model.device), 1.0)
        )
print("ITERATIVE DONE")
