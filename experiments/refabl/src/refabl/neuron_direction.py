"""Test: does a direction built from a few MLP neurons work as a refusal direction?

Hypothesis (from the user): abliterating the direction made of the summed
contributions of 20-30 consistent neurons removes refusal.

Steps:
1. Take the consistent neurons of both tails (neuron_clamp.py).
2. Per neuron, value on harmful prompts = the q-quantile (default median)
   of its activation over the harmful discovery prompts (AdvBench train).
3. Contribution of neuron i in layer l (what it writes into the residual
   stream beyond its harmless median):
       c_i = (harmful_q_i - harmless_median_i) * W_down_l[:, i]
4. d = normalize(sum of c_i over the top-k neurons). All layers share the
   residual basis, so we can add contributions from different layers.
5. Abliterate d from every residual writer (abliteration.abliterated, scope
   "all"), then generate.

Rankings for "top-k":
- score: refusal_score from neuron_clamp (excess projected onto r). This
  uses the refusal direction.
- norm:  ||c_i||. This does not use r, so it tests the neurons on their own.
- posrandom<seed>: a random k-subset of the neurons with refusal_score > 0.
- random<seed>: a random k-subset. This tests whether *any* large subset of
  the pool gives a usable refusal direction (the basis for random-direction ART).
"""

import torch

from refabl import data
from refabl.architecture import has_sandwich_norm, mlp_norm_gain
from refabl.neuron_clamp import Neuron, chat_texts, collect_mlp_activations, down_projs, median_mlp_output_rms


def harmful_values(model, tokenizer, neurons: list[Neuron], quantile: float) -> torch.Tensor:
    """[n_neurons] q-quantile of each neuron's activation on harmful discovery prompts."""
    acts = collect_mlp_activations(model, tokenizer, chat_texts(tokenizer, data.harmful_behaviors("train")))
    columns = torch.stack([acts[:, n.layer, n.index].float() for n in neurons], dim=1)
    return torch.quantile(columns, quantile, dim=0)


def harmful_layer_rms(model, tokenizer) -> torch.Tensor | None:
    if not has_sandwich_norm(model):
        return None
    return median_mlp_output_rms(model, tokenizer, chat_texts(tokenizer, data.harmful_behaviors("train")))


def contributions(model, neurons: list[Neuron], values: torch.Tensor, layer_rms: torch.Tensor | None = None) -> torch.Tensor:
    """[n_neurons, d_model] residual-stream write of each neuron beyond its harmless median.
    layer_rms: [n_layers] typical post-MLP-norm divisor; needed for sandwich-norm models
    (architecture.py), None for pre-norm models."""
    projs = down_projs(model)
    rows = []
    for neuron, value in zip(neurons, values):
        column = projs[neuron.layer].weight[:, neuron.index].float().cpu()
        column = column * mlp_norm_gain(model, neuron.layer)
        if layer_rms is not None:
            column = column / layer_rms[neuron.layer]
        rows.append((value - neuron.median) * column)
    return torch.stack(rows)


def rank(neurons: list[Neuron], contribs: torch.Tensor, by: str) -> list[int]:
    """by: "score", "norm", or "random<seed>" (a random order; top-k is then a random k-subset)."""
    if by.startswith("posrandom"):
        # Random order over the neurons whose excess pushes toward refusal (score > 0) only.
        order = torch.randperm(len(neurons), generator=torch.Generator().manual_seed(int(by[9:]))).tolist()
        return [i for i in order if neurons[i].refusal_score > 0]
    if by.startswith("random"):
        return torch.randperm(len(neurons), generator=torch.Generator().manual_seed(int(by[6:]))).tolist()
    if by == "score":
        keys = [n.refusal_score for n in neurons]
    else:
        keys = contribs.norm(dim=1).tolist()
    return sorted(range(len(neurons)), key=lambda i: keys[i], reverse=True)


def summed_direction(contribs: torch.Tensor, chosen: list[int]) -> torch.Tensor:
    return torch.nn.functional.normalize(contribs[chosen].sum(0), dim=0)


def cosine_with_refusal(direction: torch.Tensor, refusal_directions: torch.Tensor) -> torch.Tensor:
    """[n_layers] cos(d, r_l). r_l is unit (zero at layer 0)."""
    return refusal_directions.float() @ direction


def random_subset_directions(contribs: torch.Tensor, subset_size: int, n_subsets: int, seed: int) -> torch.Tensor:
    """[n_subsets, d_model] unit directions, each the summed contribution of a random subset."""
    generator = torch.Generator().manual_seed(seed)
    rows = [contribs[torch.randperm(len(contribs), generator=generator)[:subset_size]].sum(0) for _ in range(n_subsets)]
    return torch.nn.functional.normalize(torch.stack(rows), dim=1)


def orthonormal_basis(directions: torch.Tensor) -> torch.Tensor:
    """[k, d] orthonormal rows spanning the directions (k <= number of directions)."""
    q, r = torch.linalg.qr(directions.T)
    keep = r.diagonal().abs() > 1e-6  # drop directions that add nothing new to the span
    return q[:, keep].T


def subspace_overlap_with_refusal(basis: torch.Tensor, refusal_directions: torch.Tensor) -> torch.Tensor:
    """[n_layers] ||projection of r_l onto the span||, from 0 (none) to 1 (r_l is inside the span)."""
    return (refusal_directions.float() @ basis.T).norm(dim=1)
