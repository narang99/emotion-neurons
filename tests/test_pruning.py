import copy
import math

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

from emotion_neurons.masks import Masks, prune
from emotion_neurons.pruning import damage, matched_controls, summed_damage, unit_damage
from emotion_neurons.sparse import Unit, projection, summed_write
from emotion_neurons.swaps import layers_pruned

UNITS = [Unit("mlp", 1, 40, 0.5), Unit("attn", 0, 7, -1.0), Unit("mlp", 1, 3, 2.0)]


@pytest.fixture
def masks(tiny_qwen, tmp_path) -> Masks:
    """Every linear weight but `lm_head`, with a random half kept."""
    rng, bits = np.random.default_rng(0), {}
    for name, module in tiny_qwen.named_modules():
        if isinstance(module, torch.nn.Linear) and name != "lm_head":
            bits[f"{name}.weight"] = np.packbits(rng.random(module.weight.shape) < 0.5, axis=1)
    save_file(bits, tmp_path / "m.safetensors")
    return Masks(tmp_path / "m.safetensors")


def test_damage_of_the_worked_example():
    before = torch.tensor([[3.0, 3], [2, 2], [1, 1], [1, 1]])
    after = torch.tensor([[3.0, 0], [2, 2], [0, 1], [0, 1]])
    small, large = damage(before, after, torch.tensor([2.0, 0, 0, 0]))
    assert (small.zeroed, large.zeroed) == (0.5, 0.25)
    assert math.isclose(small.cosine, math.sqrt(13 / 15)) and math.isclose(large.cosine, math.sqrt(6 / 15))
    assert (small.along_r, small.along_r_after, large.along_r_after) == (3, 3, 0)


def test_damage_matches_the_pruned_model(tiny_qwen, masks):
    pruned = copy.deepcopy(tiny_qwen)
    prune(pruned, masks)
    r = torch.randn(32, generator=torch.Generator().manual_seed(1))
    found = unit_damage(tiny_qwen, masks, [u[:3] for u in UNITS], r)
    for kind, layer, index, _ in UNITS:
        columns = [projection(m, kind, layer).weight[:, [index]].detach() for m in (tiny_qwen, pruned)]
        assert found[kind, layer, index] == pytest.approx(damage(*columns, r)[0])
    writes = [summed_write(m, UNITS)[:, None] for m in (tiny_qwen, pruned)]
    assert summed_damage(tiny_qwen, masks, UNITS, r) == pytest.approx(damage(*writes, r)[0])


def test_controls_share_kind_and_layer_and_are_used_once(tiny_qwen):
    targets = [("mlp", 1, i) for i in range(10)] + [("attn", 2, 5)]
    pairs = matched_controls(tiny_qwen, targets)
    assert set(pairs) == set(targets)
    assert all(t[:2] == c[:2] for t, c in pairs.items())
    assert len(set(pairs.values())) == len(targets) and not set(pairs.values()) & set(targets)


def test_only_the_chosen_layer_is_pruned_and_spared_units_keep_their_weights(tiny_qwen, masks):
    model, pruned = copy.deepcopy(tiny_qwen), copy.deepcopy(tiny_qwen)
    prune(pruned, masks)
    with layers_pruned(model, masks, [1], [("mlp", 1, 3)]):
        mlp, original, cut = (m.model.layers[1].mlp for m in (model, tiny_qwen, pruned))
        assert torch.equal(mlp.down_proj.weight[:, 3], original.down_proj.weight[:, 3])
        assert torch.equal(mlp.gate_proj.weight[3], original.gate_proj.weight[3])
        assert torch.equal(mlp.up_proj.weight[4:], cut.up_proj.weight[4:])
        assert torch.equal(model.model.layers[1].self_attn.q_proj.weight, pruned.model.layers[1].self_attn.q_proj.weight)
        for a, b in zip(model.model.layers[0].parameters(), tiny_qwen.model.layers[0].parameters(), strict=True):
            assert torch.equal(a, b)
    for a, b in zip(model.parameters(), tiny_qwen.parameters(), strict=True):
        assert torch.equal(a, b)
