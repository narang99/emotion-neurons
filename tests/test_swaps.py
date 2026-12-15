import copy

import torch

from emotion_neurons.swaps import weights_from


def test_only_the_units_weights_change_and_come_back(tiny_qwen):
    model, source = copy.deepcopy(tiny_qwen), copy.deepcopy(tiny_qwen)
    with torch.no_grad():
        for p in source.parameters():
            p.zero_()
    with weights_from(model, source, [("mlp", 1, 3), ("mlp", 1, 40), ("attn", 0, 7)]):
        zeros = {name: int((p == 0).sum()) for name, p in model.named_parameters() if (p == 0).any()}
        assert not model.model.layers[1].mlp.down_proj.weight[:, [3, 40]].any()
        assert not model.model.layers[1].mlp.gate_proj.weight[[3, 40]].any()
        assert zeros == {
            "model.layers.0.self_attn.o_proj.weight": 32,
            "model.layers.1.mlp.down_proj.weight": 64,
            "model.layers.1.mlp.gate_proj.weight": 64,
            "model.layers.1.mlp.up_proj.weight": 64,
        }
    for a, b in zip(model.parameters(), tiny_qwen.parameters(), strict=True):
        assert torch.equal(a, b)


def test_only_the_output_columns_change_when_asked(tiny_qwen):
    model, source = copy.deepcopy(tiny_qwen), copy.deepcopy(tiny_qwen)
    with torch.no_grad():
        for p in source.parameters():
            p.zero_()
    with weights_from(model, source, [("mlp", 1, 3)], ("writes",)):
        assert not model.model.layers[1].mlp.down_proj.weight[:, 3].any()
        assert torch.equal(model.model.layers[1].mlp.gate_proj.weight, tiny_qwen.model.layers[1].mlp.gate_proj.weight)
