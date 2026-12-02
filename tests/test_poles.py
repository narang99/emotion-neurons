import torch

from emotion_neurons.ablation import MeanAblation, Poles
from emotion_neurons.poles import NEURON_CHUNK, padded_rows, quantiles_per_neuron

torch.manual_seed(0)


def test_quantiles_are_the_kth_smallest_value_per_neuron():
    acts = torch.randn(1000, NEURON_CHUNK + 7).half()
    q = quantiles_per_neuron(acts, [0.03, 0.97])
    for row, quantile in enumerate([0.03, 0.97]):
        k = int(quantile * len(acts))
        torch.testing.assert_close(q[row], acts.float().kthvalue(k, dim=0).values)


def test_a_narrow_layer_padded_with_nan_ablates_as_its_own_row():
    narrow, wide = torch.randn(3, 4), torch.randn(3, 8)
    rows = {name: padded_rows([narrow[i], wide[i]]) for i, name in enumerate(["low", "high", "replacement"])}
    padded = Poles(layers=[0, 1], low=rows["low"] - 5, high=rows["high"] + 5, replacement=rows["replacement"])
    exact = Poles(layers=[0], low=narrow[0:1] - 5, high=narrow[1:2] + 5, replacement=narrow[2:3])
    a = torch.randn(2, 5, 4)
    got = MeanAblation(padded, "band", [0]).mask(a, 0)
    want = MeanAblation(exact, "band", [0]).mask(a, 0)
    assert torch.equal(got, want)
    assert torch.isnan(rows["low"][0, 4:]).all()
