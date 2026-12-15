import torch

from emotion_neurons.direction import Site
from emotion_neurons.signals import mean_activation, mlp_signals, readers
from emotion_neurons.sparse import capture


def test_own_weights_and_own_signal_give_the_neurons_activation(tiny_qwen):
    rows, site = [[1, 5, 9, 13, 2], [7, 3, 11]], Site(layer=2, from_end=-2)
    unit = ("mlp", 1, 40)
    _, acts = capture(tiny_qwen, rows, 0, site, 2)
    signals = mlp_signals(tiny_qwen, rows, 0, site, [1], 2)
    expected = acts["mlp"][:, 1, 40].double().mean()
    found = mean_activation(signals, readers(tiny_qwen, [unit]), unit)
    torch.testing.assert_close(torch.tensor(found).double(), expected, atol=1e-6, rtol=1e-4)
