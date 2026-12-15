import torch

from emotion_neurons.batching import padded
from emotion_neurons.model import resid_pre
from emotion_neurons.scaling import scaled
from emotion_neurons.sparse import projection


def test_scaling_removes_that_share_of_each_units_write(tiny_qwen):
    batch, seen = padded([[1, 5, 9, 13]], 0), []
    handle = projection(tiny_qwen, "mlp", 1).register_forward_pre_hook(lambda m, a: seen.append(a[0][0]))
    plain = resid_pre(tiny_qwen, 2, batch)[0]
    handle.remove()
    W = projection(tiny_qwen, "mlp", 1).weight.detach()
    factors = {("mlp", 1, 3): 0.25, ("mlp", 1, 40): 0.0}
    expected = plain + sum((f - 1) * seen[0][:, [i]] * W[:, i] for (_, _, i), f in factors.items())
    with scaled(tiny_qwen, factors):
        torch.testing.assert_close(resid_pre(tiny_qwen, 2, batch)[0], expected)
    assert torch.equal(resid_pre(tiny_qwen, 2, batch)[0], plain)
