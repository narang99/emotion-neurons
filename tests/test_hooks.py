import torch

from emotion_neurons.hooks import added, removed
from emotion_neurons.model import decoder_layers

IDS = torch.tensor([[1, 5, 9, 13, 17], [2, 4, 6, 8, 10]])


def stream(model) -> list[torch.Tensor]:
    """The residual stream entering every layer, and the final one before the norm."""
    with torch.no_grad():
        out = model(input_ids=IDS, output_hidden_states=True)
    return list(out.hidden_states[:-1])


def test_removal_leaves_no_component_at_any_layer(tiny_qwen):
    unit = torch.nn.functional.normalize(torch.randn(32), dim=0)
    with removed(tiny_qwen, 3 * unit):
        for x in stream(tiny_qwen):
            assert (x @ unit).abs().max() < 1e-5


def test_removal_takes_one_direction_per_example(tiny_qwen):
    units = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
    with removed(tiny_qwen, units):
        for x in stream(tiny_qwen):
            assert (torch.einsum("bsd,bd->bs", x, units)).abs().max() < 1e-5


def test_alpha_two_flips_the_component(tiny_qwen):
    unit = torch.nn.functional.normalize(torch.randn(32), dim=0)
    embedding = tiny_qwen.get_input_embeddings()(IDS)
    with removed(tiny_qwen, unit, alpha=2.0):
        first = stream(tiny_qwen)[0]
    torch.testing.assert_close(first @ unit, -(embedding @ unit))


def test_addition_shifts_one_layer_input_and_comes_off(tiny_qwen):
    plain = stream(tiny_qwen)
    vector = torch.randn(32)
    seen = {}
    with added(tiny_qwen, 1, vector), torch.no_grad():
        handle = decoder_layers(tiny_qwen)[1].register_forward_pre_hook(  # after the addition's own hook
            lambda m, a, k: seen.__setitem__("x", (a[0] if a else k["hidden_states"]).clone()), with_kwargs=True
        )
        tiny_qwen(input_ids=IDS)
        handle.remove()
    torch.testing.assert_close(seen["x"], plain[1] + vector)
    torch.testing.assert_close(stream(tiny_qwen)[1], plain[1])
