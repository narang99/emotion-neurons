import torch

from emotion_neurons.batching import padded
from emotion_neurons.direction_tokens import elbow, text_cosines
from emotion_neurons.medians import SKIP_FIRST
from emotion_neurons.neuron_input import Hooked, NeuronSite

ROWS = [[1, 5, 9, 13, 17, 21, 2], [2, 4, 6, 8, 10, 12, 14]]


def test_text_cosines_match_the_hooked_resid_mid(tiny_qwen):
    d = torch.randn(32, generator=torch.Generator().manual_seed(1))
    got = text_cosines(tiny_qwen, {1: d}, ROWS, 0, batch_size=1)[1]
    with Hooked(tiny_qwen, NeuronSite(layer=1, index=0, from_end=-1)) as hooked:
        resid_mid, _ = hooked.run(padded(ROWS, 0), lambda x: x)
    x = resid_mid[:, SKIP_FIRST:].reshape(-1, 32).double()
    expected = (x @ d.double()) / (x.norm(dim=-1) * d.double().norm())
    torch.testing.assert_close(got.double(), expected, atol=1e-5, rtol=1e-5)


def test_elbow_finds_where_a_sharp_tail_meets_the_bulk():
    tail = torch.linspace(0.6, 0.5, 50)
    bulk = 0.01 * torch.randn(20000, generator=torch.Generator().manual_seed(0))
    found = elbow(torch.cat([tail, bulk]))
    assert 40 <= found.rank <= 70 and found.depth > 0.3
