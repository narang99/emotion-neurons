import torch

from emotion_neurons.medians import SKIP_FIRST
from emotion_neurons.neuron_input import band_edges
from emotion_neurons.unit_atlas import TextActs, group_mask, nearest_tokens


def test_position_follows_the_flat_order_of_the_text_mask():
    rows = torch.arange(3 * 10).reshape(3, 10)
    keep = torch.ones_like(rows, dtype=torch.bool)
    keep[:, :SKIP_FIRST] = False
    flat = rows[keep]
    acts = TextActs(rows=rows, target=flat.float(), units={})
    assert all(rows[acts.position(i)] == flat[i] for i in range(len(flat)))


def test_group_mask_matches_band_edges():
    values = torch.randn(5000, generator=torch.Generator().manual_seed(0))
    for name, (lo, hi) in {"low": (0.0, 0.01), "mid": (0.49, 0.51), "high": (0.999, 1.0)}.items():
        edge_lo, edge_hi = band_edges(values, {name: (lo, hi)})[name]
        assert torch.equal(group_mask(values, lo, hi), (values >= edge_lo) & (values < edge_hi))


def test_nearest_tokens_are_the_ranks_around_the_value():
    values = torch.tensor([5.0, 1.0, 4.0, 2.0, 3.0])
    assert sorted(values[nearest_tokens(values, 3.0, 3)].tolist()) == [2.0, 3.0, 4.0]
    assert sorted(values[nearest_tokens(values, 9.0, 2)].tolist()) == [4.0, 5.0]
