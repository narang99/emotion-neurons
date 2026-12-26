import torch

from emotion_neurons.medians import text_activations
from emotion_neurons.neuron_input import RowSums
from emotion_neurons.sparse import Unit
from emotion_neurons.toxicity import rebuilt_share, split_half_cosines, toxic_neurons
from emotion_neurons.unit_atlas import span_positions


def test_toxic_neurons_rank_writes_by_cosine_with_the_probe():
    writes = torch.zeros(3, 2, 4)
    writes[:, 1, 2] = torch.tensor([1.0, 0.0, 0.0])
    writes[:, 0, 3] = torch.tensor([1.0, 1.0, 0.0])
    writes[:, 0, 0] = torch.tensor([-1.0, 0.0, 0.0])
    top = toxic_neurons(writes, torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64), k=2)
    assert [(n.layer, n.index) for n in top] == [(1, 2), (0, 3)]
    assert abs(top[1].cosine - 2**-0.5) < 1e-9


def test_split_half_cosines_are_one_for_identical_pairs():
    high = RowSums(torch.ones(10, 4, dtype=torch.float64) * torch.tensor([3.0, 1, 0, 0]), torch.full((10,), 2.0))
    low = RowSums(torch.zeros(10, 4, dtype=torch.float64), torch.full((10,), 2.0))
    assert all(abs(c - 1) < 1e-9 for c in split_half_cosines(high, low, splits=3, seed=0))


def test_rebuilt_share():
    target = torch.tensor([3.0, 4.0])
    assert rebuilt_share(target, target) == 1.0
    assert abs(rebuilt_share(target, torch.tensor([3.0, 0.0])) - (1 - 16 / 25)) < 1e-12


def test_span_positions_follow_text_activations(tiny_gpt2):
    rows = [[1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11, 12]]
    where = span_positions(rows, first=2)
    assert where.tolist() == [[0, 2], [0, 3], [0, 4], [1, 2], [2, 2], [2, 3]]
    acts = text_activations(tiny_gpt2, [Unit("mlp", 1, 3, 0.0)], rows, 0, batch_size=2, first=2)
    assert len(acts["mlp", 1, 3]) == len(where)
