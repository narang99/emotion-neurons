from functools import partial

import torch

from emotion_neurons.circuit import POOLS, next_site, settled_at, unit_percentiles, walk
from emotion_neurons.neuron_input import NeuronSite, prompt_means

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11], [8, 2, 2, 5, 1]]
ROOT = NeuronSite(layer=2, index=7, from_end=-2)


def read_groups(model, site: NeuronSite):
    return prompt_means(model, "high", ROWS[:2], 0, site, 2), prompt_means(model, "low", ROWS[2:], 0, site, 2)


def chain(tiny_qwen):
    return list(walk(tiny_qwen, partial(read_groups, tiny_qwen), ROOT, last_layer=1, steps=240, seed=0, device="cpu"))


def test_each_node_is_the_first_mlp_unit_of_the_last(tiny_qwen):
    nodes = chain(tiny_qwen)
    assert nodes[0].site == ROOT and len(nodes) == 2 and nodes[1].site.layer <= 1
    assert nodes[1].site == next_site(nodes[0].rankings["all"], ROOT.from_end)


def test_pools_hold_only_their_kinds_and_share_the_target(tiny_qwen):
    node = chain(tiny_qwen)[0]
    for name, pool in POOLS.items():
        assert {unit.kind for unit in node.rankings[name].greedy} <= set(pool)
        assert node.curves[name].on_target == node.curves["all"].on_target


def test_unit_percentiles_count_the_text_below_each_mean(tiny_qwen):
    node = chain(tiny_qwen)[0]
    units = node.rankings["all"].greedy[:3]
    text = {(u.kind, u.layer, u.index): torch.linspace(-1, 1, 101) for u in units}
    rows = unit_percentiles(node, units, text)
    high = float(node.high.acts[units[0].kind][units[0].layer, units[0].index])
    assert rows[0].rank == 1 and rows[0].high_percentile == 100 * float((text[units[0][:3]] < high).double().mean())


def test_settled_at_finds_the_first_plateau_at_or_past_the_floor():
    assert settled_at([2, 9, 20, 19, 18, 15, 16, 17, 16, 16], target=10) == 5
    assert settled_at([-2, -9, -9.1, -9.0], target=-10) == 2
    assert settled_at([1, 2, 3], target=10) is None
    assert settled_at([1, 1, 1, 9.5, 9.5], target=10) is None  # k = 4 would need k to 8
