import torch

from emotion_neurons.full_circuit import children_of, depth_first, layer_means
from emotion_neurons.neuron_input import Curve, NeuronRead, NeuronSite, Weights, prompt_means, trace
from emotion_neurons.sparse import KINDS, Ranking, Unit, writer_weights

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11], [8, 2, 2, 5, 1]]
TOP = NeuronSite(layer=2, index=7, from_end=-2)


def test_layer_means_at_a_site_match_prompt_means(tiny_qwen):
    means = layer_means(tiny_qwen, "x", ROWS, 0, TOP, batch_size=3)
    for site in (TOP, NeuronSite(layer=1, index=3, from_end=-2), NeuronSite(layer=0, index=5, from_end=-2)):
        expected, got = prompt_means(tiny_qwen, "x", ROWS, 0, site, batch_size=2), means.at(site)
        torch.testing.assert_close(got.resid_mid, expected.resid_mid)
        for kind in KINDS:
            torch.testing.assert_close(got.acts[kind], expected.acts[kind])
        assert abs(got.neuron - expected.neuron) < 1e-9 and got.n == expected.n == 4


def mlp(layer: int, index: int) -> Unit:
    return Unit("mlp", layer, index, shift=1.0)


def test_children_are_the_mlp_units_before_the_cutoff_capped():
    ranking = Ranking(greedy=[mlp(1, 0), Unit("attn", 1, 4, 1.0), mlp(0, 2), mlp(0, 3)], rebuilt=[0.1] * 4, random=[])
    assert [c.rank for c in children_of(ranking, cutoff=3, max_children=20)] == [1, 3]
    assert [c.rank for c in children_of(ranking, cutoff=None, max_children=2)] == [1, 3]


def fake_curve(site: NeuronSite) -> Curve:
    """Settles at k = 2: share 0.5, then 1.0 from there on."""
    return Curve(
        site=site,
        high="h",
        low="l",
        n={},
        actual={},
        on_target=1.0,
        top=[0.5, 1, 1, 1],
        random=[],
        rebuilt=[],
        cosine_with_target=[],
    )


def test_depth_first_visits_the_top_child_first_and_each_neuron_once():
    graph = {(2, 0): [mlp(1, 0), mlp(1, 1)], (1, 0): [mlp(0, 0), mlp(0, 1)], (1, 1): [mlp(0, 1)], (0, 0): [], (0, 1): []}

    def trace_site(site):
        children = graph[site.layer, site.index]
        return fake_curve(site), Ranking(greedy=children, rebuilt=[0.0] * len(children), random=[])

    root = NeuronSite(layer=2, index=0, from_end=-1)
    order = [(t.site.layer, t.site.index) for t in depth_first(root, trace_site, max_children=20, max_nodes=100)]
    assert order == [(2, 0), (1, 0), (0, 0), (0, 1), (1, 1)]
    assert len(list(depth_first(root, trace_site, max_children=20, max_nodes=2))) == 2


def test_depth_first_runs_on_real_traces(tiny_qwen):
    high = layer_means(tiny_qwen, "high", ROWS[:2], 0, TOP, batch_size=2)
    low = layer_means(tiny_qwen, "low", ROWS[2:], 0, TOP, batch_size=2)
    write = {kind: writer_weights(tiny_qwen, kind, TOP.layer + 1) for kind in KINDS}

    def trace_site(site):
        weights = Weights(NeuronRead.of(tiny_qwen, site), write)
        curve, ranking, _ = trace(weights, high.at(site), low.at(site), site, steps=240, seed=0, device="cpu")
        return curve, ranking

    nodes = list(depth_first(TOP, trace_site, max_children=3, max_nodes=50))
    sites = [(t.site.layer, t.site.index) for t in nodes]
    assert sites[0] == (2, 7) and len(sites) == len(set(sites))
    assert all(len(t.children) <= 3 and all(c.unit.layer < t.site.layer for c in t.children) for t in nodes)
    assert all(not t.children for t in nodes if t.site.layer == 0)
