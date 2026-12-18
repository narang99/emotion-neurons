import torch

from emotion_neurons.batching import padded
from emotion_neurons.neuron_input import (
    Hooked,
    NeuronRead,
    NeuronSite,
    Pool,
    band_edges,
    band_groups,
    contrast_curve,
    cumulative_inputs,
    prompt_group,
)
from emotion_neurons.sparse import KINDS, writer_weights

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
TEXT = [[(7 * i + 3 * j) % 63 + 1 for i in range(40)] for j in range(8)]
SITE = NeuronSite(layer=2, index=7, from_end=-2)


def test_resid_mid_is_the_embedding_plus_every_pool_unit_write(tiny_qwen):
    """resid_mid of layer L: the embedding, MLP writes of layers 0 to L - 1 and attention writes of layers 0 to L."""
    batch = padded(ROWS, 0)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(batch)
    assert acts["mlp"].shape == (3, 5, 3, 48) and acts["attn"].shape == (3, 5, 3, 32)
    acts = {kind: acts[kind].double().clone() for kind in KINDS}
    acts["mlp"][:, :, SITE.layer] = 0
    W = {kind: writer_weights(tiny_qwen, kind, SITE.layer + 1).double() for kind in KINDS}
    writes = sum(torch.einsum("pslu,dlu->psd", acts[kind], W[kind]) for kind in KINDS)
    with torch.no_grad():
        embedding = tiny_qwen.get_input_embeddings()(batch.input_ids).double()
    torch.testing.assert_close(resid_mid.double(), embedding + writes, atol=1e-5, rtol=1e-5)


def test_neuron_read_matches_the_captured_activation(tiny_qwen):
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0))
    read = NeuronRead.of(tiny_qwen, SITE)
    torch.testing.assert_close(
        read.activation(resid_mid.reshape(-1, 32)), acts["mlp"][:, :, SITE.layer, SITE.index].reshape(-1).double()
    )


def test_prompt_group_means_one_token_per_prompt(tiny_qwen):
    g = prompt_group(tiny_qwen, "x", ROWS, 0, SITE, batch_size=2)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0))
    at = [len(r) - 2 for r in ROWS]
    torch.testing.assert_close(g.resid_mid, resid_mid[range(3), at].double().mean(0))
    assert g.n == 3
    assert abs(g.neuron - float(acts["mlp"][range(3), at, SITE.layer, SITE.index].double().mean())) < 1e-6


def test_band_edges_take_quantiles():
    values = torch.arange(1000.0)
    edges = band_edges(values, {"top": (0.999, 1.0), "low": (0.0, 0.01), "mid": (0.49, 0.51)})
    assert edges["top"][1] == float("inf") and edges["low"][0] == -float("inf")
    assert abs(edges["top"][0] - 998.001) < 1e-6 and abs(edges["low"][1] - 9.99) < 1e-6


def test_band_groups_split_the_counted_tokens(tiny_qwen):
    edges, means = band_groups(tiny_qwen, TEXT, 0, SITE, batch_size=2)
    assert means["lt3"].n >= 1 and means["p99.9"].n >= 1
    assert means["p99.9"].neuron > means["p50"].neuron > means["lt3"].neuron


def test_contrast_curve_runs_end_to_end(tiny_qwen):
    harmful = prompt_group(tiny_qwen, "harmful", ROWS[:2], 0, SITE, batch_size=2)
    harmless = prompt_group(tiny_qwen, "harmless", ROWS[1:], 0, SITE, batch_size=2)
    curve, ranking, target = contrast_curve(Pool.of(tiny_qwen, SITE), harmful, harmless, SITE, 20, 0, "cpu")
    assert len(curve.top) == len(ranking.greedy) == len(curve.random) > 0
    assert all(u.kind == "attn" or u.layer < SITE.layer for u in ranking.greedy)


def test_cumulative_inputs_sum_the_first_k_parts():
    parts = torch.arange(12.0).reshape(3, 4)
    torch.testing.assert_close(cumulative_inputs(parts, [2, 0])[1], (parts[:, 2] + parts[:, 0]).double())
