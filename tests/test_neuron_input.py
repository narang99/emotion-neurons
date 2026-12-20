import torch

from emotion_neurons.batching import padded
from emotion_neurons.neuron_input import Hooked, NeuronRead, NeuronSite, Weights, cumulative_sums, prompt_means, trace
from emotion_neurons.sparse import KINDS, writer_weights

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
SITE = NeuronSite(layer=2, index=7, from_end=-2)


def every_token(x):
    return x


def test_resid_mid_is_the_embedding_plus_every_pool_unit_write(tiny_qwen):
    """resid_mid of layer L: the embedding, MLP writes of layers 0 to L - 1 and attention writes of layers 0 to L."""
    batch = padded(ROWS, 0)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(batch, every_token)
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
        resid_mid, acts = hooked.run(padded(ROWS, 0), every_token)
    read = NeuronRead.of(tiny_qwen, SITE)
    captured = acts["mlp"][:, :, SITE.layer, SITE.index]
    torch.testing.assert_close(read.activation(resid_mid.reshape(-1, 32)), captured.reshape(-1).double())


def test_prompt_means_read_one_token_per_prompt(tiny_qwen):
    means = prompt_means(tiny_qwen, "x", ROWS, 0, SITE, batch_size=2)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0), every_token)
    at = [len(row) - 2 for row in ROWS]
    torch.testing.assert_close(means.resid_mid, resid_mid[range(3), at].double().mean(0))
    torch.testing.assert_close(means.acts["attn"], acts["attn"][range(3), at].double().mean(0))
    assert means.n == 3


def test_trace_runs_end_to_end(tiny_qwen):
    harmful = prompt_means(tiny_qwen, "harmful", ROWS[:2], 0, SITE, batch_size=2)
    harmless = prompt_means(tiny_qwen, "harmless", ROWS[1:], 0, SITE, batch_size=2)
    curve, ranking, _ = trace(Weights.of(tiny_qwen, SITE), harmful, harmless, SITE, steps=20, seed=0, device="cpu")
    assert len(curve.top) == len(ranking.greedy) == len(curve.random) > 0
    assert all(unit.kind == "attn" or unit.layer < SITE.layer for unit in ranking.greedy)


def test_cumulative_sums_add_the_first_k_parts():
    parts = torch.arange(12.0).reshape(3, 4)
    torch.testing.assert_close(cumulative_sums(parts, [2, 0])[1], (parts[:, 2] + parts[:, 0]).double())
