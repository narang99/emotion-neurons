import torch

from emotion_neurons.neuron_input import NeuronRead, NeuronSite, capture, cumulative_inputs, pool_shift
from emotion_neurons.sparse import KINDS, writer_weights

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
SITE = NeuronSite(layer=2, index=7, from_end=-2)


def test_resid_mid_is_the_embedding_plus_every_pool_unit_write(tiny_qwen):
    """resid_mid of layer L: the embedding, MLP writes of layers 0 to L - 1 and attention writes of layers 0 to L."""
    c = capture(tiny_qwen, ROWS, 0, SITE, batch_size=2)
    assert c.acts["mlp"].shape == (3, 3, 48) and c.acts["attn"].shape == (3, 3, 32)
    acts = {kind: c.acts[kind].double().clone() for kind in KINDS}
    acts["mlp"][:, SITE.layer] = 0
    W = {kind: writer_weights(tiny_qwen, kind, SITE.layer + 1).double() for kind in KINDS}
    writes = sum(torch.einsum("plu,dlu->pd", acts[kind], W[kind]) for kind in KINDS)
    with torch.no_grad():
        embedding = torch.stack([tiny_qwen.get_input_embeddings()(torch.tensor(r))[len(r) - 2] for r in ROWS]).double()
    torch.testing.assert_close(c.resid_mid, embedding + writes, atol=1e-5, rtol=1e-5)


def test_neuron_read_matches_the_captured_activation(tiny_qwen):
    c = capture(tiny_qwen, ROWS, 0, SITE, batch_size=2)
    read = NeuronRead.of(tiny_qwen, SITE)
    torch.testing.assert_close(read.activation(c.resid_mid), c.neuron(SITE), atol=1e-5, rtol=1e-5)


def test_pool_shift_zeroes_the_neurons_own_mlp(tiny_qwen):
    c = capture(tiny_qwen, ROWS, 0, SITE, batch_size=2)
    shift = pool_shift(c, capture(tiny_qwen, ROWS[::-1], 0, SITE, batch_size=2), SITE)
    assert (shift["mlp"][SITE.layer] == 0).all() and shift["mlp"][0].abs().sum() > 0


def test_cumulative_inputs_sum_the_first_k_parts():
    parts = torch.arange(12.0).reshape(3, 4)
    torch.testing.assert_close(cumulative_inputs(parts, [2, 0])[1], (parts[:, 2] + parts[:, 0]).double())


def test_neuron_curve_runs_end_to_end(tiny_qwen, monkeypatch):
    from types import SimpleNamespace

    from emotion_neurons import neuron_input
    from emotion_neurons.data import Split

    tokenizer = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(neuron_input, "load", lambda *_: (tiny_qwen, tokenizer))
    monkeypatch.setattr(neuron_input, "prompt_rows", lambda _tok, texts: [ROWS[int(t)] for t in texts])
    split = Split(harmful=["0", "1"], harmless=["2", "1"])
    curve, ranking, target = neuron_input.neuron_curve(None, "cpu", split, SITE, steps=20, seed=0, batch_size=2)
    assert len(curve.top) == len(ranking.greedy) == len(curve.random) > 0
    assert all(u.kind == "attn" or u.layer < SITE.layer for u in ranking.greedy)
    assert curve.recompute_error < 1e-5
