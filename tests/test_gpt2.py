import torch

from emotion_neurons.batching import padded
from emotion_neurons.model import decoder_layers
from emotion_neurons.neuron_input import GeluRead, Hooked, NeuronRead, NeuronSite, Pool, contrast_curve, span_group
from emotion_neurons.sparse import KINDS, write_columns, writer_weights

ROWS = [[1, 5, 9, 13, 17, 21, 2], [2, 4, 6, 8, 10, 12], [3, 3, 7, 11, 15, 19, 23, 27]]
SITE = NeuronSite(layer=2, index=7, from_end=-1)


def test_write_columns_are_what_the_projection_writes(tiny_gpt2):
    """Conv1D computes x @ W + b, so column n of the transposed weight is unit n's write."""
    proj = decoder_layers(tiny_gpt2)[1].mlp.c_proj
    x = torch.zeros(1, 128)
    x[0, 5] = 1.0
    with torch.no_grad():
        written = proj(x)[0] - proj.bias
    torch.testing.assert_close(written, write_columns(tiny_gpt2, "mlp", 1)[:, 5])


def test_resid_mid_is_the_embedding_plus_every_write_and_bias(tiny_gpt2):
    """resid_mid of layer L: token and position embeddings, MLP writes of layers 0 to L - 1, attention writes of 0 to L."""
    batch = padded(ROWS, 0)
    with Hooked(tiny_gpt2, SITE) as hooked:
        resid_mid, acts = hooked.run(batch)
    assert acts["mlp"].shape == (3, 8, 3, 128) and acts["attn"].shape == (3, 8, 3, 32)
    acts = {kind: acts[kind].double().clone() for kind in KINDS}
    acts["mlp"][:, :, SITE.layer] = 0
    W = {kind: writer_weights(tiny_gpt2, kind, SITE.layer + 1).double() for kind in KINDS}
    writes = sum(torch.einsum("pslu,dlu->psd", acts[kind], W[kind]) for kind in KINDS)
    blocks = decoder_layers(tiny_gpt2)
    biases = sum(blocks[i].mlp.c_proj.bias for i in range(SITE.layer)) + sum(
        blocks[i].attn.c_proj.bias for i in range(SITE.layer + 1)
    )
    with torch.no_grad():
        positions = torch.arange(batch.input_ids.shape[1])
        embedding = tiny_gpt2.transformer.wte(batch.input_ids) + tiny_gpt2.transformer.wpe(positions)
        expected = embedding.double() + writes + biases.double()
    torch.testing.assert_close(resid_mid.double(), expected, atol=1e-5, rtol=1e-5)


def test_gelu_read_matches_the_captured_activation(tiny_gpt2):
    with Hooked(tiny_gpt2, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0))
    read = NeuronRead.of(tiny_gpt2, SITE)
    assert isinstance(read, GeluRead)
    torch.testing.assert_close(
        read.activation(resid_mid.reshape(-1, 32)), acts["mlp"][:, :, SITE.layer, SITE.index].reshape(-1).double()
    )


def test_span_group_counts_tokens_from_first_on(tiny_gpt2):
    means, rows = span_group(tiny_gpt2, "x", ROWS, 0, SITE, first=3, batch_size=2)
    with Hooked(tiny_gpt2, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0))
    counted = [resid_mid[i, 3 : len(r)] for i, r in enumerate(ROWS)]
    assert means.n == sum(len(r) - 3 for r in ROWS)
    # span_group runs batches of 2, the reference one batch of 3: other padding widths round fp32 differently
    close = dict(atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(means.resid_mid, torch.cat(counted).double().mean(0), **close)
    torch.testing.assert_close(rows.mean(torch.arange(3)), means.resid_mid)
    torch.testing.assert_close(rows.resid_mid[1], counted[1].double().sum(0), **close)


def test_contrast_curve_runs_on_gpt2(tiny_gpt2):
    high, _ = span_group(tiny_gpt2, "high", ROWS[:2], 0, SITE, first=2, batch_size=2)
    low, _ = span_group(tiny_gpt2, "low", ROWS[1:], 0, SITE, first=2, batch_size=2)
    curve, ranking, target = contrast_curve(Pool.of(tiny_gpt2, SITE), high, low, SITE, 20, 0, "cpu")
    assert len(curve.top) == len(ranking.greedy) > 0
    assert all(u.kind == "attn" or u.layer < SITE.layer for u in ranking.greedy)
