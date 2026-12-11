import torch

from emotion_neurons.direction import Site
from emotion_neurons.sparse import KINDS, Ranking, Unit, capture, flat_parts, greedy, summed_write, unit_at, writer_weights

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]


def test_site_is_the_embedding_plus_every_pool_unit_write(tiny_qwen):
    """Pre-norm with no biases: the residual stream entering layer L is the embedding plus each unit's activation
    times its column, over the MLP neurons and attention writers of layers 0 to L - 1."""
    resid, acts = capture(tiny_qwen, ROWS, 0, Site(layer=2, from_end=-2), batch_size=2)
    assert acts["mlp"].shape == (3, 2, 48) and acts["attn"].shape == (3, 2, 32)
    writes = sum(torch.einsum("plu,dlu->pd", acts[kind].double(), writer_weights(tiny_qwen, kind, 2).double()) for kind in KINDS)
    with torch.no_grad():
        embedding = torch.stack([tiny_qwen.get_input_embeddings()(torch.tensor(r))[len(r) - 2] for r in ROWS]).double()
    torch.testing.assert_close(resid, embedding + writes, atol=1e-5, rtol=1e-5)


SHIFT = {"mlp": torch.randn(2, 48, dtype=torch.float64), "attn": torch.randn(2, 32, dtype=torch.float64)}


def test_unit_at_inverts_the_flat_order():
    assert [unit_at(i, SHIFT).name for i in (0, 48, 50, 48 + 32 + 40)] == ["mlp L0 #0", "attn L0 #0", "attn L0 #2", "mlp L1 #40"]
    assert unit_at(50, SHIFT).shift == float(SHIFT["attn"][0, 2])


def test_flat_parts_and_unit_at_agree_on_every_column(tiny_qwen):
    W = {kind: writer_weights(tiny_qwen, kind, 2) for kind in KINDS}
    parts = flat_parts(W, SHIFT, "cpu")
    for i in (0, 47, 48, 79, 80, 159):
        u = unit_at(i, SHIFT)
        torch.testing.assert_close(parts[:, i], (W[u.kind][:, u.layer, u.index].double() * u.shift).float())


def test_summed_write_adds_the_units_parts(tiny_qwen):
    W = {kind: writer_weights(tiny_qwen, kind, 2) for kind in KINDS}
    picked = [5, 60, 100, 159]
    expected = flat_parts(W, SHIFT, "cpu").double()[:, picked].sum(1)
    torch.testing.assert_close(summed_write(tiny_qwen, [unit_at(i, SHIFT) for i in picked]), expected, atol=1e-6, rtol=1e-6)


def test_greedy_rebuilds_a_target_made_of_two_parts():
    parts = torch.eye(4)[:, [0, 1, 2]] * torch.tensor([3.0, 1.0, 0.5])
    order, rebuilt = greedy(parts, torch.tensor([3.0, 0.0, 0.5, 0.0]), steps=10)
    assert order.tolist() == [0, 2]
    assert rebuilt[-1] == 1.0


def test_ranking_round_trips_through_csv(tmp_path):
    ranking = Ranking(
        greedy=[Unit("mlp", 21, 9986, 0.8412345678901234), Unit("attn", 9, 1328, -0.51)],
        rebuilt=[0.07123456789, 0.118],
        random=[Unit("attn", 0, 7, 0.0), Unit("mlp", 3, 2, 1e-9), Unit("mlp", 1, 1, 2.0)],
    )
    ranking.save(tmp_path / "sparse.csv")
    assert Ranking.load(tmp_path / "sparse.csv") == ranking
    assert [u.name for u in ranking.top("random", 2)] == ["attn L0 #7", "mlp L3 #2"]
