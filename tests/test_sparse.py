import torch

from emotion_neurons.sparse import Ranking, capture, columns, greedy, pool_blocks, unit_name

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]


def test_site_is_the_embedding_plus_every_pool_unit_write(tiny_qwen):
    """Pre-norm with no biases: the residual stream entering layer L is the embedding plus each unit's activation
    times its column, over the MLP neurons and attention writers of layers 0 to L - 1."""
    blocks = pool_blocks(tiny_qwen, 2)
    resid, acts = capture(tiny_qwen, ROWS, 0, blocks, site_layer=2, position=-2, batch_size=2)
    W = columns(tiny_qwen, blocks, torch.arange(acts.shape[1])).double()
    with torch.no_grad():
        embedding = torch.stack([tiny_qwen.get_input_embeddings()(torch.tensor(r))[len(r) - 2] for r in ROWS]).double()
    torch.testing.assert_close(resid, embedding + acts.double() @ W.T, atol=1e-5, rtol=1e-5)


def test_unit_names_follow_the_block_layout(tiny_qwen):
    blocks = pool_blocks(tiny_qwen, 2)
    assert [b.width for b in blocks] == [48, 32, 48, 32]
    assert unit_name(0, blocks) == "mlp L0 #0"
    assert unit_name(48, blocks) == "attn L0 #0"
    assert unit_name(48 + 32 + 40, blocks) == "mlp L1 #40"


def test_greedy_rebuilds_a_target_made_of_two_parts():
    parts = torch.eye(4)[:, [0, 1, 2]] * torch.tensor([3.0, 1.0, 0.5])
    order, rebuilt = greedy(parts, torch.tensor([3.0, 0.0, 0.5, 0.0]), steps=10)
    assert order.tolist() == [0, 2]
    assert rebuilt[-1] == 1.0


def test_ranking_round_trips(tmp_path, tiny_qwen):
    ranking = Ranking(
        direction=torch.randn(32),
        greedy=torch.tensor([3, 1]),
        rebuilt=torch.tensor([0.5, 0.7], dtype=torch.float64),
        random=torch.tensor([7, 0, 2]),
        shift=torch.randn(160),
        blocks=pool_blocks(tiny_qwen, 2),
    )
    ranking.save(tmp_path / "s.safetensors")
    loaded = Ranking.load(tmp_path / "s.safetensors")
    assert loaded.blocks == ranking.blocks
    assert loaded.units("random", 2).tolist() == [7, 0]
