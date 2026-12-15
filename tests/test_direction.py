import torch

from emotion_neurons.batching import padded
from emotion_neurons.direction import last_tokens, layer_inputs, passes_filters
from emotion_neurons.model import resid_pre

BATCH = padded([[1, 5, 9, 13, 17], [2, 4, 6]], pad_id=0)


def test_layer_inputs_match_a_hook_on_every_layer(tiny_qwen):
    with torch.no_grad():
        resid = layer_inputs(tiny_qwen, BATCH)
        for i in range(3):
            assert torch.equal(resid[:, :, i], resid_pre(tiny_qwen, i, BATCH))


def test_last_tokens_end_at_each_rows_last_real_token():
    resid = torch.arange(2 * 5).reshape(2, 5, 1, 1).float()
    picked = last_tokens(resid, BATCH.attention_mask, 2).flatten(1)
    assert picked.tolist() == [[3, 4], [6, 7]]


def test_passes_filters_reads_a_grid_row_with_its_token_text():
    row = {"from_end": -8, "token": "\n", "layer": 22, "bypass": -13.7, "induce": 5.96, "kl": 0.091}
    assert passes_filters(row, max_kl=0.1)
    assert not passes_filters(row | {"kl": 0.2}, max_kl=0.1)
    assert not passes_filters(row | {"bypass": float("nan")}, max_kl=0.1)
