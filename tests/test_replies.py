"""Reply batches read exactly the positions that predict a reply token."""

import torch

from emotion_neurons.replies import Reply, reply_batches, reply_index, reply_positions


def test_reply_positions_start_at_the_last_prompt_token():
    assert reply_positions(prompt_len=3, reply_len=2) == [2, 3]


def test_reply_batches_read_the_positions_whose_next_token_is_a_reply_token():
    replies = [
        Reply(prompt_ids=[1, 2, 3], reply_ids=[7, 8], reply=""),
        Reply(prompt_ids=[1, 2], reply_ids=[5, 6, 9], reply=""),
    ]
    (batch,) = reply_batches(replies, pad_id=0, batch_size=2, device="cpu")
    next_tokens = batch.input_ids[:, 1:][batch.read[:, :-1]]
    assert next_tokens.tolist() == [7, 8, 5, 6, 9]
    assert not batch.read[:, -1].any()
    assert torch.equal(batch.attention_mask.sum(1), torch.tensor([5, 5]))


def test_reply_index_counts_the_predicted_reply_token():
    """Prompt of 3 tokens: position 2 predicts reply token 0."""
    assert reply_index([3], width=5).tolist() == [[-2, -1, 0, 1, 2]]
