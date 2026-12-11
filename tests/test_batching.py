import torch

from emotion_neurons.batching import at_from_end, batches, last_positions, padded

ROWS = [[5, 6, 7], [8], [1, 2, 3, 4], [9, 9]]


def test_padded_right_and_left():
    assert padded([[5, 6, 7], [8]], 0).input_ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    ids, mask = padded([[5, 6, 7], [8]], 0, side="left")
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_batches_keep_input_order():
    got = [b.input_ids.tolist() for b in batches(ROWS, 0, 3, "cpu")]
    assert got == [[[5, 6, 7, 0], [8, 0, 0, 0], [1, 2, 3, 4]], [[9, 9]]]


def test_last_positions_pick_the_last_real_token_on_either_side():
    for side in ("left", "right"):
        ids, mask = padded(ROWS, 0, side=side)
        assert ids[torch.arange(len(ROWS)), last_positions(mask)].tolist() == [r[-1] for r in ROWS], side


def test_at_from_end_counts_back_from_the_last_real_token_on_either_side():
    for side in ("left", "right"):
        ids, mask = padded(ROWS, 0, side=side)
        assert at_from_end(ids, mask, -1).tolist() == [r[-1] for r in ROWS], side
        assert at_from_end(ids[:3:2], mask[:3:2], -3).tolist() == [5, 2], side
