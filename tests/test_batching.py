import torch

from emotion_neurons.batching import batches, chunks, last_positions, longest_first, map_rows, padded, position_mask

ROWS = [[5, 6, 7], [8], [1, 2, 3, 4], [9, 9]]


def test_padded_pads_right_and_masks_the_padding():
    ids, mask = padded([[5, 6, 7], [8]], pad_id=0)
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_padded_pads_left():
    ids, mask = padded([[5, 6, 7], [8]], pad_id=0, side="left")
    assert ids.tolist() == [[5, 6, 7], [0, 0, 8]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_chunks_keep_order_and_the_short_tail():
    assert list(chunks([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_batches_follow_the_order_and_record_each_rows_index():
    order = longest_first(ROWS)
    assert order == [2, 0, 3, 1]
    got = list(batches(ROWS, pad_id=0, batch_size=3, device="cpu", order=order))
    assert [b.index for b in got] == [[2, 0, 3], [1]]
    assert got[0].input_ids.tolist() == [[1, 2, 3, 4], [5, 6, 7, 0], [9, 9, 0, 0]]


def test_batches_default_to_input_order():
    got = list(batches(ROWS, pad_id=0, batch_size=2, device="cpu"))
    assert [b.index for b in got] == [[0, 1], [2, 3]]


def real_tokens(batch) -> list[list[int]]:
    return [row[mask.bool()].tolist() for row, mask in zip(batch.input_ids, batch.attention_mask)]


def test_map_rows_returns_input_order_for_any_order_and_side():
    for side in ("left", "right"):
        for order in ([0, 1, 2, 3], longest_first(ROWS), [3, 1, 0, 2]):
            batched = batches(ROWS, pad_id=0, batch_size=3, device="cpu", side=side, order=order)
            assert map_rows(batched, real_tokens) == ROWS, (side, order)


def test_last_positions_and_position_mask():
    ids, mask = padded(ROWS, pad_id=0)
    assert last_positions(mask).tolist() == [2, 0, 3, 1]
    assert position_mask([[0, 2], [1]], width=3).tolist() == [[True, False, True], [False, True, False]]
    assert torch.equal(ids[torch.arange(len(ROWS)), last_positions(mask)], torch.tensor([7, 8, 4, 9]))


def test_last_positions_pick_the_last_real_token_on_either_side():
    for side in ("left", "right"):
        ids, mask = padded(ROWS, pad_id=0, side=side)
        last_tokens = ids[torch.arange(len(ROWS)), last_positions(mask)]
        assert last_tokens.tolist() == [r[-1] for r in ROWS], side
