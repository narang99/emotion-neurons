import copy

import torch

from emotion_neurons.batching import padded
from emotion_neurons.restoring import firing_as, matched_controls, read_firing


def test_only_the_chosen_units_take_the_other_models_values(tiny_qwen):
    other = copy.deepcopy(tiny_qwen)
    with torch.no_grad():
        for p in other.parameters():
            p.mul_(0.9)
    batch = padded([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10]], 0, "left")
    units = [("mlp", 0, 5), ("mlp", 1, 7), ("attn", 1, 3)]
    wanted, rest = read_firing(tiny_qwen, batch, units, 3), [("mlp", 0, 6), ("attn", 0, 1)]
    own, untouched = read_firing(other, batch, units, 3), read_firing(other, batch, rest, 3)
    with firing_as(other, wanted):
        # hooks run in order, so this reads the replaced values
        seen, still = read_firing(other, batch, units, 3), read_firing(other, batch, rest, 3)
    for where in wanted:
        torch.testing.assert_close(seen[where][1], wanted[where][1])
        assert not torch.allclose(own[where][1], wanted[where][1])
    for where in untouched:
        torch.testing.assert_close(still[where][1], untouched[where][1])


def test_own_values_change_no_logits(tiny_qwen):
    batch = padded([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10]], 0, "left")
    run = lambda: tiny_qwen(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits[:, -1]  # noqa: E731
    with torch.no_grad():
        plain = run()
        with firing_as(tiny_qwen, read_firing(tiny_qwen, batch, [("mlp", 1, 7), ("attn", 0, 3)], 3)):
            torch.testing.assert_close(run(), plain)


def test_controls_share_kind_and_layer_and_are_used_once(tiny_qwen):
    units = [("mlp", 1, 4), ("mlp", 1, 9), ("attn", 2, 0)]
    controls = matched_controls(tiny_qwen, units)
    assert [c[:2] for c in controls] == [u[:2] for u in units]
    assert len(set(controls) | set(units)) == 6
