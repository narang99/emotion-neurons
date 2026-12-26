import copy

import pytest
import torch

from emotion_neurons import safety_scalars
from emotion_neurons.safety_scalars import (
    COMPONENTS,
    ScalarConfig,
    find_scalars,
    load_mask,
    matrix,
    packed,
    save_masks,
    snip_scores,
    top_mask,
    zero_scalars,
)

EXAMPLES = [{"ids": [1, 5, 9, 13, 17], "prompt": 2}, {"ids": [2, 4, 6, 8], "prompt": 1}, {"ids": [3, 3, 7, 11], "prompt": 3}]


@pytest.fixture
def model(tiny_qwen, monkeypatch):
    def batch(_tokenizer, pairs, _device):
        ids = torch.tensor([pairs[0]["ids"]])
        labels = ids.clone()
        labels[:, : pairs[0]["prompt"]] = -100
        return {"input_ids": ids, "labels": labels}

    monkeypatch.setattr(safety_scalars, "chat_batch", batch)
    return copy.deepcopy(tiny_qwen)


def test_scores_are_the_weight_times_the_summed_absolute_gradients(model):
    key = (1, "down")
    score = snip_scores(model, None, EXAMPLES, [key, (0, "q")])[key]
    W = matrix(model, key).requires_grad_(True)
    grads = [torch.autograd.grad(model(**safety_scalars.chat_batch(None, [e], None)).loss, W)[0] for e in EXAMPLES]
    torch.testing.assert_close(score, W.detach().abs() * sum(g.abs() for g in grads))


def test_top_mask_marks_the_highest_entries():
    assert top_mask(torch.tensor([[1.0, 5.0], [4.0, 2.0]]), 0.5).tolist() == [[False, True], [True, False]]


def test_the_grouping_of_layers_does_not_change_the_scalars(model):
    def found(layers_at_once):
        cfg = ScalarConfig(safety_top=0.2, utility_top=0.2, layers_at_once=layers_at_once)
        return dict(find_scalars(model, None, EXAMPLES[:1], EXAMPLES[1:], cfg))

    one, three = found(1), found(3)
    assert len(one) == 3 * len(COMPONENTS) and one.keys() == three.keys()
    assert all(torch.equal(one[key], three[key]) for key in one)


def test_zeroing_from_the_saved_mask_changes_exactly_the_selected_scalars(model, tmp_path):
    cfg = ScalarConfig(safety_top=0.2, utility_top=0.2)
    masks = dict(find_scalars(model, None, EXAMPLES[:1], EXAMPLES[1:], cfg))
    before = {key: matrix(model, key).detach().clone() for key in masks}
    path = tmp_path / "masks.safetensors"
    save_masks({key: packed(mask) for key, mask in masks.items()}, path)
    assert zero_scalars(model, path) == sum(int(m.sum()) for m in masks.values()) > 0
    for key, mask in masks.items():
        assert torch.equal(load_mask(path, key, mask.shape), mask)
        assert torch.equal(matrix(model, key), before[key].masked_fill(mask, 0))


def test_neuron_scalars_count_each_neurons_rows_and_column(model, tmp_path):
    cfg = ScalarConfig(safety_top=0.2, utility_top=0.2)
    masks = dict(find_scalars(model, None, EXAMPLES[:1], EXAMPLES[1:], cfg))
    path = tmp_path / "masks.safetensors"
    save_masks({key: packed(mask) for key, mask in masks.items()}, path)
    hidden, intermediate = 32, 48
    counts = safety_scalars.mlp_neuron_scalars(path, 1, hidden, intermediate)
    for n in (0, 7, intermediate - 1):
        assert counts["gate"][n] == masks[1, "gate"][n].sum() and counts["up"][n] == masks[1, "up"][n].sum()
        assert counts["down"][n] == masks[1, "down"][:, n].sum()
    assert safety_scalars.attn_writer_scalars(path, 2, hidden)[5] == masks[2, "o"][:, 5].sum()
