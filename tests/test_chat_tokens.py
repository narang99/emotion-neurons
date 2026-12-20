import torch

from emotion_neurons.batching import padded
from emotion_neurons.chat_tokens import last_tokens, matched, picked_means, read_chat, sinks
from emotion_neurons.neuron_input import Hooked, NeuronSite

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
SITE = NeuronSite(layer=2, index=7, from_end=-2)


def test_last_tokens_keep_reading_order():
    batch = padded(ROWS, 0)
    assert last_tokens(batch.input_ids, batch.attention_mask, 2).tolist() == [[13, 17], [4, 6], [7, 11]]


def test_picked_means_average_the_chosen_examples(tiny_qwen):
    keep = torch.tensor([[True, False], [False, True], [True, True]])
    means, examples = picked_means(tiny_qwen, "x", ROWS, keep, 0, SITE, batch_size=2)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0))
    prompt, column = [0, 1, 2, 2], [3, 2, 2, 3]
    torch.testing.assert_close(examples, resid_mid[prompt, column].float())
    torch.testing.assert_close(means.resid_mid, resid_mid[prompt, column].double().mean(0))
    torch.testing.assert_close(means.acts["attn"], acts["attn"][prompt, column].double().mean(0))
    read = read_chat(tiny_qwen, ROWS, 0, SITE, 2, batch_size=2)
    assert abs(float(read.neuron[keep].mean()) - means.neuron) < 1e-6


def test_matched_draws_equal_counts_per_token():
    generator = torch.Generator().manual_seed(0)
    extreme, middle = torch.rand(50, 3, generator=generator) < 0.8, torch.rand(400, 3, generator=generator) < 0.05
    middle[:, 2] = False
    a, b = matched(extreme, middle, seed=0)
    counts = torch.minimum(extreme.sum(0), middle.sum(0))
    assert torch.equal(a.sum(0), counts) and torch.equal(b.sum(0), counts) and counts[2] == 0
    assert not (a & ~extreme).any() and not (b & ~middle).any()


def test_sinks_are_the_long_tokens():
    assert sinks(torch.tensor([[1.0, 1.2, 50.0, 0.9]]).repeat(3, 1)).tolist() == [False, False, True, False]
