import torch

from emotion_neurons.batching import padded
from emotion_neurons.chat_tokens import chat_token_means, last_tokens, match_counts, neuron_at_chat_tokens, split
from emotion_neurons.neuron_input import Hooked, NeuronSite

ROWS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
SITE = NeuronSite(layer=2, index=7, from_end=-2)


def test_last_tokens_keep_reading_order():
    batch = padded(ROWS, 0)
    assert last_tokens(batch.input_ids, batch.attention_mask, 2).tolist() == [[13, 17], [4, 6], [7, 11]]


def test_split_takes_the_bottom_and_the_middle_of_the_text_distribution():
    text = torch.arange(1001.0)
    extreme, middle = split(torch.tensor([[0.0, 2.0]]), torch.tensor([[449.0, 500.0, 551.0]]), text)
    assert extreme.tolist() == [[True, False]] and middle.tolist() == [[False, True, False]]


def test_match_counts_keeps_the_smaller_count_of_every_token():
    generator = torch.Generator().manual_seed(0)
    extreme, middle = torch.rand(50, 3, generator=generator) < 0.8, torch.rand(400, 3, generator=generator) < 0.05
    middle[:, 2] = False
    kept_extreme, kept_middle = match_counts(extreme, middle, seed=0)
    counts = torch.minimum(extreme.sum(0), middle.sum(0))
    assert torch.equal(kept_extreme.sum(0), counts) and torch.equal(kept_middle.sum(0), counts) and counts[2] == 0
    assert not (kept_extreme & ~extreme).any() and not (kept_middle & ~middle).any()


def test_chat_token_means_average_the_kept_tokens(tiny_qwen):
    keep = torch.tensor([[True, False], [False, True], [True, True]])
    means = chat_token_means(tiny_qwen, "x", ROWS, keep, 0, SITE, batch_size=2)
    with Hooked(tiny_qwen, SITE) as hooked:
        resid_mid, acts = hooked.run(padded(ROWS, 0), lambda x: x)
    prompt, position = [0, 1, 2, 2], [3, 2, 2, 3]
    torch.testing.assert_close(means.resid_mid, resid_mid[prompt, position].double().mean(0))
    torch.testing.assert_close(means.acts["attn"], acts["attn"][prompt, position].double().mean(0))
    neuron = neuron_at_chat_tokens(tiny_qwen, ROWS, 2, 0, SITE, batch_size=2)
    assert abs(float(neuron[keep].mean()) - means.neuron) < 1e-6
