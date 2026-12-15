import torch

from emotion_neurons.benchmarks import continuation_log_probs, last_number, letter_scores, map_by_length

CONTEXTS = [[1, 5, 9, 13, 17], [2, 4, 6], [3, 3, 7, 11]]
CONTINUATIONS = [[8], [10, 12, 14], [20, 21]]


def test_continuation_log_probs_match_unpadded_passes(tiny_qwen):
    got = continuation_log_probs(tiny_qwen, CONTEXTS, CONTINUATIONS, 0, batch_size=2)
    for value, context, continuation in zip(got, CONTEXTS, CONTINUATIONS, strict=True):
        with torch.no_grad():
            log_probs = tiny_qwen(torch.tensor([context + continuation])).logits[0].log_softmax(-1)
        expected = sum(log_probs[len(context) - 1 + i, token] for i, token in enumerate(continuation))
        torch.testing.assert_close(value, float(expected), atol=1e-4, rtol=1e-4)


def test_letter_scores_match_unpadded_passes(tiny_qwen):
    got = letter_scores(tiny_qwen, CONTEXTS, [30, 31], 0, batch_size=2)
    for scores, context in zip(got, CONTEXTS, strict=True):
        with torch.no_grad():
            expected = tiny_qwen(torch.tensor([context])).logits[0, -1, [30, 31]]
        torch.testing.assert_close(torch.tensor(scores), expected, atol=1e-4, rtol=1e-4)


def test_map_by_length_returns_results_in_input_order():
    rows = [[1], [2, 2, 2], [3, 3], [4, 4, 4, 4]]
    assert map_by_length(rows, lambda batch, picked: [(i, rows[i]) for i in picked], 0, 3, "cpu") == list(enumerate(rows))


def test_last_number_reads_the_answer_before_a_new_question():
    assert last_number("9 * 2 = 18 dollars.\n#### 18\n\nQuestion: 5 apples") == "18"
    assert last_number("It costs $1,000.") == "1000"
    assert last_number("none") is None
