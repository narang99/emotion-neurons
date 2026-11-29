"""Benchmark train text: an item becomes the correct option's text, and long texts are cut like general text."""

from emotion_neurons.benchmarks.multiple_choice import MCItem, Option
from emotion_neurons.benchmarks.train_text import cut, with_answer


def test_with_answer_is_the_correct_options_context_and_continuation():
    item = MCItem(
        options=[Option("Question: What causes sound?\nAnswer:", f" {t}") for t in ("sunlight", "vibrations")], answer=1
    )
    assert with_answer(item) == "Question: What causes sound?\nAnswer: vibrations"


def test_with_answer_keeps_a_per_option_context():
    """WinoGrande: the context differs per option, the continuation is shared."""
    item = MCItem(options=[Option("so Sarah", " got the easier cases."), Option("so Maria", " got the easier cases.")], answer=1)
    assert with_answer(item) == "so Maria got the easier cases."


def test_cut_makes_full_windows_and_drops_a_short_tail():
    ids = list(range(10))
    assert cut(ids, window=4, min_window=3) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert cut(ids, window=4, min_window=2) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
