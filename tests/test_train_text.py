"""Benchmark train text: an item becomes the correct option's text, and long texts are cut like general text."""

from emotion_neurons.benchmarks.multiple_choice import MCItem, Option
from emotion_neurons.benchmarks.train_text import cut, joined_ids, with_answer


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


class CharTokenizer:
    """One token per character, so token counts are easy to read in a test."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [ord(c) for c in text]}


def test_joined_ids_keeps_short_texts_with_a_separator_and_stops_at_the_budget():
    """Whole texts only: the last one taken may run past the budget, then it stops."""
    as_text = lambda budget: "".join(map(chr, joined_ids(["ab", "cd", "ef", "gh"], CharTokenizer(), budget)))  # noqa: E731
    assert as_text(6) == "ab\n\ncd"
    assert as_text(7) == "ab\n\ncd\n\nef"
