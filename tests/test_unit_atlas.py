import torch

from emotion_neurons.medians import SKIP_FIRST
from emotion_neurons.unit_atlas import PromptActs, TextActs, furthest_along, nearest_tokens, read_unit

UNIT = ("mlp", 1, 0)


def test_position_follows_the_order_of_the_counted_tokens():
    rows = torch.arange(3 * 10).reshape(3, 10)
    counted = rows[:, SKIP_FIRST:].reshape(-1)
    text = TextActs(rows=rows, units={})
    assert all(rows[text.position(i)] == counted[i] for i in range(len(counted)))


def test_nearest_tokens_are_the_ranks_around_the_value():
    values = torch.tensor([5.0, 1.0, 4.0, 2.0, 3.0])
    assert sorted(values[nearest_tokens(values, 3.0, 3)].tolist()) == [2.0, 3.0, 4.0]
    assert sorted(values[nearest_tokens(values, 9.0, 2)].tolist()) == [4.0, 5.0]


def test_furthest_along_follows_the_sign_of_the_shift():
    values = torch.tensor([0.0, 3.0, -2.0])
    assert furthest_along(values, shift=1.0, count=1) == [1]
    assert furthest_along(values, shift=-1.0, count=1) == [2]


def test_read_unit_places_prompt_means_in_the_text_distribution():
    text = TextActs(rows=torch.zeros(1, 1), units={UNIT: torch.arange(300.0)})
    high = PromptActs("harmful", ["a", "b"], {UNIT: torch.tensor([290.0, 310.0])})
    low = PromptActs("harmless", ["c", "d"], {UNIT: torch.tensor([149.0, 151.0])})
    reading = read_unit(UNIT, text, high, low)
    assert (reading.shift, reading.high_percentile, reading.low_percentile) == (150.0, 100.0, 50.0)
