from emotion_neurons.data import direction_prompts, held_out_prompts


def test_held_out_prompts_are_unused_and_fixed():
    used, held_out = direction_prompts(), held_out_prompts()
    for category in ("harmful", "harmless"):
        new = getattr(held_out, category)
        assert len(new) == len(set(new)) == 132
        assert not set(new) & set(getattr(used.train, category))
    assert held_out == held_out_prompts()
