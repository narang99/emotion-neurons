import torch

from emotion_neurons.batching import padded
from emotion_neurons.medians import SKIP_FIRST, key, load_medians, save_medians, set_to_median, unit_medians
from emotion_neurons.model import resid_pre
from emotion_neurons.sparse import Unit, projection

UNITS = [Unit("mlp", 1, 40, 0.5), Unit("attn", 0, 7, -1.0), Unit("mlp", 1, 3, 2.0)]
ROWS = [[1, 5, 9, 13, 17, 21, 30], [2, 4, 6, 8, 10, 12], [3, 3, 7]]


def unit_acts(model, unit: Unit, rows: list[list[int]]) -> list[torch.Tensor]:
    """One unit's activations on each row, run alone without padding."""
    seen = []
    handle = projection(model, unit.kind, unit.layer).register_forward_pre_hook(lambda m, a: seen.append(a[0][0, :, unit.index]))
    for row in rows:
        resid_pre(model, unit.layer + 1, padded([row], 0))
    handle.remove()
    return seen


def test_medians_match_unpadded_passes_without_the_first_tokens(tiny_qwen):
    medians = unit_medians(tiny_qwen, UNITS, ROWS, 0, batch_size=2)
    for unit in UNITS:
        kept = torch.cat([a[SKIP_FIRST:] for a in unit_acts(tiny_qwen, unit, ROWS)])
        assert len(kept) == 3 + 2
        torch.testing.assert_close(medians[key(unit)], float(kept.sort().values[2]), atol=1e-5, rtol=1e-5)


def test_set_to_median_moves_the_stream_by_each_units_change(tiny_qwen):
    """In the last hooked layer, ablation changes the layer's output by `(median - a) w` for each unit."""
    units = [u for u in UNITS if u.kind == "mlp"]
    medians = {key(u): 0.25 * (i + 1) for i, u in enumerate(units)}
    batch = padded([ROWS[0]], 0)
    plain = resid_pre(tiny_qwen, 2, batch)[0]
    W = projection(tiny_qwen, "mlp", 1).weight
    expected = plain + sum(
        (medians[key(u)] - unit_acts(tiny_qwen, u, ROWS[:1])[0])[:, None] * W[:, u.index].detach() for u in units
    )
    with set_to_median(tiny_qwen, units, medians):
        torch.testing.assert_close(resid_pre(tiny_qwen, 2, batch)[0], expected)
    assert torch.equal(resid_pre(tiny_qwen, 2, batch)[0], plain)


def test_medians_round_trip_through_csv(tmp_path):
    medians = {("mlp", 21, 9986): -0.012345678901234, ("attn", 0, 7): 1e-9}
    save_medians(medians, tmp_path / "medians.csv")
    assert load_medians(tmp_path / "medians.csv") == medians
