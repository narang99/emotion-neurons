import math

import torch

from emotion_neurons.cofiring import (
    SETS,
    Collected,
    Row,
    collect,
    fire_thresholds,
    load_collected,
    match_units,
    save,
    standardized_shift,
)
from emotion_neurons.cofiring_stats import (
    average_ranks,
    cofiring,
    make_plan,
    shuffled_per_unit,
    spearman,
    summaries,
)
from emotion_neurons.direction import Site
from emotion_neurons.sparse import Unit


def test_average_ranks_share_ties():
    x = torch.tensor([[5.0], [7.0], [7.0], [9.0], [1.0]])
    assert average_ranks(x).flatten().tolist() == [2.0, 3.5, 3.5, 5.0, 1.0]


def test_spearman_of_a_copy_is_one_and_of_a_reversal_is_minus_one():
    a = torch.randn(40, 1, generator=torch.Generator().manual_seed(0))
    C = spearman(torch.cat([a, a, -a, a**3], 1))
    assert C[0, 1] == 1 and C[0, 2] == -1 and abs(C[0, 3] - 1) < 1e-12


def test_spearman_matches_pearson_on_the_ranks():
    x = torch.randint(0, 5, (30, 3), generator=torch.Generator().manual_seed(1)).float()
    ranks = average_ranks(x)
    torch.testing.assert_close(spearman(x), torch.corrcoef(ranks.T), atol=1e-12, rtol=0)


def test_a_constant_unit_has_no_correlation():
    C = spearman(torch.tensor([[1.0, 3.0], [1.0, 1.0], [1.0, 2.0]]))
    assert C[0].isnan().all() and C[:, 0].isnan().all()


def test_shuffling_keeps_each_units_firing_rate_and_breaks_the_ties_between_them():
    fired = torch.zeros(200, 4)
    fired[:100] = 1  # four units that fire on the same 100 prompts
    shuffled = shuffled_per_unit(fired, 50, torch.Generator().manual_seed(0))
    assert (shuffled.sum(1) == 100).all()
    result = cofiring(fired, 200, torch.Generator().manual_seed(0))
    assert result.share == 0.5 and result.shuffled_share.value < 0.15 and result.variance_ratio > 3


def test_units_that_always_fire_say_nothing():
    result = cofiring(torch.ones(50, 10), 20, torch.Generator().manual_seed(0))
    assert result.share == 1 and result.shuffled_share.value == 1 and result.variance_ratio is None
    assert result.rate_mean == 1 and result.variance == 0 and result.p_value == 1


def row(group: str, rank: int, index: int, kind: str = "mlp", layer: int = 0, shift: float = 1.0) -> Row:
    return Row(group, rank, kind, layer, index, shift, 0.0, math.nan)


def test_a_unit_in_two_sets_is_left_out_of_their_between_pairs_and_counted():
    rows = [row(f"set{i}", r, 10 * i + r) for i in range(SETS) for r in (1, 2, 3)]
    rows += [row(f"matched{i}", r, 100 + 10 * i + r) for i in range(SETS) for r in (1, 2, 3)]
    rows += [row("random", r, 200 + r) for r in range(1, 5)]
    rows[SETS * 0 + 1] = row("set0", 2, 11)  # set 0's second unit is set 1's first
    plan = make_plan(Collected(rows, torch.zeros(5, len(rows)), torch.zeros(len(rows))), 3, 4)
    assert plan.shared[0, 1] == 1 and plan.shared[0, 2] == 0
    rows_0, rows_1 = plan.pairs[0, 1]
    assert [rows[c].index for c in rows_0.tolist()] == [1, 3] and [rows[c].index for c in rows_1.tolist()] == [12, 13]
    assert set(plan.groups) >= {"set5", "matched3", "random0"}


def test_within_and_between_means_are_exact_on_a_planted_matrix():
    rows = [row(f"set{i}", r, 10 * i + r) for i in range(SETS) for r in (1, 2)]
    rows += [row(f"matched{i}", r, 100 + 10 * i + r) for i in range(SETS) for r in (1, 2)]
    rows += [row("random", r, 200 + r) for r in (1, 2)]
    plan = make_plan(Collected(rows, torch.zeros(3, len(rows)), torch.zeros(len(rows))), 2, 2)
    C = torch.full((len(rows), len(rows)), 0.1, dtype=torch.float64)
    for i in range(SETS):
        a = 2 * i
        C[a, a + 1] = C[a + 1, a] = 0.7
    out = summaries(C, plan)
    assert abs(out["within/set3"] - 0.7) < 1e-12 and abs(out["between/set3"] - 0.1) < 1e-12
    assert abs(out["difference/set3"] - 0.6) < 1e-12 and abs(out["excess/set3"] - 0.6) < 1e-12


def test_match_units_takes_the_closest_unused_unit_of_the_same_layer_and_skips_excluded():
    z = {"mlp": torch.tensor([[0.0, 1.0, 1.1, 1.6, 5.0]]), "attn": torch.tensor([[0.9, 3.0]])}
    shift = {k: v * 10 for k, v in z.items()}
    targets = [Unit("mlp", 0, 4, 0.0), Unit("mlp", 0, 4, 0.0), Unit("attn", 0, 1, 0.0)]
    matched = match_units(targets, [1.0, 1.0, 1.0], z, shift, excluded={("mlp", 0, 1)})
    assert [u.index for u in matched] == [2, 3, 0]
    assert [u.kind for u in matched] == ["mlp", "mlp", "attn"] and matched[0].shift == 11.0


def test_standardized_shift_is_the_gap_over_the_pooled_std():
    harmful = {"mlp": torch.tensor([[[1.0]], [[3.0]]]), "attn": torch.zeros(2, 1, 1)}
    harmless = {"mlp": torch.tensor([[[-1.0]], [[1.0]]]), "attn": torch.zeros(2, 1, 1)}
    shift, z = standardized_shift(harmful, harmless)
    assert shift["mlp"].item() == 2 and abs(z["mlp"].item() - 2 / math.sqrt(2)) < 1e-12
    assert z["attn"].isnan().all()


def test_thresholds_are_the_oriented_quantile():
    text = {("mlp", 0, 1): torch.arange(101.0), ("mlp", 0, 2): torch.arange(101.0)}
    rows = [row("set0", 1, 1, shift=1.0), row("set0", 2, 2, shift=-1.0)]
    # a unit pushed down fires at p1 of its own activations: -1 * 1.0, seen through the sign
    torch.testing.assert_close(fire_thresholds(text, rows, 0.99), torch.tensor([99.0, -1.0]))


def test_collect_on_a_tiny_model_orients_matches_and_round_trips(tiny_qwen, tmp_path):
    site = Site(layer=2, from_end=-2)

    def rows_of(n, seed):
        return [torch.randint(1, 60, (7 + i % 3,), generator=torch.Generator().manual_seed(seed + i)).tolist() for i in range(n)]

    sets = {f"set{i}": [Unit("mlp", 1, 5 * i + j, 1.0 - 2 * (j % 2)) for j in range(3)] for i in range(SETS)}
    random = [Unit("attn", 0, j, 0.5) for j in range(4)]
    train = {"harmful": rows_of(8, 0), "harmless": rows_of(8, 100)}
    collected = collect(tiny_qwen, 0, site, sets, random, train, rows_of(6, 200), rows_of(10, 300), 0.9, batch_size=4)
    assert len(collected.rows) == SETS * 3 * 2 + 4 and collected.activations.shape == (6, len(collected.rows))
    in_sets = {r.unit for r in collected.rows if r.group.startswith("set")}
    for r in collected.rows:
        if r.group.startswith("matched"):
            assert r.unit not in in_sets and r.kind == "mlp" and r.layer == 1
    again = load_collected(save_and_return(collected, tmp_path))
    assert [r[:6] for r in again.rows] == [r[:6] for r in collected.rows]
    torch.testing.assert_close(again.activations, collected.activations)


def save_and_return(collected: Collected, path):
    save(collected, path)
    return path
