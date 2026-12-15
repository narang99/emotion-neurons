import torch

from emotion_neurons.ranges import rows_of
from emotion_neurons.sparse import projection


def test_row_of_a_unit(tiny_qwen):
    key = ("mlp", 1, 3)
    intact = torch.arange(1000, dtype=torch.float32)
    means = {c: {"mlp": torch.full((3, 48), v)} for c, v in (("harmful", 400.0), ("harmless", 50.0))}
    r = torch.zeros(32)
    r[5] = 2.0
    (row,) = rows_of("s50", tiny_qwen, {key: intact / 2}, {key: intact}, means, r)
    assert (row.p50, row.harmful, row.harmless) == (999 / 4, 400, 50)
    assert abs(row.harmful_percentile - 80) < 0.11 and abs(row.harmful_intact_percentile - 40) < 0.11
    assert abs(row.along_r - float(projection(tiny_qwen, "mlp", 1).weight[5, 3])) < 1e-7
