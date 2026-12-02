import torch

from emotion_neurons.direction_files import DirectionCandidates, TrainMeans


def test_train_means_round_trip_in_fp64(tmp_path):
    means = TrainMeans(
        of={"harmful": torch.randn(5, 3, 8, dtype=torch.float64), "harmless": torch.randn(5, 3, 8, dtype=torch.float64)}
    )
    means.save(tmp_path / "run")
    loaded = TrainMeans.load(tmp_path / "run")
    assert loaded.of.keys() == means.of.keys()
    assert all(torch.equal(loaded.of[c], means.of[c]) for c in means.of)
    assert torch.equal(loaded.stacked(["harmless", "harmful"])[0], means.of["harmless"])


def test_direction_candidates_round_trip_with_and_without_direction(tmp_path):
    candidates = DirectionCandidates(diffs=torch.randn(5, 3, 8), means=torch.randn(2, 5, 3, 8))
    candidates.save(tmp_path)
    assert DirectionCandidates.load(tmp_path).direction is None

    direction = torch.randn(8)
    candidates.with_direction(direction).save(tmp_path)
    loaded = DirectionCandidates.load(tmp_path)
    assert torch.equal(loaded.chosen(), direction)
    assert torch.equal(loaded.diffs, candidates.diffs)
    assert torch.equal(loaded.means, candidates.means)
