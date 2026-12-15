import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from emotion_neurons import hydra, refusal, sparse
from emotion_neurons.data import Split
from emotion_neurons.hydra import HydraConfig
from emotion_neurons.medians import key
from emotion_neurons.model import Model
from emotion_neurons.refusal import RefusalConfig
from emotion_neurons.sparse import Ranking, Unit, summed_write

SET_0 = [Unit("mlp", 1, 40, 0.5), Unit("attn", 0, 7, -1.0)]
TOKENS = {"a": [1, 5, 9, 13, 17, 21], "b": [2, 4, 6, 8, 10, 12], "c": [3, 3, 7, 11, 2, 9], "d": [7, 1, 30, 4, 4, 8]}


class FakeTokenizer:
    pad_token_id = 0


@pytest.fixture
def cfg(tmp_path: Path, tiny_qwen, monkeypatch) -> RefusalConfig:
    """Two rounds of two units, on the tiny model, with fixed token rows as prompts and as general text."""
    Ranking(greedy=SET_0, rebuilt=[0.1, 0.2], random=SET_0).save(tmp_path / "sparse.csv")
    (tmp_path / "direction.json").write_text('{"choice": {"layer": 2, "from_end": -1}}')
    save_file({"direction": torch.ones(tiny_qwen.config.hidden_size)}, str(tmp_path / "direction.safetensors"))
    for module in (sparse, refusal):
        monkeypatch.setattr(module, "load", lambda *_: (tiny_qwen, FakeTokenizer()))
    monkeypatch.setattr(sparse, "prompt_rows", lambda _t, prompts: [TOKENS[p] for p in prompts])
    monkeypatch.setattr(hydra, "wikitext_chunks", lambda _t: list(TOKENS.values()))
    prompts = type("Prompts", (), {"train": Split(harmful=["a", "b"], harmless=["c", "d"])})
    monkeypatch.setattr(refusal, "direction_prompts", lambda: prompts)
    return RefusalConfig(
        model=Model(name="m", revision="r"),
        out_dir=tmp_path,
        asr_prompts=tmp_path / "prompts.json",
        median_chunks=4,
        read_batch_size=2,
        hydra=HydraConfig(rounds=2, set_size=2, ks=[1, 4], greedy_steps=6),
    )


def test_each_round_leaves_out_the_units_of_the_sets_before_it(cfg):
    refusal.find_hydra_sets(cfg, "cpu", force=False)
    sets = [Ranking.load(hydra.set_path(cfg.out_dir, i)) for i in range(3)]
    tops = [{key(u) for u in s.top("greedy", 2)} for s in sets]
    assert len(set.union(*tops)) == 6
    assert not {key(u) for u in sets[2].greedy} & (tops[0] | tops[1])


def test_only_the_missing_rounds_run(cfg, monkeypatch):
    refusal.find_hydra_sets(cfg, "cpu", force=False)
    ran = []
    monkeypatch.setattr(refusal, "find_hydra_set", lambda _cfg, i, _device: ran.append(i))
    refusal.find_hydra_sets(cfg, "cpu", force=False)
    assert ran == []
    hydra.set_path(cfg.out_dir, 1).rename(cfg.out_dir / "moved.csv")
    with pytest.raises(FileNotFoundError):  # the cosines need set 1, which the fake round does not write
        refusal.find_hydra_sets(cfg, "cpu", force=False)
    assert ran == [1, 2]


def test_no_rounds_means_no_hydra(cfg, tiny_qwen):
    cfg.hydra.rounds = 0
    refusal.find_hydra_sets(cfg, "cpu", force=True)
    assert not (cfg.out_dir / "hydra").exists()
    assert hydra.directions(tiny_qwen, cfg.out_dir, cfg.hydra) == {}


def test_cosines_compare_r_and_every_sets_summed_write(cfg, tiny_qwen):
    refusal.find_hydra_sets(cfg, "cpu", force=False)
    saved = json.loads((cfg.out_dir / "hydra" / "cosines.json").read_text())
    assert saved["sets"]["names"] == ["r", "set0", "set1", "set2"]
    assert saved["recomputed_r"]["names"] == ["r", "r1", "r2"]
    r = hydra.load_direction(cfg.out_dir / "direction.safetensors")
    expected = torch.cosine_similarity(summed_write(tiny_qwen, SET_0), r, dim=0)
    assert saved["sets"]["cosines"][0][1] == pytest.approx(float(expected))


def test_the_config_says_which_directions_to_test(cfg, tiny_qwen):
    refusal.find_hydra_sets(cfg, "cpu", force=False)
    names = ["hydra1_top1", "hydra1_top4", "hydra1_r", "hydra2_top1", "hydra2_top4", "hydra2_r"]
    assert list(hydra.directions(tiny_qwen, cfg.out_dir, cfg.hydra)) == names
    cfg.hydra.recomputed_r = False
    assert list(hydra.directions(tiny_qwen, cfg.out_dir, cfg.hydra)) == [n for n in names if not n.endswith("_r")]
