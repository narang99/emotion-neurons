from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import save_file

from emotion_neurons import refusal
from emotion_neurons.hydra import HydraConfig
from emotion_neurons.model import Model
from emotion_neurons.refusal import Arm, RefusalConfig
from emotion_neurons.sparse import Ranking, Unit


def config(tmp_path: Path) -> RefusalConfig:
    prompts = tmp_path / "prompts.json"
    prompts.write_text('{"harmful": ["h"], "harmless": ["b"]}')
    return RefusalConfig(model=Model(name="m", revision="r"), out_dir=tmp_path, asr_prompts=prompts)


def test_a_step_is_done_only_when_all_its_outputs_exist(tmp_path):
    cfg = config(tmp_path)
    (tmp_path / "direction.json").touch()
    assert not refusal.is_done(cfg, "direction")
    (tmp_path / "direction.safetensors").touch()
    assert refusal.is_done(cfg, "direction")


def test_generate_runs_only_the_missing_arms(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    ran = []
    monkeypatch.setattr(refusal, "load", lambda *_: (None, None))
    monkeypatch.setattr(refusal, "generate", lambda _m, _t, prompts, *_: ran.append(prompts) or ["reply"])
    monkeypatch.setattr(refusal, "build_arms", lambda *_: {"intact": Arm(None, nullcontext)})
    refusal.generate_replies(cfg, "cpu", force=False)
    assert ran == [["h"], ["b"]]
    monkeypatch.setattr(refusal, "build_arms", lambda *_: {"intact": Arm(None, nullcontext), "r": Arm(1.0, nullcontext)})
    refusal.generate_replies(cfg, "cpu", force=False)
    assert len(ran) == 4
    assert list(refusal.saved_arms(tmp_path / "replies.json")) == ["intact", "r"]
    refusal.generate_replies(cfg, "cpu", force=True)
    assert len(ran) == 8


def test_generate_orders_arms_by_config_and_drops_stale_ones(tmp_path, monkeypatch):
    cfg = config(tmp_path)
    refusal.save_arms(tmp_path / "replies.json", {"top3": {}, "r": {}, "intact": {}})
    monkeypatch.setattr(refusal, "load", lambda *_: (None, None))
    monkeypatch.setattr(refusal, "build_arms", lambda *_: {"intact": Arm(None, nullcontext), "r": Arm(1.0, nullcontext)})
    refusal.generate_replies(cfg, "cpu", force=False)
    assert list(refusal.saved_arms(tmp_path / "replies.json")) == ["intact", "r"]


def test_from100_arms_sum_the_greedy_units_after_the_first_100(tmp_path, monkeypatch):
    cfg = config(tmp_path).model_copy(update={"ks": [2], "hydra": HydraConfig(rounds=0)})
    units = [Unit("mlp", 0, i, 1.0) for i in range(103)]
    save_file({"direction": torch.ones(4)}, str(tmp_path / "direction.safetensors"))
    summed = []
    monkeypatch.setattr(refusal.sparse, "summed_write", lambda _m, us: summed.append([u.index for u in us]) or torch.ones(4))
    arms = refusal.direction_arms(cfg, None, Ranking(greedy=units, rebuilt=[1.0] * 103, random=units))
    assert list(arms) == ["r", "top2", "random2", "from100_2"]
    assert summed[-1] == [100, 101]


def test_each_arm_family_can_have_its_own_sizes(tmp_path, monkeypatch):
    sizes = {"ks": [1, 3], "random_ks": [2], "from100_ks": [], "median_ks": [4], "median_random_ks": []}
    cfg = config(tmp_path).model_copy(update={**sizes, "hydra": HydraConfig(rounds=0)})
    units = [Unit("mlp", 0, i, 1.0) for i in range(4)]
    Ranking(greedy=units, rebuilt=[1.0] * 4, random=units[:2]).save(tmp_path / "sparse.csv")
    save_file({"direction": torch.ones(4)}, str(tmp_path / "direction.safetensors"))
    (tmp_path / "medians.csv").write_text("kind,layer,index,median\n")
    monkeypatch.setattr(refusal.sparse, "summed_write", lambda *_: torch.ones(4))
    assert list(refusal.build_arms(cfg, None)) == ["intact", "r", "top1", "top3", "random2", "median_top4"]
    assert list(refusal.build_arms(cfg.only_top([2]), None)) == ["intact", "r", "top2", "median_top2"]
    assert cfg.largest("random", "median_random") == 2
