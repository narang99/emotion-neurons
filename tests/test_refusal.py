from contextlib import nullcontext
from pathlib import Path

from emotion_neurons import refusal
from emotion_neurons.model import Model
from emotion_neurons.refusal import Arm, RefusalConfig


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
