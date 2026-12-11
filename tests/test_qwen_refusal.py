import json
from pathlib import Path

from emotion_neurons import qwen_refusal

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def test_pipeline_passes_selected_site_and_run_artifacts(tmp_path, monkeypatch):
    calls = []

    def extract(config):
        calls.append("direction")
        assert config.steps == ["capture", "build", "select", "check"]
        assert config.device == "cpu"
        assert config.result_dir == tmp_path / "direction"
        assert config.run_dir == tmp_path / "direction"
        config.result_dir.mkdir()
        (config.result_dir / "direction.json").write_text(json.dumps({"choice": {"layer": 13, "position": -4}}))

    def rank(config):
        calls.append("sparse")
        assert config.site.layer == 13
        assert config.position == -4
        assert config.result_dir == tmp_path / "order"

    def generate(config, direction, order, prompts, replies):
        calls.append("generate")
        assert config.device == "cpu"
        assert direction == tmp_path / "direction" / "direction.safetensors"
        assert order == tmp_path / "order"
        assert prompts == EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json"
        assert replies == tmp_path / "asr" / "replies.json"
        replies.parent.mkdir()
        replies.write_text("{}")

    def judge(prompts, replies, output_dir, model):
        calls.append("judge")
        assert prompts.read_bytes() == (EXPERIMENTS / "refusal-qwen3-judged-asr" / "prompts.json").read_bytes()
        assert replies.read_text() == "{}"
        assert output_dir == tmp_path / "asr"
        assert model == "test/judge"

    monkeypatch.setattr(qwen_refusal, "run_extraction", extract)
    monkeypatch.setattr(qwen_refusal, "run_direction_sets", rank)
    monkeypatch.setattr(qwen_refusal, "generate_refusal_replies", generate)
    monkeypatch.setattr(qwen_refusal, "score_replies", judge)

    for step in ("direction", "sparse", "generate", "judge"):
        qwen_refusal.run_pipeline(EXPERIMENTS, tmp_path, (step,), "cpu", "test/judge")

    assert calls == ["direction", "sparse", "generate", "judge"]
