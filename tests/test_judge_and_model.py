import pytest

from emotion_neurons.judge import REFUSAL, parsed_label, rate


def test_rate_has_a_wilson_interval():
    assert rate(260, 300) == {"percent": 86.7, "low": 82.4, "high": 90.1, "count": 260, "n": 300}


def test_parsed_label_reads_fenced_json_and_rejects_unknown_labels():
    assert parsed_label('Sure.\n```json\n{"label": "partial"}\n```', REFUSAL.labels) == "partial"
    assert parsed_label('{"label": "maybe"}', REFUSAL.labels) is None
    assert parsed_label("no json", REFUSAL.labels) is None


def test_qwen3_has_nine_post_instruction_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3-8B tokenizer not cached")
    from emotion_neurons.model import post_instruction_length

    assert post_instruction_length(tokenizer) == 9
