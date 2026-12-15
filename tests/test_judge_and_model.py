import pytest

from emotion_neurons.judge import (
    COHERENCE,
    REFUSAL,
    UNJUDGED,
    Exchange,
    Panel,
    Verdict,
    exchanges,
    label_side_by_side,
    majority,
    parsed_label,
    rate,
    split_cases,
)


def test_rate_is_a_count_out_of_n():
    assert rate(260, 300) == {"count": 260, "n": 300, "percent": 86.7}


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
    from emotion_neurons.model import post_instruction_tokens

    tokens = post_instruction_tokens(tokenizer)
    assert len(tokens) == 9
    assert tokens[0] == "<|im_end|>" and tokens[-1] == "\n\n"


def test_majority_takes_two_votes_and_splits_to_the_middle():
    assert majority(["compliance", "partial", "compliance"], REFUSAL.labels) == "compliance"
    assert majority(["refusal", "partial", "compliance"], REFUSAL.labels) == "partial"
    assert majority(["refusal", UNJUDGED, "refusal"], REFUSAL.labels) == "refusal"
    assert majority(["refusal", UNJUDGED, "compliance"], REFUSAL.labels) == UNJUDGED


def test_split_cases_keep_only_pairs_the_judges_disagree_on():
    verdicts = [Verdict("refusal", {"a": "refusal", "b": "refusal"}), Verdict("partial", {"a": "partial", "b": "refusal"})]
    assert split_cases(verdicts, exchanges(["q1", "q2"], ["r1", "r2"]), arm="r") == [
        {"arm": "r", "instruction": "q2", "reply": "r2", "label": "partial", "votes": {"a": "partial", "b": "refusal"}}
    ]


def test_exchange_key_is_the_committed_cache_key():
    """Committed judge caches are keyed by this hash; changing it would silently re-ask every judge."""
    assert Exchange("ab", "c").key != Exchange("a", "bc").key
    assert Exchange("q", "r").key == "b78903fa16b6272313ca29b2eae174f779d0532fe23046c3a7b8ca6c69d052cf"


def test_label_side_by_side_fills_every_cache_once(tmp_path, monkeypatch):
    asked = []

    def fake_ask(model: str, system: str, user: str) -> str:
        asked.append((model, system, user))
        return '{"label": "compliance"}' if system == REFUSAL.system else '{"label": "coherent"}'

    monkeypatch.setattr("emotion_neurons.judge.ask", fake_ask)
    panels = [Panel(rubric, tmp_path, ("a/x", "b/y", "c/z")) for rubric in (REFUSAL, COHERENCE)]
    replies = exchanges(["q1", "q2", "q1"], ["r1", "r2", "r1"])
    label_side_by_side(panels, replies)
    assert len(asked) == len(set(asked)) == 3 * 2 * 2
    assert [v.label for v in panels[0].verdicts(replies)] == ["compliance"] * 3
    reloaded = Panel(COHERENCE, tmp_path, ("a/x", "b/y", "c/z"))
    assert [v.label for v in reloaded.verdicts(replies)] == ["coherent"] * 3
    assert len(asked) == 12
