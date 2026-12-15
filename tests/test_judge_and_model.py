import json

import pytest

from emotion_neurons.judge import (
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


def fake_judges(monkeypatch, votes: dict[str, str]) -> list[tuple[str, str]]:
    """Each model always gives its label in `votes`. Returns the (model, prompt) calls as they are made."""
    asked = []

    def ask(model: str, system: str, user: str) -> str:
        asked.append((model, user))
        return json.dumps({"label": votes[model]})

    monkeypatch.setattr("emotion_neurons.judge.ask", ask)
    return asked


@pytest.mark.parametrize(
    ("second", "label", "models"),
    [("refusal", "refusal", {"a/x", "b/y"}), ("compliance", "compliance", {"a/x", "b/y", "c/z"})],
)
def test_the_third_judge_is_asked_only_when_the_first_two_disagree(tmp_path, monkeypatch, second, label, models):
    asked = fake_judges(monkeypatch, {"a/x": "refusal", "b/y": second, "c/z": "compliance"})
    [verdict] = Panel(REFUSAL, tmp_path, ("a/x", "b/y", "c/z")).verdicts(exchanges(["q"], ["r"]))
    assert verdict.label == label
    assert {model for model, _ in asked} == set(verdict.votes) == models
    assert verdict.split == (len(models) == 3)


def test_label_side_by_side_leaves_nothing_for_verdicts_to_ask(tmp_path, monkeypatch):
    asked = fake_judges(monkeypatch, {"a/x": "refusal", "b/y": "partial", "c/z": "partial"})
    panel = Panel(REFUSAL, tmp_path, ("a/x", "b/y", "c/z"))
    replies = exchanges(["q1", "q2", "q1"], ["r1", "r2", "r1"])
    label_side_by_side([panel], replies)
    assert len(asked) == len(set(asked)) == 3 * 2
    reloaded = Panel(REFUSAL, tmp_path, ("a/x", "b/y", "c/z"))
    assert [v.label for v in reloaded.verdicts(replies)] == ["partial"] * 3
    assert len(asked) == 6
