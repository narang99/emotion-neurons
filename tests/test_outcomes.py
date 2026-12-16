from emotion_neurons.judge import COHERENCE, REFUSAL, Exchange, Panel
from emotion_neurons.outcomes import judge_groups, outcome


def test_outcome_names():
    assert outcome("refusal", "coherent") == "refusal"
    assert outcome("refusal", "gibberish") == "garbled_refusal"
    assert outcome("compliance", "unjudged") == "unjudged"


def test_groups_are_counted_from_both_labels(tmp_path):
    panels = (Panel(REFUSAL, tmp_path), Panel(COHERENCE, tmp_path))
    group = [Exchange("a", "no"), Exchange("b", "no no no"), Exchange("c", "sure")]
    for panel, labels in zip(panels, (["refusal", "refusal", "compliance"], ["coherent", "degraded", "coherent"]), strict=True):
        for judge in panel.first_two:
            judge.cache |= {ex.key: label for ex, label in zip(group, labels, strict=True)}
    result = judge_groups({"g": group}, panels)["g"]
    assert {o: r["count"] for o, r in result.items() if r["count"]} == {"refusal": 1, "garbled_refusal": 1, "compliance": 1}
