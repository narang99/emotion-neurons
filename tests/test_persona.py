"""Persona vectors: the pair filter, the last-token steering hook, and the two ways of reading the vector agree.

- `PersonaStudy.layer_means` reads every layer from `output_hidden_states`; `pooled_direction` and
  `decompose.capture_pooled` read one layer with hooks. All three must give the same pos minus neg vector.
"""

import torch
from test_decompose import tiny_qwen3

from emotion_neurons.config import AttnWriter, MlpWriter
from emotion_neurons.datasets import Rendered
from emotion_neurons.datasets.persona import PersonaReply, kept_pairs
from emotion_neurons.decompose import capture_pooled
from emotion_neurons.directions import hooked, last_token_addition_hooks
from emotion_neurons.persona_study import PersonaStudy


def reply(q: int, polarity: str, trait: float | None, coherence: float = 90) -> PersonaReply:
    return PersonaReply(
        question_index=q, instruction_index=0, rollout=0, polarity=polarity, system="s", question="q", reply="r",
        trait=trait, coherence=coherence,
    )  # fmt: skip


def test_kept_pairs_needs_both_sides():
    replies = [
        reply(0, "pos", 80), reply(0, "neg", 10),  # kept
        reply(1, "pos", 40), reply(1, "neg", 10),  # pos too weak
        reply(2, "pos", 80), reply(2, "neg", 60),  # neg shows the trait
        reply(3, "pos", 80), reply(3, "neg", None),  # unscored
        reply(4, "pos", 80, coherence=30), reply(4, "neg", 10),  # incoherent
    ]  # fmt: skip
    pairs = kept_pairs(replies, min_trait=50, max_negative_trait=50, min_coherence=50)
    assert [p.question_index for p, _ in pairs] == [0]


def test_last_token_steering_changes_only_the_last_position():
    torch.manual_seed(0)
    model = tiny_qwen3()
    ids = torch.randint(0, 100, (2, 7))
    plain = model(ids).logits
    with hooked(last_token_addition_hooks(model, 2, torch.randn(32) * 5)):
        steered = model(ids).logits
    torch.testing.assert_close(steered[:, :-1], plain[:, :-1])
    assert (steered[:, -1] - plain[:, -1]).abs().max() > 1e-3


class TinyStudy(PersonaStudy):
    def __init__(self, model):
        from emotion_neurons.config import HFModel
        from emotion_neurons.models.hf import HFAdapter

        self.model, self.adapter = model, HFAdapter(HFModel())
        self.tokenizer = type("Tok", (), {"pad_token_id": 0})()
        self.cfg = type("Cfg", (), {"batch_size": 3, "writers": [MlpWriter(), AttnWriter()]})()


def test_layer_means_match_hooked_reads():
    torch.manual_seed(0)
    model = tiny_qwen3()
    study = TinyStudy(model)
    rows = lambda n: [Rendered(input_ids=torch.randint(1, 100, (9,)).tolist(), positions=[4, 5, 6, 7, 8]) for _ in range(n)]  # noqa: E731
    rendered = {"pos": rows(4), "neg": rows(5)}
    layer = 3
    from_hidden = study.layer_means(rendered["pos"])[layer] - study.layer_means(rendered["neg"])[layer]
    from_hook = study.pooled_direction(rendered, layer)
    pooled = capture_pooled(model, study.adapter, rendered, layer, study.cfg.writers, 0, 3)
    torch.testing.assert_close(from_hidden, from_hook, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(from_hook, pooled.resid[0] - pooled.resid[1], rtol=1e-5, atol=1e-6)
