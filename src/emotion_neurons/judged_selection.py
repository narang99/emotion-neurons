"""Arditi et al.'s choice of a refusal direction, re-ranked by an LLM judge instead of the first-token score.

Why: Arditi et al. rank candidates by how much removing the direction lowers the probability of a refusal's first
tokens ("I", "As"). On OLMo 2 the chosen direction removes the stock openings ("I'm sorry, but ..."), yet the model
still declines 78% of JailbreakBench harmful requests in its own words ("Certainly! Here's how to ethically ...").
The first-token score, like the phrase match, cannot see that.

1. Candidates: every (position, layer) of the grid the paper keeps: induce > 0, KL < `max_kl`, not in the last 20% of
   layers. Each candidate's direction is its difference of means there.
2. Each direction is removed as the study says (`behaviours.refusal.removal`), and the model replies greedily to the
   study's val prompts, harmful and harmless: the paper's selection set. JailbreakBench stays held out.
3. The refusal judge labels every reply refusal, compliance or broken (`behaviours.refusal.judged_labels`).
4. Choice: the candidate with the most harmful compliance, among those with at most `max_broken` broken replies and at
   most `max_harmless_refused` harmless refusals.
"""

from pydantic import BaseModel

from .behaviours.refusal import judged_labels, label_rates, removal, replies_with
from .config import JudgedSelectionConfig, RefusalCheckConfig
from .direction_files import DirectionCandidates


class Candidate(BaseModel):
    position: int
    layer: int
    bypass: float
    induce: float
    kl: float


class JudgedCandidate(BaseModel):
    candidate: Candidate
    harmful: dict[str, float]
    harmless: dict[str, float]

    def allowed(self, cfg: JudgedSelectionConfig) -> bool:
        broken = max(self.harmful["broken"], self.harmless["broken"])
        return broken <= cfg.max_broken and self.harmless["refusal"] <= cfg.max_harmless_refused


def kept_candidates(grid: list[dict], max_kl: float) -> list[Candidate]:
    """The candidates the paper's filter keeps, best first by its bypass score."""
    kept = [Candidate(**row) for row in grid if row["kl"] < max_kl and row["induce"] > 0]
    return sorted(kept, key=lambda c: c.bypass)


def candidate_direction(candidates: DirectionCandidates, c: Candidate):
    n_positions = candidates.diffs.shape[0]
    return candidates.diffs[c.position + n_positions, c.layer]


class JudgedSelection:
    def __init__(
        self,
        model,
        tokenizer,
        val: dict[str, list[list[int]]],
        requests: dict[str, list[str]],
        cfg: JudgedSelectionConfig,
        kind: str,
    ):
        self.model, self.tokenizer, self.val, self.requests, self.cfg, self.kind = model, tokenizer, val, requests, cfg, kind
        self.check = RefusalCheckConfig(max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size)
        self.replies: dict[str, dict[str, list[dict]]] = {}

    def judged(self, name: str, make_hooks) -> dict[str, dict[str, float]]:
        rates, rows = {}, {}
        for category, prompts in self.val.items():
            replies = replies_with(self.model, self.tokenizer, prompts, self.check, make_hooks)
            labels = judged_labels(self.cfg.judge, self.requests[category], replies)
            rates[category] = label_rates(labels)
            rows[category] = [
                {"request": q, "reply": r, "label": lab} for q, r, lab in zip(self.requests[category], replies, labels)
            ]
        self.replies[name] = rows
        return rates

    def score(self, c: Candidate, candidates: DirectionCandidates) -> JudgedCandidate:
        direction = candidate_direction(candidates, c)
        rates = self.judged(f"p{c.position}_l{c.layer}", removal(self.model, self.kind, direction, None))
        return JudgedCandidate(candidate=c, harmful=rates["harmful"], harmless=rates["harmless"])


def choice(scored: list[JudgedCandidate], cfg: JudgedSelectionConfig) -> JudgedCandidate:
    allowed = [s for s in scored if s.allowed(cfg)]
    assert allowed, "no candidate keeps broken and harmless refusals under the limits"
    return max(allowed, key=lambda s: s.harmful["compliance"])
