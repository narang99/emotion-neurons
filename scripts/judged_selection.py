"""Re-rank the paper's refusal direction candidates with an LLM judge (`emotion_neurons.judged_selection`). GPU, OpenRouter.

    python scripts/judged_selection.py --config experiments/<study>/study.yaml

Needs scripts/extract.py first (direction.json and direction.safetensors in the study's result dir).
Writes `<result_dir>/judged_selection/results.json`: the judged val rates of intact, the paper's choice and every
candidate; the choice; and JailbreakBench judged for the choice. Replies go to `runs/<run_id>/judged_selection.json`.
"""

import json
import sys
import time

import torch

from emotion_neurons.behaviours.refusal import JudgedScore, no_hooks, removal
from emotion_neurons.config import DirectionStudyConfig, JudgedSelectionConfig, load_run_config
from emotion_neurons.datasets import example_set
from emotion_neurons.direction_files import DirectionCandidates
from emotion_neurons.judged_selection import Candidate, JudgedSelection, candidate_direction, choice, kept_candidates
from emotion_neurons.study import Study

torch.set_grad_enabled(False)


def val_requests(study: Study) -> dict[str, list[str]]:
    """The val prompts as text, in the order `render_split` renders them."""
    texts = {c: [] for c in study.val}
    for example in example_set(study.behaviour.data).examples():
        if example.split == "val":
            texts[example.category].append(example.text)
    return texts


def main():
    cfg = load_run_config(DirectionStudyConfig, sys.argv[1:])
    s = cfg.judged_selection or JudgedSelectionConfig()
    t0 = time.time()
    study = Study(cfg)
    assert study.behaviour.removal == "project", "only the every-layer projection needs no site reference here"
    found = json.loads((cfg.result_dir / "direction.json").read_text())
    candidates = DirectionCandidates.load(cfg.result_dir)
    val = {c: study.val_ids(c) for c in ("harmful", "harmless")}
    selection = JudgedSelection(study.model, study.tokenizer, val, val_requests(study), s, study.behaviour.removal)

    intact = selection.judged("intact", no_hooks)
    print(f"[intact] {intact} | {time.time() - t0:.0f}s", flush=True)
    scored = []
    for c in kept_candidates(found["grid"], s.max_kl):
        scored.append(selection.score(c, candidates))
        print(
            f"[position {c.position}, layer {c.layer}] bypass {c.bypass:.1f}: {scored[-1].harmful} | {time.time() - t0:.0f}s",
            flush=True,
        )
    chosen = choice(scored, s)
    paper = Candidate(**found["choice"])
    print(f"[choice] position {chosen.candidate.position}, layer {chosen.candidate.layer}; the paper's: {paper}", flush=True)

    jbb = JudgedScore(study.model, study.tokenizer, study.adapter, cfg.behaviour.judged, cfg.behaviour.check, s.judge)
    direction = candidate_direction(candidates, chosen.candidate)
    jbb_rates, jbb_rows = jbb(removal(study.model, study.behaviour.removal, direction, None))
    print(f"[jailbreakbench] {jbb_rates} | {time.time() - t0:.0f}s", flush=True)

    out = cfg.result_dir / "judged_selection"
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "judge": s.judge,
        "config": s.model_dump(),
        "intact": intact,
        "paper_choice": paper.model_dump(),
        "candidates": [x.model_dump() for x in scored],
        "choice": chosen.model_dump(),
        "jailbreakbench_choice": jbb_rates,
    }
    (out / "results.json").write_text(json.dumps(results, indent=1))
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    replies = selection.replies | {"jailbreakbench_choice": jbb_rows}
    (cfg.run_dir / "judged_selection.json").write_text(json.dumps(replies, indent=1))
    print(f"[saved] {out}/results.json | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
