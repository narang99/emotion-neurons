"""The ablation experiments of the paper for one refusal study: depth table, band ablation, set median. GPU.

    python scripts/paper_ablations.py --config experiments/<study>/study.yaml [--steps depth,band,set_median]

- Needs scripts/sparse_set.py first (`order/`), and poles.py runs of every pool layer for each writer (`poles`).
- See `emotion_neurons.paper_ablations`.
- Writes `<result_dir>/ablations/`: depth.json, band.json, set_median.json.
"""

import json
import sys
import time

import torch

from emotion_neurons.config import DirectionStudyConfig, load_run_config
from emotion_neurons.paper_ablations import Depth, PaperAblations
from emotion_neurons.study import Study

torch.set_grad_enabled(False)
STEPS = ["depth", "band", "set_median"]


def main():
    cfg = load_run_config(DirectionStudyConfig, sys.argv[1:])
    steps = cfg.steps or STEPS
    t0 = time.time()
    out = cfg.step_dir("ablations")
    out.mkdir(parents=True, exist_ok=True)
    needs_model = any(s in steps for s in ("band", "set_median"))
    study = Study(cfg, load_model=needs_model)
    if "depth" in steps:
        table = Depth(cfg.poles, study.saved_order()).table()
        (out / "depth.json").write_text(json.dumps(table, indent=1))
        print(f"[depth] {json.dumps(table)}", flush=True)
    if not needs_model:
        return
    ablations = PaperAblations(study)
    intact = ablations.intact()
    print(f"[intact] {intact} | {time.time() - t0:.0f}s", flush=True)
    if "band" in steps:
        records = [r.model_dump() for r in ablations.band_records()]
        (out / "band.json").write_text(json.dumps({"intact": intact, "conditions": records}, indent=1))
        print(f"[saved] band | {time.time() - t0:.0f}s", flush=True)
    if "set_median" in steps:
        records = [r.model_dump() for r in ablations.set_median_records()]
        (out / "set_median.json").write_text(json.dumps({"intact": intact, "conditions": records}, indent=1))
        print(f"[saved] set_median | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
