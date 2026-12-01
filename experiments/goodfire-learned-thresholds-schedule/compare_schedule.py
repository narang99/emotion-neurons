"""Seed stability under lr schedules: cosine and linear decay against a constant lr (issue #59 follow-up). CPU, seconds.

    python experiments/goodfire-learned-thresholds-schedule/compare_schedule.py

- Reuses `goodfire-learned-thresholds-seeds/compare_seeds.py`, imported from that folder by path.
- Every group: layers 24 to 31, `lambda` 2, batch-order seeds 0 to 2. The constant groups are the references
  of `goodfire-learned-thresholds-seeds`; the decayed groups start at the same lr.
- Writes stability.json next to this script and prints the summary table.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "goodfire-learned-thresholds-seeds"))

import compare_seeds  # noqa: E402

compare_seeds.SEARCH = [HERE, *compare_seeds.SEARCH]

GROUPS = {
    "lr 0.01, 1 epoch, constant": ["k24_lambda2", "k24_seed1", "k24_seed2"],
    "lr 0.01, 1 epoch, linear": [f"k24_lambda2_lr0p01_linear_seed{s}" for s in range(3)],
    "lr 0.01, 1 epoch, cosine": [f"k24_lambda2_lr0p01_cosine_seed{s}" for s in range(3)],
    "lr 0.003, 3 epochs, constant": [f"k24_lambda2_lr0p003_epochs3_seed{s}" for s in range(3)],
    "lr 0.003, 3 epochs, cosine": [f"k24_lambda2_lr0p003_epochs3_cosine_seed{s}" for s in range(3)],
}


def main():
    out = compare_seeds.compare(GROUPS)
    compare_seeds.print_summary(out)
    (HERE / "stability.json").write_text(json.dumps(out, indent=1))
    print(f"[saved] {HERE / 'stability.json'}")


if __name__ == "__main__":
    main()
