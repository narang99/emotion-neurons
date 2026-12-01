"""Seed stability at a lower lr: lr 0.001 for 10 epochs against lr 0.01 and 0.003 (issue #59 follow-up). CPU, seconds.

    python experiments/goodfire-learned-thresholds-lr/compare_lr.py

- Reuses `goodfire-learned-thresholds-seeds/compare_seeds.py`, imported from that folder by path.
- Every group: layers 24 to 31, `lambda` 2, batch-order seeds 0 to 2. Epochs are set so the total movement
  (lr times steps) is about the same: lr 0.01 for 1 epoch, 0.003 for 3, 0.001 for 10, 0.0003 for 30.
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
    "lr 0.01, 1 epoch": ["k24_lambda2", "k24_seed1", "k24_seed2"],
    "lr 0.003, 3 epochs": [f"k24_lambda2_lr0p003_epochs3_seed{s}" for s in range(3)],
    "lr 0.001, 10 epochs": [f"k24_lambda2_lr0p001_epochs10_seed{s}" for s in range(3)],
    "lr 0.0003, 30 epochs": [f"k24_lambda2_lr0p0003_epochs30_seed{s}" for s in range(3)],
}


def main():
    out = compare_seeds.compare(GROUPS)
    compare_seeds.print_summary(out)
    (HERE / "stability.json").write_text(json.dumps(out, indent=1))
    print(f"[saved] {HERE / 'stability.json'}")


if __name__ == "__main__":
    main()
