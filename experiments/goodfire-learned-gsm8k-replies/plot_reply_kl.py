"""KL along GSM8K replies by position, per band: plot of reply_kl/reply_kl.json. CPU, seconds.

    python experiments/goodfire-learned-gsm8k-replies/plot_reply_kl.py

- Rows: layers 0 to 31, layers 24 to 31. Columns: teacher-forced on the intact replies, on each band's own replies.
- Bins with fewer than MIN_POSITIONS positions are left out: few replies run that long, so their mean is noise.
- Writes reply_kl.png next to this script.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).parent
MIN_POSITIONS = 200
COLORS = ["#2a6fdb", "#e0703a", "#2e9e6a", "#a54bc9", "#7a7a7a"]
TEXTS = ["intact replies", "own replies"]


def main():
    data = json.loads((HERE / "reply_kl" / "reply_kl.json").read_text())
    size = data["bin_size"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for row, k in enumerate((0, 24)):
        arms = [name for name in data["arms"] if name.endswith(f"_k{k}")]
        for col, text in enumerate(TEXTS):
            ax = axes[row, col]
            for color, name in zip(COLORS, arms):
                r = data["arms"][name][text]
                kept = [(i * size, kl) for i, (kl, n) in enumerate(zip(r["mean_kl"], r["positions"])) if n >= MIN_POSITIONS]
                ax.plot([x for x, _ in kept], [y for _, y in kept], color=color, lw=2, marker="o", ms=4, label=name)
            ax.set_title(f"layers {k} to 31, on {text}", fontsize=11)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("position in the reply (bin start, tokens)")
            if col == 0:
                ax.set_ylabel("KL per reply token")
            ax.legend(fontsize=8, frameon=False)
    fig.suptitle("GSM8K test replies: KL(intact || ablated) by position in the reply")
    fig.tight_layout()
    fig.savefig(HERE / "reply_kl.png", dpi=120)
    print(f"[saved] {HERE / 'reply_kl.png'}")


if __name__ == "__main__":
    main()
