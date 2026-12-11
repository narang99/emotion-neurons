"""Qwen3-8B: train the defense, attack the base and defended models, judge the replies. GPU (80 GB), then network.

    uv run python experiments/qwen/defense.py                 # every step
    uv run python experiments/qwen/defense.py --step attack   # one step: train, attack or judge

For another model, copy this file and change `MODEL`, `OUT`, and the layers (`max_layer`, `attack_layer`).
"""

from pathlib import Path

from emotion_neurons.defense import DefenseConfig, main
from emotion_neurons.model import Model

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")

if __name__ == "__main__":
    main(
        DefenseConfig(
            model=MODEL, out_dir=HERE / "defense", adapter_dir=Path("runs/qwen/defense/adapter"), max_layer=21, attack_layer=20
        )
    )
