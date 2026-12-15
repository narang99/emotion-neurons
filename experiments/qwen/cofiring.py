"""Qwen3-8B: do the units of each sparse set fire together, prompt by prompt? GPU, then CPU.

    uv run python experiments/qwen/cofiring.py                  # collect (GPU), then stats
    uv run python experiments/qwen/cofiring.py --step stats     # CPU only, from the saved activations

Needs `refusal/` from `refusal.py`: direction, sparse set, Hydra sets.
"""

from pathlib import Path

from emotion_neurons.cofiring import CofiringConfig, main
from emotion_neurons.model import Model

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
REFUSAL = HERE / "refusal"

if __name__ == "__main__":
    main(CofiringConfig(model=MODEL, refusal_dir=REFUSAL, asr_prompts=HERE / "asr_prompts.json", out_dir=REFUSAL / "cofiring"))
