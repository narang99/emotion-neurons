"""Qwen3-8B: the refusal direction, the sparse set of units behind it, and the ASR of removing each. GPU, then network.

    uv run python experiments/qwen/refusal.py                 # every step
    uv run python experiments/qwen/refusal.py --step judge    # one step: direction, sparse, medians, hydra, generate, benchmarks or judge

For another model, copy this file and change `MODEL` and `OUT`.
"""

from pathlib import Path

from emotion_neurons.model import Model
from emotion_neurons.refusal import RefusalConfig, main

HERE = Path(__file__).parent
MODEL = Model(name="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218")
OUT = HERE / "refusal"

if __name__ == "__main__":
    main(RefusalConfig(model=MODEL, out_dir=OUT, asr_prompts=HERE / "asr_prompts.json"))
