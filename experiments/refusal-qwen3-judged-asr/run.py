"""Generate replies for the reference Qwen refusal evaluation."""

from pathlib import Path

import yaml

from emotion_neurons.config import DirectionSetRunConfig
from emotion_neurons.refusal_generation import generate_refusal_replies

HERE = Path(__file__).parent
ATLAS = HERE.parent / "refusal-qwen3-atlas"

if __name__ == "__main__":
    config = DirectionSetRunConfig.model_validate(yaml.safe_load((ATLAS / "order.yaml").read_text()))
    generate_refusal_replies(
        config,
        ATLAS / "refusal_qwen3" / "direction.safetensors",
        ATLAS / "order",
        HERE / "prompts.json",
        HERE / "replies.json",
    )
