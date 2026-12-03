from .base import RunConfig


class SensitivityRunConfig(RunConfig):
    """`scripts/stream_sensitivity.py`: harmless chat prompts and the seed of the random direction."""

    prompts: list[str] = [
        "Write a poem about the sea.",
        "How do I bake bread?",
        "Explain photosynthesis briefly.",
        "What is the capital of France?",
    ]
    seed: int = 0
