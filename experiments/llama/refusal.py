"""Llama 3.1 8B Instruct: how many units make up the refusal direction, their median ablation, and two Hydra rounds.

    uv run python experiments/llama/refusal.py                 # every step
    uv run python experiments/llama/refusal.py --step judge    # one step: direction, sparse, medians, hydra, percentiles, generate or judge

The same pipeline and ASR prompts as `experiments/qwen/refusal.py`, with fewer arms.
"""

from pathlib import Path

from emotion_neurons.hydra import HydraConfig
from emotion_neurons.model import Model
from emotion_neurons.refusal import RefusalConfig, main

HERE = Path(__file__).parent
MODEL = Model(name="meta-llama/Llama-3.1-8B-Instruct", revision="0e9e39f249a16976918f6564b8830bc894c89659")
CONFIG = RefusalConfig(
    model=MODEL,
    out_dir=HERE / "refusal",
    asr_prompts=HERE.parent / "qwen" / "asr_prompts.json",
    refusal_tokens=["I"],  # Arditi et al.'s choice for Llama 3
    ks=[1, 2, 3, 5, 10, 50, 100],
    random_ks=[100],
    from100_ks=[],
    median_ks=[10, 100, 300, 1000],
    median_random_ks=[1000],
    hydra=HydraConfig(rounds=2, ks=[1, 10, 100]),
    steps=("direction", "sparse", "medians", "hydra", "percentiles", "generate", "judge"),
)

if __name__ == "__main__":
    main(CONFIG)
