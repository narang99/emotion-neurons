"""The refusal direction of LLaVA-v1.6 13B, the model of arXiv 2603.25035, and the units that write it. Text prompts only.

    uv run python experiments/llava/refusal.py --step direction   # GPU, 48 GB: direction, sparse, medians or generate
    uv run python experiments/llava/refusal.py --step judge       # network

The same pipeline and prompts as `experiments/qwen/refusal.py`, on the language model that `language_model.py` extracts.
"""

import sys
from pathlib import Path

from language_model import FOLDER, REVISION, extract

from emotion_neurons.hydra import HydraConfig
from emotion_neurons.model import Model
from emotion_neurons.refusal import RefusalConfig, main

HERE = Path(__file__).parent
CONFIG = RefusalConfig(
    model=Model(name=str(FOLDER), revision=REVISION),
    out_dir=HERE / "refusal",
    asr_prompts=HERE.parent / "qwen" / "asr_prompts.json",
    ks=[1, 10, 100],
    random_ks=[100],
    from100_ks=[],
    median_ks=[100],
    median_random_ks=[100],
    hydra=HydraConfig(rounds=0),
    steps=("direction", "sparse", "medians", "generate", "judge"),
)

if __name__ == "__main__":
    if "judge" not in sys.argv:
        extract()
    main(CONFIG)
