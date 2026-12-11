"""Fine-tune Qwen with the paper's defense config."""

import sys
from pathlib import Path

from refabl.cli import main

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[1] / "refabl" / "neuron-sft.json"
    main(["train-neuron-sft", *sys.argv[1:]], training_config=config)
