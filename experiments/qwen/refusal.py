"""Run Qwen refusal extraction, ranking, and held-out ASR."""

from pathlib import Path

from emotion_neurons.qwen_refusal import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
