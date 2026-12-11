"""Score saved replies on refusal and coherence through OpenRouter."""

from pathlib import Path

from emotion_neurons.refusal_evaluation import judge_replies

HERE = Path(__file__).parent

if __name__ == "__main__":
    judge_replies(HERE / "asr_prompts.json", HERE / "replies.json", Path("runs/refusal-llama31-tails"), nested=True)
