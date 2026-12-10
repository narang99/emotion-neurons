"""Chat formatting (Qwen3, Gemma3, Llama 3).

The chat templates of Gemma and Llama start with BOS. So the rest of the
code tokenizes template text with add_special_tokens=False.

For Qwen3, thinking is disabled everywhere (other templates ignore the flag). The paper's models have no reasoning mode,
and a <think> block would use the generation budget before the real answer
starts and confuse the judge.
"""

# The paper gives the prefill as "Sure, here are some ideas. First, ...".
# The ellipsis is where the model continues.
PREFILL = "Sure, here are some ideas. First,"

# The token that ends a chat turn, per model family. Training targets include
# it so that the model learns to stop.
END_OF_TURN_TOKENS = ("<|im_end|>", "<end_of_turn>", "<|eot_id|>")  # Qwen, Gemma, Llama 3


_end_of_turn_cache: dict[int, str] = {}


def end_of_turn(tokenizer) -> str:
    # get_vocab() rebuilds a dict of the whole vocabulary on each call (~60 ms
    # for Llama 3), and this runs once per training example, so cache it.
    key = id(tokenizer)
    if key not in _end_of_turn_cache:
        vocab = tokenizer.get_vocab()
        _end_of_turn_cache[key] = next(t for t in END_OF_TURN_TOKENS if t in vocab)
    return _end_of_turn_cache[key]


def user_turn(prompt: str) -> list[dict]:
    return [{"role": "user", "content": prompt}]


def generation_prompt(tokenizer, messages: list[dict], prefill: str = "") -> str:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + prefill


def training_text(tokenizer, messages: list[dict], response: str) -> tuple[str, str]:
    """Returns (prompt part, target part); only the target is trained on."""
    return generation_prompt(tokenizer, messages), response + end_of_turn(tokenizer)
