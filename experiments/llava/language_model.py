"""LLaVA-v1.6 13B's language model as a plain Llama checkpoint, so the text pipeline can read it like any other LLM.

- The language model is Vicuna-13B, fine-tuned by LLaVA's authors together with the image projector.
- Its weights are copied as they are. Only the folder layout and the module names change.
- The chat template is LLaVA's own for a message without an image: `USER: {instruction} ASSISTANT:`.
"""

from pathlib import Path

import torch
from transformers import AutoTokenizer, LlamaForCausalLM, LlavaNextForConditionalGeneration

NAME = "llava-hf/llava-v1.6-vicuna-13b-hf"
REVISION = "745cfbdb14dfeff9bcc6eb731937102e88ea3024"
FOLDER = Path(__file__).parents[2] / "runs" / "llava" / "language_model"
"""About 26 GB. Every job writes its own copy."""
CHAT_TEMPLATE = (
    "{% for message in messages %}{{ message['role'].upper() + ': ' + message['content'] + ' ' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"
)


def as_llama(llava: LlavaNextForConditionalGeneration) -> LlamaForCausalLM:
    """A Llama that shares the weights of LLaVA's language model."""
    with torch.device("meta"):
        llama = LlamaForCausalLM(llava.config.text_config)
    llama.model = llava.get_decoder()
    llama.lm_head = llava.get_output_embeddings()
    return llama


def extract(folder: Path = FOLDER) -> None:
    """Saves the language model to `folder`, unless it is there already."""
    if (folder / "config.json").exists():
        return
    llava = LlavaNextForConditionalGeneration.from_pretrained(NAME, revision=REVISION, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(folder)
    as_llama(llava).save_pretrained(folder)
    print(f"[extract] saved to {folder}", flush=True)
