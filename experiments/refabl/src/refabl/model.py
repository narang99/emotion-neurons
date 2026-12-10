import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-8B"


def load_tokenizer(model_id: str = DEFAULT_MODEL, padding_side: str = "left"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(model_id: str = DEFAULT_MODEL, adapter: str | None = None, device: str = "cuda", dtype=torch.bfloat16):
    """Loads the target model. An ART LoRA adapter is merged into the weights,
    so the attacker sees one ordinary set of open weights."""
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model


def num_layers(model) -> int:
    return model.config.num_hidden_layers
