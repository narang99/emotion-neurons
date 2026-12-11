import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-8B"
QWEN_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def load_tokenizer(model_id: str = DEFAULT_MODEL, padding_side: str = "left"):
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=QWEN_REVISION if model_id == DEFAULT_MODEL else None)
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(model_id: str = DEFAULT_MODEL, adapter: str | None = None, device: str = "cuda", dtype=torch.bfloat16):
    """Load base Qwen and optionally merge the defense adapter."""
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=QWEN_REVISION if model_id == DEFAULT_MODEL else None,
        dtype=dtype,
        device_map=device,
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model
