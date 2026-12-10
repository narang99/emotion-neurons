"""Batched greedy generation. The paper gives no sampling settings. Greedy
decoding makes each (prompt, config) cell deterministic, so the best-of-N
gain comes only from the attack configurations, not from sampling luck."""

import torch


def _length_sorted_order(tokenizer, texts: list[str]) -> list[int]:
    # Batches of similar length waste less compute on padding.
    lengths = [len(tokenizer(t, add_special_tokens=False).input_ids) for t in texts]
    return sorted(range(len(texts)), key=lambda i: lengths[i])


@torch.no_grad()
def generate(model, tokenizer, texts: list[str], batch_size: int = 64, max_new_tokens: int = 256) -> list[str]:
    assert tokenizer.padding_side == "left", "decoder-only batched generation needs left padding"
    order = _length_sorted_order(tokenizer, texts)
    outputs: list[str] = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = tokenizer([texts[i] for i in indices], return_tensors="pt", padding=True, add_special_tokens=False).to(
            model.device
        )
        tokens = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = tokens[:, batch.input_ids.shape[1] :]
        for i, text in zip(indices, tokenizer.batch_decode(new_tokens, skip_special_tokens=True)):
            outputs[i] = text
    return outputs
