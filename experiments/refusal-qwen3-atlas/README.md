# Qwen3-8B refusal direction and writer order

`refusal_qwen3.yaml` extracts a refusal direction using the 128 harmful and 128 harmless training prompts and a separate validation split. `order.yaml` captures the MLP and attention writers upstream of the selected site. It builds a greedy order and a random control over the same pool.

- `refusal_qwen3/direction.safetensors` stores the selected direction.
- `order/orders.safetensors` stores both orders and the writer layout.
- `order/parts.safetensors` stores each writer’s harmful-minus-harmless mean activation shift.

These artifacts feed the [percentile analysis](../refusal-qwen3-sparse-poles), [held-out tail analysis](../refusal-qwen3-prompt-tails), [ASR evaluation](../refusal-qwen3-judged-asr), and [capability check](../refusal-qwen3-capability).
