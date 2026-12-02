"""The greedy order of `refusal-qwen3-atlas` without its first OFFSET units: order_from100/orders.safetensors. CPU.

    uv run python experiments/refusal-qwen3-set-median/offset_order.py

- `scripts/refusal_set_ablation.py` ablates the first k units of an order. With this order, k units means
  greedy ranks OFFSET to OFFSET + k - 1: the top OFFSET units stay intact.
- The pool layout (`pool/*`) is copied, so flat unit indices keep their meaning.
"""

from pathlib import Path

from safetensors.torch import load_file, save_file

HERE = Path(__file__).parent
SOURCE = Path("experiments/refusal-qwen3-atlas/order/orders.safetensors")
OFFSET = 100


def main():
    orders = load_file(str(SOURCE))
    out = {k: v for k, v in orders.items() if k.startswith("pool/")}
    out[f"greedy_from{OFFSET}/order"] = orders["greedy/order"][OFFSET:].contiguous()
    (HERE / f"order_from{OFFSET}").mkdir(exist_ok=True)
    save_file(out, str(HERE / f"order_from{OFFSET}" / "orders.safetensors"))


if __name__ == "__main__":
    main()
