import torch

from emotion_neurons.batching import padded
from emotion_neurons.patching import blocks, final_logits, patched, run_and_store


def test_own_outputs_change_nothing_and_every_output_gives_the_other_run(tiny_qwen):
    """Two prompts that share their last 4 tokens, with different lengths. Patching every block at all shared tokens
    and starting from the same embeddings there gives the other run's logits exactly."""
    one = padded([[1, 2, 3, 10, 11, 12, 13], [4, 5, 10, 11, 12, 13]], 0)
    other = padded([[7, 8, 10, 11, 12, 13], [9, 8, 7, 6, 10, 11, 12, 13]], 0)
    with torch.no_grad():
        logits, own = run_and_store(tiny_qwen, one, 4)
        other_logits, outputs = run_and_store(tiny_qwen, other, 4)
        with patched(blocks(tiny_qwen)["mlp 1"], one, own["mlp 1"]):
            torch.testing.assert_close(final_logits(tiny_qwen, one), logits)
        contexts = [patched(module, one, outputs[name]) for name, module in blocks(tiny_qwen).items()]
        for context in contexts:
            context.__enter__()
        try:
            torch.testing.assert_close(final_logits(tiny_qwen, one), other_logits)
        finally:
            for context in contexts:
                context.__exit__(None, None, None)
        assert not torch.allclose(logits, other_logits)
