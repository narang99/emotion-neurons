"""The unit writes of `decompose` rebuild the residual stream exactly, on tiny random models of each layout.

- Two prompts that end in the same token have the same embedding there. So the difference of their streams at the
  input of layer L, at that token, is the sum of the differences of every unit's write in layers 0 to L - 1.
- Pre-norm only: Qwen3. Post-norms and layer scalars: Gemma 4 (`models.residual`). Post-norms only, no input norm:
  OLMo 2.
"""

import pytest
import torch

from emotion_neurons.config import AttnWriter, HFModel, MlpWriter
from emotion_neurons.datasets import Rendered
from emotion_neurons.decompose import capture_site, effective_columns
from emotion_neurons.models.hf import HFAdapter

SITE_LAYER = 3


def tiny_qwen3():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8,
    )  # fmt: skip
    return Qwen3ForCausalLM(cfg).float().eval()


def tiny_gemma4():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma4TextConfig(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, global_head_dim=8, layer_types=["sliding_attention"] * 3 + ["full_attention"],
        hidden_size_per_layer_input=0, sliding_window=16,
    )  # fmt: skip
    model = transformers.Gemma4ForCausalLM(cfg).float().eval()
    g = torch.Generator().manual_seed(0)
    for block in model.model.layers:
        block.layer_scalar.fill_(float(torch.rand(1, generator=g)) + 0.2)
        for norm in (block.post_attention_layernorm, block.post_feedforward_layernorm):
            norm.weight.data = torch.rand(32, generator=g) + 0.5
    return model


def tiny_olmo2():
    from transformers import Olmo2Config, Olmo2ForCausalLM

    cfg = Olmo2Config(
        vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2,
    )  # fmt: skip
    model = Olmo2ForCausalLM(cfg).float().eval()
    g = torch.Generator().manual_seed(0)
    for block in model.model.layers:
        for norm in (block.post_attention_layernorm, block.post_feedforward_layernorm):
            norm.weight.data = torch.rand(32, generator=g) + 0.5
    return model


@pytest.mark.parametrize("make_model", [tiny_qwen3, tiny_gemma4, tiny_olmo2], ids=["qwen3", "gemma4", "olmo2"])
def test_unit_writes_rebuild_the_stream_difference(make_model):
    torch.manual_seed(0)
    model = make_model()
    adapter = HFAdapter(HFModel(name="tiny"))
    rows = [Rendered(input_ids=[5, 17, 42, 9, 77], positions=[4]), Rendered(input_ids=[3, 8, 60, 21, 77], positions=[4])]
    capture = capture_site(model, adapter, rows, SITE_LAYER, [MlpWriter(), AttnWriter()], -1, pad_id=0, batch_size=2)
    columns = effective_columns(model, adapter, capture.blocks, SITE_LAYER).double()
    writes = capture.scaled_acts.double() @ columns.T
    stream_difference = capture.resid[0] - capture.resid[1]
    torch.testing.assert_close(writes[0] - writes[1], stream_difference, rtol=1e-4, atol=1e-4)
