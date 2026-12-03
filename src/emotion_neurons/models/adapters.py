"""Model families: how to load a model and its tokenizer, how to wrap an instruction in its chat format, and the
checkpoint names of the tensors read one at a time (`models.weights`).

- `ModelAdapter` is the protocol a family implements. Each adapter holds its own config (`config.ModelConfig`).
  - `hf` (`models.hf.HFAdapter`): native transformers models. Qwen3, Llama 3 and Gemma 4 are used here.
- A new family is a config class in the `ModelConfig` union, an adapter class, and one case in `adapter_for`.
- The Qwen-1 adapter (Qwen-7B-Chat converted to Qwen2) is on the `archive` branch.
- How a layer writes into the residual stream differs between these models: see `models.residual`.
"""

from typing import Literal, Protocol

from torch import nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import AttnWriter, HFModel, MlpWriter, ModelConfig, Writer
from .hf import HFAdapter

TensorKind = Literal["down_proj", "lm_head", "final_norm"]
"""down_proj needs a layer."""


class ModelAdapter(Protocol):
    def load(self, device: str) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]: ...

    def load_tokenizer(self) -> PreTrainedTokenizerBase: ...

    def chat_prompt(self, tokenizer: PreTrainedTokenizerBase, instruction: str) -> str: ...

    def system_chat_prompt(self, tokenizer: PreTrainedTokenizerBase, system: str, instruction: str) -> str: ...

    def tensor_name(self, kind: TensorKind, layer: int | None = None) -> str: ...

    def mlp(self, model: PreTrainedModel, layer: int) -> nn.Module:
        """The layer's MLP. The input of its `down_proj` is the neuron activations, `silu(gate) * up`."""
        ...

    def attn(self, model: PreTrainedModel, layer: int) -> nn.Module:
        """The layer's attention. The input of its `o_proj` is every head's value-weighted output, heads side by side."""
        ...


def writer_projection(adapter: ModelAdapter, model: PreTrainedModel, writer: Writer, layer: int) -> nn.Module:
    """The projection whose input holds the writer's units: `down_proj` for MLP neurons, `o_proj` for attention."""
    match writer:
        case MlpWriter():
            return adapter.mlp(model, layer).down_proj
        case AttnWriter():
            return adapter.attn(model, layer).o_proj


def adapter_for(model: ModelConfig) -> ModelAdapter:
    match model:
        case HFModel():
            return HFAdapter(model)
