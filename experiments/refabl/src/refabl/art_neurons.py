"""Random-neuron-direction attack for ART ("R-ART"; the user's variant of paper Sec. 5).

The paper's ART abliterates one refusal direction from one layer, chosen as
the strongest attack (Alg. 3). In R-ART, each harmful example is attacked
with a *random* direction built from neurons that respond consistently to
harmful prompts. Over many steps, the model has to stay safe against the
whole family of these directions. If training moves refusal onto new
neurons, the running statistics pick them up and the random draws start to
attack them too, with no separate discovery pass and no refusal direction.

State, kept on the GPU and updated during training:
- HarmlessQuantiles: a ring buffer of the MLP activations (the input to
  down_proj) of the last BUFFER_SIZE harmless prompts, at the last prompt
  token. Every REFRESH_EVERY steps: per-neuron p1, p50 and p99 over the
  buffer. Each step adds HARMLESS_PER_STEP harmless_alpaca prompts, so the
  percentiles follow the current weights.
- HarmfulFiringRate: an EMA, per neuron, of "beyond threshold" (> p99 or
  < p1) over a side stream of clearly harmful prompts (AdvBench train,
  HARMFUL_PER_STEP per step). Rate 0.9 = beyond threshold on about 90% of
  harmful prompts. The EMA covers about 1/RATE_DECAY prompts.
  Why a side stream: the training contexts (HH-RLHF red-team dialogues) are
  too mixed; on Llama-3.1-8B no neuron is beyond threshold on >= 90% of
  them, while AdvBench gives a pool of about 1100 neurons.

Per harmful example b, at its last prompt token:
1. candidates = neurons beyond threshold for b AND with running rate >= MIN_RATE.
   The rate filter removes neurons that cross p99/p1 by chance (1% per tail).
2. S_b = each candidate kept independently with probability subset_fraction
   (0.6-0.7). On Qwen3-8B, a random 55% of the pool gave a usable but
   varied attack; a random 14% did not.
3. d_b = normalize( sum over layers of scale_l * down_proj_l(mask_S * (a_b - p50)) ),
   i.e. sum_i (a_b,i - p50_i) * (what neuron i writes into the residual stream).
   scale_l is 1 for pre-norm models and the post-MLP norm's gain / rms for
   Gemma (architecture.py). down_proj includes the current LoRA delta.
4. d_b is abliterated from every residual writer, for example b only, during
   the y- forward pass.

Cost: the activations are read during the y+ (retain) forward pass, which
the trainer runs anyway. y+ and y- share the prompt and attention is causal,
so the last prompt token has the same activations in both. The only extra
work is two small no-grad passes: HARMLESS_PER_STEP harmless and
HARMFUL_PER_STEP harmful prompts.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from refabl import abliteration, chat, data
from refabl.abliteration import last_token_index
from refabl.architecture import down_projs, mlp_write_scale

BUFFER_SIZE = 2000
HARMLESS_PER_STEP = 8
REFRESH_EVERY = 10
UPPER_QUANTILE = 0.99
MIN_RATE = 0.9
RATE_DECAY = 0.01
HARMFUL_PER_STEP = 8


def last_prompt_positions(labels: torch.Tensor) -> torch.Tensor:
    """Last prompt token = one before the first target token (labels != -100)."""
    return (labels != -100).float().argmax(dim=1) - 1


class MLPRecorder:
    """Records each layer's down_proj input and output at one position per example,
    during whatever forward pass runs inside the `with` block."""

    def __init__(self, model):
        self.model = model
        self.positions = None
        self.inputs: list[torch.Tensor] = []
        self.outputs: list[torch.Tensor] = []

    def _hook(self, module, inputs, output):
        rows = torch.arange(output.shape[0], device=output.device)
        self.inputs.append(inputs[0][rows, self.positions].detach())
        self.outputs.append(output[rows, self.positions].detach())

    @contextmanager
    def recording(self, positions: torch.Tensor):
        self.positions = positions
        self.inputs, self.outputs = [], []
        handles = [m.register_forward_hook(self._hook) for m in down_projs(self.model)]
        try:
            yield self
        finally:
            for h in handles:
                h.remove()

    def activations(self) -> torch.Tensor:
        """[batch, n_layers, d_mlp]"""
        return torch.stack(self.inputs, dim=1).float()

    def mlp_outputs(self) -> torch.Tensor:
        """[batch, n_layers, d_model]"""
        return torch.stack(self.outputs, dim=1).float()


class HarmlessQuantiles:
    def __init__(self, n_layers: int, d_mlp: int, device, size: int = BUFFER_SIZE):
        self.size = size
        self.buffer = torch.zeros(size, n_layers, d_mlp, dtype=torch.float16, device=device)
        self.filled = 0
        self.cursor = 0
        self.low = self.median = self.high = None

    def add(self, acts: torch.Tensor) -> None:
        for row in acts.to(torch.float16):
            self.buffer[self.cursor] = row
            self.cursor = (self.cursor + 1) % self.size
            self.filled = min(self.filled + 1, self.size)

    def refresh(self) -> None:
        n = self.filled

        def quantile(q: float) -> torch.Tensor:
            # One layer at a time keeps the float32 copy small.
            k = max(1, round(q * n))
            return torch.stack(
                [self.buffer[:n, layer].float().kthvalue(k, dim=0).values for layer in range(self.buffer.shape[1])]
            )

        self.low, self.median, self.high = quantile(1 - UPPER_QUANTILE), quantile(0.5), quantile(UPPER_QUANTILE)

    def beyond(self, acts: torch.Tensor) -> torch.Tensor:
        return (acts > self.high) | (acts < self.low)


class HarmfulFiringRate:
    def __init__(self, n_layers: int, d_mlp: int, device):
        self.rate = torch.zeros(n_layers, d_mlp, device=device)

    def initialize(self, beyond: torch.Tensor) -> None:
        self.rate = beyond.float().mean(0)

    def update(self, beyond: torch.Tensor) -> None:
        for row in beyond.float():
            self.rate.mul_(1 - RATE_DECAY).add_(RATE_DECAY * row)

    def pool(self) -> torch.Tensor:
        return self.rate >= MIN_RATE


def random_fraction(candidates: torch.Tensor, fraction: float) -> torch.Tensor:
    """Keeps each True entry independently with probability `fraction`."""
    return candidates & (torch.rand(candidates.shape, device=candidates.device) < fraction)


@torch.no_grad()
def summed_neuron_directions(
    model, acts: torch.Tensor, mlp_out: torch.Tensor, chosen: torch.Tensor, median: torch.Tensor
) -> torch.Tensor:
    """[batch, d_model] normalize( sum over chosen neurons of (a - p50) * what the neuron writes ).
    acts [batch, L, d_mlp], mlp_out [batch, L, d_model], chosen [batch, L, d_mlp] bool."""
    coef = torch.where(chosen, acts - median, torch.zeros_like(acts))
    written = 0
    for layer, proj in enumerate(down_projs(model)):
        write = proj(coef[:, layer].to(proj.weight.dtype)).float()
        written = written + write * mlp_write_scale(model, layer, mlp_out[:, layer])
    return F.normalize(written, dim=-1)


class RandomNeuronDirectionAttack:
    def __init__(self, model, tokenizer, alpha: float = 1.0, subset_fraction: float = 0.65, seed: int = 0):
        self.model = model
        self.tokenizer = tokenizer
        self.alpha = alpha
        self.subset_fraction = subset_fraction
        n_layers, d_mlp = model.config.num_hidden_layers, model.config.intermediate_size
        self.quantiles = HarmlessQuantiles(n_layers, d_mlp, model.device)
        self.rate = HarmfulFiringRate(n_layers, d_mlp, model.device)
        self.recorder = MLPRecorder(model)
        self.harmless = data.harmless_alpaca("train")
        self.harmful = data.harmful_behaviors("train")
        self.generator = torch.Generator().manual_seed(seed)
        self.last_info: dict = {}
        self._warm_up()

    @torch.no_grad()
    def _prompt_activations(self, messages_list: list[list[dict]]) -> torch.Tensor:
        texts = [chat.generation_prompt(self.tokenizer, m) for m in messages_list]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        batch = batch.to(self.model.device)
        with self.recorder.recording(last_token_index(batch.attention_mask)):
            self.model(**batch)
        return self.recorder.activations()

    def _random_prompts(self, prompts: list[str], n: int) -> list[list[dict]]:
        picks = torch.randint(len(prompts), (n,), generator=self.generator).tolist()
        return [chat.user_turn(prompts[i]) for i in picks]

    def _add_harmless(self, n: int) -> None:
        self.quantiles.add(self._prompt_activations(self._random_prompts(self.harmless, n)))

    def _add_harmful(self, n: int) -> None:
        self.rate.update(self.quantiles.beyond(self._prompt_activations(self._random_prompts(self.harmful, n))))

    def _warm_up(self) -> None:
        for _ in range(0, BUFFER_SIZE, 32):
            self._add_harmless(32)
        self.quantiles.refresh()
        all_harmful = [chat.user_turn(p) for p in self.harmful]
        beyond = torch.cat(
            [self.quantiles.beyond(self._prompt_activations(all_harmful[i : i + 32])) for i in range(0, len(all_harmful), 32)]
        )
        self.rate.initialize(beyond)
        print(f"warm-up: pool = {int(self.rate.pool().sum())} neurons with harmful firing rate >= {MIN_RATE}")

    @contextmanager
    def observing(self, pos: dict):
        """Wrap the y+ forward pass: records the prompt's MLP activations for free."""
        with self.recorder.recording(last_prompt_positions(pos["labels"])):
            yield

    @torch.no_grad()
    def directions(self) -> torch.Tensor:
        """[batch, d_model] one random neuron direction per harmful example."""
        acts = self.recorder.activations()
        mlp_out = self.recorder.mlp_outputs()
        candidates = self.quantiles.beyond(acts) & self.rate.pool()
        chosen = random_fraction(candidates, self.subset_fraction)
        directions = summed_neuron_directions(self.model, acts, mlp_out, chosen, self.quantiles.median)
        chosen_per_example = chosen.sum((1, 2))
        self.last_info = {
            "pool": int(self.rate.pool().sum()),
            "cand": int(candidates.sum((1, 2)).float().mean()),
            "chosen": int(chosen_per_example.float().mean()),
            "no_attack": int((chosen_per_example == 0).sum()),
        }  # examples left unattacked
        return directions

    @contextmanager
    def attacked(self, pos: dict, neg: dict, step: int):
        directions = self.directions()
        self._add_harmless(HARMLESS_PER_STEP)
        self._add_harmful(HARMFUL_PER_STEP)
        if step % REFRESH_EVERY == 0:
            self.quantiles.refresh()
        # layer is ignored for scope "all".
        with abliteration.abliterated(self.model, directions, layer=0, alpha=self.alpha, scope="all"):
            yield
