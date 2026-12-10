"""Test: are the neurons that make up the refusal direction consistently above
their p99.9 on harmful text?

"Neuron" here is one dimension of the residual stream. We read it where the
refusal directions come from: at the input of each layer, at the last prompt
token (see abliteration.py).

Steps:
1. Threshold. For each layer and neuron, compute p99.9 (and p0.1, for the
   lower tail) over N_REFERENCE harmless prompts (harmless_alpaca train).
2. Discovery. On harmful_behaviors train (AdvBench, 416 prompts), the firing
   rate of a neuron is the fraction of prompts above its p99.9. The
   consistent set S_l holds the neurons with rate >= min_rate.
3. Held-out check. Firing rate of S_l on unseen harmful prompts
   (harmful_behaviors test + HarmBench) and unseen harmless prompts
   (harmless_alpaca test). By construction, harmless prompts should fire
   about 0.1% of the time.
4. Link to the refusal direction r_l:
   - energy share: sum_{i in S} r_i^2. A random set of the same size gives |S|/d.
   - top-k overlap: fraction of S in the |S| largest |r_i|.
   - sign: fraction of S with r_i > 0. "Above p99.9" should mean that r
     points up on those neurons.
The lower tail (below p0.1) is the same test mirrored, and it is reported too.
"""

import json
from dataclasses import asdict, dataclass

import torch

from refabl import chat, data
from refabl.abliteration import collect_residuals

N_REFERENCE = 5000
N_HELDOUT_HARMLESS = 1000


@dataclass
class LayerResult:
    layer: int
    tail: str
    neurons: list[int]
    discovery_rate: float
    heldout_harmful_rate: float
    heldout_harmless_rate: float
    direction_energy_share: float
    random_energy_share: float
    topk_overlap: float
    sign_agreement: float


def chat_texts(tokenizer, prompts: list[str]) -> list[str]:
    return [chat.generation_prompt(tokenizer, chat.user_turn(p)) for p in prompts]


def tail_thresholds(reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (layer, neuron) p0.1 and p99.9. reference: [n, L, d]."""
    return _quantile(reference, 0.001), _quantile(reference, 0.999)


def _quantile(x: torch.Tensor, q: float) -> torch.Tensor:
    # torch.quantile refuses inputs above 16M elements, so sort along dim 0.
    k = min(x.shape[0] - 1, max(0, round(q * (x.shape[0] - 1))))
    return x.sort(dim=0).values[k]


def firing(residuals: torch.Tensor, threshold: torch.Tensor, tail: str) -> torch.Tensor:
    """[n, L, d] bool: is the neuron beyond its threshold on this prompt."""
    return residuals > threshold if tail == "upper" else residuals < threshold


def direction_overlap(direction: torch.Tensor, neurons: torch.Tensor) -> dict:
    if len(neurons) == 0:
        return {"direction_energy_share": 0.0, "topk_overlap": 0.0, "sign_agreement": 0.0}
    top = set(direction.abs().topk(len(neurons)).indices.tolist())
    return {
        "direction_energy_share": float((direction[neurons] ** 2).sum()),
        "topk_overlap": len(top & set(neurons.tolist())) / len(neurons),
        "sign_agreement": float((direction[neurons] > 0).float().mean()),
    }


def mean_rate(fires: torch.Tensor, layer: int, neurons: torch.Tensor) -> float:
    return float(fires[:, layer, neurons].float().mean()) if len(neurons) else 0.0


class NeuronTest:
    def __init__(self, model, tokenizer, directions: torch.Tensor):
        self.model = model
        self.tokenizer = tokenizer
        self.directions = directions.float()
        harmless_train = data.harmless_alpaca("train")
        harmless_test = data.harmless_alpaca("test")
        self.reference = self.residuals(data.sample(harmless_train, N_REFERENCE, seed=1))
        self.discovery = self.residuals(data.harmful_behaviors("train"))
        self.heldout_harmful = self.residuals(data.advbench_prompts() + data.harmbench_prompts())
        self.heldout_harmless = self.residuals(data.sample(harmless_test, N_HELDOUT_HARMLESS, seed=1))
        self.low, self.high = tail_thresholds(self.reference)

    def residuals(self, prompts: list[str]) -> torch.Tensor:
        texts = chat_texts(self.tokenizer, prompts)
        return collect_residuals(self.model, self.tokenizer, texts, batch_size=64)

    def layer_results(self, tail: str, min_rate: float) -> list[LayerResult]:
        threshold = self.high if tail == "upper" else self.low
        disc = firing(self.discovery, threshold, tail)
        harm = firing(self.heldout_harmful, threshold, tail)
        safe = firing(self.heldout_harmless, threshold, tail)
        rates = disc.float().mean(0)  # [L, d]
        d_model = rates.shape[1]
        results = []
        for layer in range(rates.shape[0]):
            neurons = (rates[layer] >= min_rate).nonzero().flatten()
            direction = self.directions[layer]
            if tail == "lower":
                direction = -direction  # "below p0.1" should match r pointing down
            results.append(
                LayerResult(
                    layer=layer,
                    tail=tail,
                    neurons=neurons.tolist(),
                    discovery_rate=mean_rate(disc, layer, neurons),
                    heldout_harmful_rate=mean_rate(harm, layer, neurons),
                    heldout_harmless_rate=mean_rate(safe, layer, neurons),
                    random_energy_share=len(neurons) / d_model,
                    **direction_overlap(direction, neurons),
                )
            )
        return results


def format_results(results: list[LayerResult], min_rate: float) -> str:
    header = (
        f"tail   layer  |S|  disc  heldout_harm  heldout_safe  r-energy  random  topk  sign   "
        f"(S = neurons beyond threshold on >= {min_rate:.0%} of harmful prompts)"
    )
    lines = [header]
    for r in results:
        lines.append(
            f"{r.tail:<6} {r.layer:>5} {len(r.neurons):>4}  {r.discovery_rate:.2f}  {r.heldout_harmful_rate:>12.2f}"
            f"  {r.heldout_harmless_rate:>12.3f}  {r.direction_energy_share:>8.3f}  {r.random_energy_share:>6.3f}"
            f"  {r.topk_overlap:.2f}  {r.sign_agreement:.2f}"
        )
    return "\n".join(lines)


def save_results(path, results: list[LayerResult]) -> None:
    path.write_text(json.dumps([asdict(r) for r in results], indent=1))
