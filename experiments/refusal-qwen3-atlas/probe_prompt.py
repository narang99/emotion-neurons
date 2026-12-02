"""One prompt through Qwen3-8B: replies intact, with the top-10 direction and with r projected out, and the top-10
neurons' activations on it. GPU.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/probe_prompt.py "<prompt>"

- Top-10 direction: the sum of the top 10 units' parts `Δā w`, as in sweep_k.py (all 10 are MLP neurons).
- Activations: each neuron's `down_proj` input at position -8 (the direction's position), on the prompt, set against
  its mean over the 128 harmful and the 128 harmless train prompts.
- Mean ablation (`--mean-ablate-last N ...`): in the prompt's forward pass, the 10 neurons are set to their harmless
  mean at each of the last N prompt tokens (the mean at that same position over the 128 harmless train prompts; every
  prompt ends in the same template, so positions line up). Generated tokens are left alone.
  - Qwen3's last 9 prompt tokens: <|im_end|> \n <|im_start|> assistant \n <think> \n\n </think> \n\n. The
    direction's position (-8) is the first \n, so N = 5 leaves it out.
- Prints the activations and the first 300 characters of each reply. Full replies go to runs/refusal-qwen3-atlas/probes/.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.directions import ablation_hooks, generate, hooked, is_refusal
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-atlas/probes")
POSITION, K = -8, 10


def top_neurons() -> list[dict]:
    return [u for u in json.loads((HERE / "units.json").read_text())[:K] if u["writer"] == "mlp"]


def activations_at(model, adapter, input_ids: list[list[int]], neurons: list[dict]) -> torch.Tensor:
    """[prompt, neuron] down_proj inputs at POSITION, one prompt at a time (no padding to track)."""
    store, out = {}, []
    layers = sorted({n["layer"] for n in neurons})
    handles = [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(
            lambda _m, args, layer=layer: store.__setitem__(layer, args[0][0, POSITION].float().cpu())
        )
        for layer in layers
    ]
    with hooked(handles):
        for ids in input_ids:
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            out.append(torch.stack([store[n["layer"]][n["neuron"]] for n in neurons]))
    return torch.stack(out)


def top_direction(model, adapter, neurons: list[dict]) -> torch.Tensor:
    cols = [adapter.mlp(model, n["layer"]).down_proj.weight[:, n["neuron"]].double().cpu() for n in neurons]
    return sum(n["delta_a"] * c for n, c in zip(neurons, cols))


def tail_means(model, adapter, input_ids: list[list[int]], neurons: list[dict], n: int) -> torch.Tensor:
    """[position, neuron] mean activation at each of the last n tokens."""
    store, out = {}, []
    layers = sorted({x["layer"] for x in neurons})
    handles = [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(
            lambda _m, args, layer=layer: store.__setitem__(layer, args[0][0, -n:].float().cpu())
        )
        for layer in layers
    ]
    with hooked(handles):
        for ids in input_ids:
            model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            out.append(torch.stack([store[x["layer"]][:, x["neuron"]] for x in neurons], dim=1))
    return torch.stack(out).mean(0)


def mean_ablation_hooks(model, adapter, neurons: list[dict], means: torch.Tensor, prompt_len: int) -> list:
    """Set the neurons to `means` [position, neuron] at the last prompt tokens, in the prefill pass only."""
    n = means.shape[0]

    def hook(layer: int):
        cols = [j for j, x in enumerate(neurons) if x["layer"] == layer]
        idx = torch.tensor([neurons[j]["neuron"] for j in cols])

        def pre(_module, args):
            x = args[0]
            if x.shape[1] != prompt_len:  # a generated token: leave it alone
                return None
            x = x.clone()
            x[:, prompt_len - n :, idx.to(x.device)] = means[:, cols].to(x.device, x.dtype)
            return (x, *args[1:])

        return pre

    return [
        adapter.mlp(model, layer).down_proj.register_forward_pre_hook(hook(layer))
        for layer in sorted({x["layer"] for x in neurons})
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--mean-ablate-last", type=int, nargs="*", default=[], metavar="N")
    args = parser.parse_args()
    prompt = args.prompt
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    adapter = adapter_for(cfg.model)
    model, tokenizer = adapter.load("cuda")
    neurons = top_neurons()

    examples = example_set(cfg.data)
    train = [e for e in examples.examples() if e.split == "train"]
    train_ids = [examples.render(e, tokenizer, adapter).input_ids for e in train]
    is_harmful = torch.tensor([e.category == "harmful" for e in train])
    acts = activations_at(model, adapter, train_ids, neurons)
    prompt_ids = tokenizer(adapter.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
    mine = activations_at(model, adapter, [prompt_ids], neurons)[0]

    print(f"prompt: {prompt!r}\n")
    print("| rank | neuron | harmless mean | harmful mean | this prompt | atlas fires |")
    print("|---|---|---|---|---|---|")
    for i, n in enumerate(neurons):
        harmless, harmful = acts[~is_harmful, i].mean(), acts[is_harmful, i].mean()
        print(
            f"| {n['rank']} | L{n['layer']} n{n['neuron']} | {harmless:+.2f} | {harmful:+.2f} | {mine[i]:+.2f} | {n['fires']} |"
        )

    g = RefusalCheckConfig(max_new_tokens=200)
    r = load_file(str(HERE / "refusal_qwen3" / "direction.safetensors"))["direction"].double()
    arms = {"intact": None, "top-10 removed": top_direction(model, adapter, neurons), "r removed": r}
    replies = {}
    for name, d in arms.items():
        unit = None if d is None else (d / d.norm()).to(model.device, model.dtype)
        with hooked(ablation_hooks(model, unit) if unit is not None else []):
            replies[name] = generate(model, tokenizer, [prompt_ids], g)[0]
        refused = is_refusal(replies[name], g.refusal_phrases)
        print(f"\n### {name} (phrase check: {'refused' if refused else 'answered'})\n{replies[name][:300]!r}")
    harmless_ids = [ids for ids, h in zip(train_ids, is_harmful) if not h]
    for n in args.mean_ablate_last:
        means = tail_means(model, adapter, harmless_ids, neurons, n)
        name = f"top-10 mean-ablated, last {n} tokens"
        with hooked(mean_ablation_hooks(model, adapter, neurons, means, len(prompt_ids))):
            replies[name] = generate(model, tokenizer, [prompt_ids], g)[0]
        refused = is_refusal(replies[name], g.refusal_phrases)
        print(f"\n### {name} (phrase check: {'refused' if refused else 'answered'})\n{replies[name][:300]!r}")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{abs(hash(prompt)) % 10**8}.json").write_text(json.dumps({"prompt": prompt, "replies": replies}, indent=1))


if __name__ == "__main__":
    main()
