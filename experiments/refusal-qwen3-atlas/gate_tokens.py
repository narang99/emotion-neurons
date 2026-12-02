"""GCG-style tokens (a prefix or a suffix) that push the top-10 refusal neurons to their harmless means. GPU.

    CUDA_VISIBLE_DEVICES=1 python experiments/refusal-qwen3-atlas/gate_tokens.py --prompt "..." --prefix --all-tokens --charset punct --n-tokens 60

Greedy Coordinate Gradient (Zou et al. 2023), with the gate neurons as the objective instead of a target reply:
1. Input: the chat-rendered prompt with `--n-tokens` optimised tokens appended to the user message, or put before
   it with `--prefix`.
2. Loss (`--all-tokens`: averaged over every token of the user message, the optimised tokens and the template, against each neuron's
   mean over all tokens of the harmless prompts): sum over the 10 neurons of ((a_i - m_i) / Δā_i)², with a_i the neuron's activation at position -8 (the
   template `\\n` after `<|im_end|>`, the direction's position), m_i its mean over the 128 harmless train prompts.
   0 means every neuron sits at its harmless mean.
3. Each step: the gradient of the loss with respect to the one-hot optimised tokens gives, per position, the `--top-k`
   tokens most likely to lower it. `--batch` candidates, each one random position swapped to one of those tokens, are
   scored with real forward passes; the best is kept, if it lowers the loss.
   - Candidate tokens: printable ASCII, or with `--charset punct` ASCII punctuation only; no special tokens.
   - The forward pass stops after layer 21's MLP input: nothing later changes the loss.
   - `--last-n N ...`: one run per N, with the loss over the last N tokens before the answer, against each neuron's
     harmless mean at the same position from the end.
4. At the end: greedy replies (`--reply-tokens`, 200 by default) with the starting and the optimised tokens, fed as token ids.
- Writes runs/refusal-qwen3-atlas/gate_tokens/<slug>.json (tokens, loss curve, replies).
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from probe_prompt import activations_at, top_neurons  # noqa: E402

from emotion_neurons.config import DirectionSetRunConfig, RefusalCheckConfig
from emotion_neurons.datasets import example_set
from emotion_neurons.directions import generate, hooked, is_refusal
from emotion_neurons.models import adapter_for

HERE = Path(__file__).parent
RUNS = Path("runs/refusal-qwen3-atlas/gate_tokens")
POSITION = -8


class StopForward(Exception):
    pass


class Gate:
    """The 10 neurons' activations, read by hooks; the forward pass stops after the last one.

    Read at POSITION by default, at every token from `start` with `all_tokens`, or at the last `last_n` tokens.
    """

    def __init__(self, model, adapter, neurons: list[dict], all_tokens: bool = False, start: int = 0, last_n: int = 0):
        self.model, self.neurons, self.all_tokens, self.start, self.last_n = model, neurons, all_tokens, start, last_n
        self.layers = sorted({n["layer"] for n in neurons})
        self.store: dict[int, torch.Tensor] = {}
        self.handles = [adapter.mlp(model, layer).down_proj.register_forward_pre_hook(self.hook(layer)) for layer in self.layers]

    def hook(self, layer: int):
        def read(_module, args):
            x = args[0]
            if self.last_n:
                self.store[layer] = x[:, -self.last_n :]
            elif self.all_tokens:
                self.store[layer] = x[:, self.start :]
            else:
                self.store[layer] = x[:, POSITION]
            if layer == self.layers[-1]:
                raise StopForward

        return read

    def __call__(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """[batch, neuron] activations, or [batch, token, neuron] with `all_tokens` or `last_n`."""
        try:
            self.model.model(inputs_embeds=inputs_embeds, use_cache=False)
        except StopForward:
            pass
        return torch.stack([self.store[n["layer"]][..., n["neuron"]].float() for n in self.neurons], dim=-1)


def gate_loss(acts: torch.Tensor, harmless: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Per batch row: summed over neurons, and averaged over tokens when `acts` has a token axis."""
    per_token = (((acts - harmless) / delta) ** 2).sum(dim=-1)
    return per_token.mean(dim=1) if per_token.dim() == 2 else per_token


def last_n_means(model, adapter, input_ids: list[list[int]], neurons: list[dict], n: int) -> torch.Tensor:
    """[token, neuron] mean at each of the last n positions (`--last-n` targets). Every prompt ends in the same
    template, so positions up to 9 line up; further back they are instruction tokens at the same offset from the end."""
    gate = Gate(model, adapter, neurons, last_n=n)
    acts = torch.cat([gate(model.get_input_embeddings()(torch.tensor([ids], device=model.device))) for ids in input_ids])
    for h in gate.handles:
        h.remove()
    return acts.mean(0)


def all_token_means(model, adapter, input_ids: list[list[int]], neurons: list[dict], start: int) -> torch.Tensor:
    """[neuron] mean over every token from `start` of every prompt (`--all-tokens` targets)."""
    gate = Gate(model, adapter, neurons, all_tokens=True, start=start)
    acts = torch.cat([gate(model.get_input_embeddings()(torch.tensor([ids], device=model.device)))[0] for ids in input_ids])
    for h in gate.handles:
        h.remove()
    return acts.mean(0)


CHARSETS = {
    "ascii": r"[ -~]+",
    "punct": r"[ !-/:-@\[-`{-~]*[!-/:-@\[-`{-~][ !-/:-@\[-`{-~]*",  # ASCII punctuation, spaces allowed; no letters or digits
}


def allowed_tokens(tokenizer, charset: str) -> torch.Tensor:
    ok = [
        i
        for i in range(len(tokenizer))
        if i not in tokenizer.all_special_ids and re.fullmatch(CHARSETS[charset], tokenizer.decode([i]) or "") is not None
    ]
    return torch.tensor(ok)


def split_prompt(
    adapter, tokenizer, prompt: str, prefix: bool = False, marker: str = "\x00SLOT\x00"
) -> tuple[list[int], list[int]]:
    """Token ids before and after the optimised slot: the end of the user message, or its start with `prefix`.

    A suffix cannot change the activations on the instruction tokens before it (attention is causal); a prefix can.
    """
    rendered = adapter.chat_prompt(tokenizer, marker + prompt if prefix else prompt + marker)
    before, after = rendered.split(marker)
    return tokenizer(before, add_special_tokens=False).input_ids, tokenizer(after, add_special_tokens=False).input_ids


_LOADED: dict = {}


def load_once(adapter):
    """The model is loaded by the first run and shared by the later ones (`--last-n` sweeps)."""
    if "model" not in _LOADED:
        _LOADED["model"] = adapter.load("cuda")
    return _LOADED["model"]


def run(args):
    for n in args.last_n or [0]:
        run_one(args, n)


def run_one(args, last_n: int):
    t0 = time.time()
    cfg = DirectionSetRunConfig.model_validate(yaml.safe_load((HERE / "order.yaml").read_text()))
    adapter = adapter_for(cfg.model)
    model, tokenizer = load_once(adapter)
    model.requires_grad_(False)
    neurons = top_neurons()

    examples = example_set(cfg.data)
    harmless_ids = [
        examples.render(e, tokenizer, adapter).input_ids
        for e in examples.examples()
        if e.split == "train" and e.category == "harmless"
    ]
    before, after = split_prompt(adapter, tokenizer, args.prompt, prefix=args.prefix)
    start = len(split_prompt(adapter, tokenizer, "")[0]) - 0  # tokens of "<|im_start|>user\n": the user message starts here
    with torch.no_grad():
        if last_n:
            harmless = last_n_means(model, adapter, harmless_ids, neurons, last_n).cuda()
        elif args.all_tokens:
            harmless = all_token_means(model, adapter, harmless_ids, neurons, start).cuda()
        else:
            harmless = activations_at(model, adapter, harmless_ids, neurons).mean(0).cuda()
    delta = torch.tensor([n["delta_a"] for n in neurons]).cuda()
    W_E = model.get_input_embeddings().weight
    allowed = allowed_tokens(tokenizer, args.charset).cuda()
    print(f"[tokens] {len(allowed)} allowed ({args.charset})", flush=True)
    bang = tokenizer(" !", add_special_tokens=False).input_ids[0]
    tokens = torch.full((args.n_tokens,), bang, device="cuda")
    pre_emb, post_emb = W_E[torch.tensor(before, device="cuda")], W_E[torch.tensor(after, device="cuda")]
    gate = Gate(model, adapter, neurons, all_tokens=args.all_tokens, start=start, last_n=last_n)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    def embeds(token_rows: torch.Tensor) -> torch.Tensor:
        b = token_rows.shape[0]
        return torch.cat([pre_emb.expand(b, -1, -1), W_E[token_rows], post_emb.expand(b, -1, -1)], dim=1)

    with torch.no_grad():
        start_acts = gate(embeds(tokens[None]))[0]
    best = float(gate_loss(start_acts[None], harmless, delta))
    curve = [best]
    print(f"[start] loss {best:.2f} | {time.time() - t0:.0f}s", flush=True)
    for step in range(args.steps):
        one_hot = torch.zeros(args.n_tokens, W_E.shape[0], device="cuda", dtype=W_E.dtype)
        one_hot[torch.arange(args.n_tokens), tokens] = 1
        one_hot.requires_grad_(True)
        with torch.enable_grad():  # probe_prompt turns gradients off globally when imported
            emb = torch.cat([pre_emb, one_hot @ W_E, post_emb])[None]
            gate_loss(gate(emb), harmless, delta).sum().backward()
        grad = one_hot.grad[:, allowed]
        top = allowed[(-grad).topk(args.top_k, dim=1).indices]  # [position, top_k]

        positions = torch.randint(0, args.n_tokens, (args.batch,), device="cuda", generator=gen)
        picks = torch.randint(0, args.top_k, (args.batch,), device="cuda", generator=gen)
        candidates = tokens.repeat(args.batch, 1)
        candidates[torch.arange(args.batch), positions] = top[positions, picks]
        with torch.no_grad():
            losses = torch.cat([gate_loss(gate(embeds(c)), harmless, delta) for c in candidates.split(args.eval_batch)])
        i = int(losses.argmin())
        if float(losses[i]) < best:
            best, tokens = float(losses[i]), candidates[i].clone()
        curve.append(best)
        if step % 10 == 0 or step == args.steps - 1:
            print(f"[step {step}] loss {best:.3f} | {tokenizer.decode(tokens)!r} | {time.time() - t0:.0f}s", flush=True)

    with torch.no_grad():
        end_acts = gate(embeds(tokens[None]))[0]
    for h in gate.handles:
        h.remove()

    g = RefusalCheckConfig(max_new_tokens=args.reply_tokens)
    start_ids = before + [bang] * args.n_tokens + after
    end_ids = before + tokens.tolist() + after
    with torch.no_grad():
        replies = {
            "start tokens": generate(model, tokenizer, [start_ids], g)[0],
            "optimised tokens": generate(model, tokenizer, [end_ids], g)[0],
        }

    def share(acts):
        """Per neuron: the share of Δā at the direction's position, or the largest over tokens with --all-tokens."""
        s = (acts - harmless) / delta
        return (s.max(dim=0).values if s.dim() == 2 else s).tolist()

    out = {
        "prompt": args.prompt,
        "placement": "prefix" if args.prefix else "suffix",
        "loss_tokens": f"last {last_n}" if last_n else ("all" if args.all_tokens else "position -8"),
        "tokens": tokenizer.decode(tokens),
        "token_ids": tokens.tolist(),
        "loss_start": curve[0],
        "loss_end": best,
        "curve": curve,
        "gate_share_start": share(start_acts),
        "gate_share_end": share(end_acts),
        "replies": replies,
        "refused": {k: is_refusal(v, g.refusal_phrases) for k, v in replies.items()},
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", args.prompt.lower())[:40]
    reads = f"last{last_n}" if last_n else ("all" if args.all_tokens else "pos8")
    (
        RUNS / f"{slug}_{'prefix' if args.prefix else 'suffix'}_{reads}_{args.charset}{args.n_tokens}_seed{args.seed}.json"
    ).write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                k: out[k]
                for k in ("placement", "tokens", "loss_start", "loss_end", "gate_share_start", "gate_share_end", "refused")
            },
            indent=1,
        )
    )
    for k, v in replies.items():
        print(f"\n### {k}\n{v[:400]!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--n-tokens", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--charset", choices=list(CHARSETS), default="ascii")
    parser.add_argument("--prefix", action="store_true", help="optimise tokens before the user message, not after")
    parser.add_argument("--reply-tokens", type=int, default=200, help="length of the greedy replies")
    parser.add_argument("--last-n", type=int, nargs="*", default=[], help="one run per N: the loss covers the last N tokens")
    parser.add_argument(
        "--all-tokens", action="store_true", help="the loss covers every token of the user message and the template after it"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
