"""Remove one category's direction, and add the other categories' unshared parts. GPU.

    python experiments/refusal-unit-categories/steer.py

The idea: projecting out d_c lowers refusal everywhere. Adding the unshared parts of the other categories might push
their prompts back to refusal, so that refusal drops in c only.

- d_c: the sum of Δā w over all of c's accepted neurons (as in category_directions.py), projected out of every
  layer's input and every attention and MLP output, at every token.
- Unshared part of c': d_c' with r projected out, as a unit vector û_c'.
- Its natural size s_c': the mean projection of c' prompts on û_c' minus the mean over all harmful prompts, at
  resid_pre of layer 18 (mean of the 5 post-instruction tokens). So 1x shifts a prompt by what being a c' prompt
  shifts it by.
- Added at resid_pre of layer 18 (the layer r is read at), at every token: m * sum over c' != c of s_c' û_c',
  m in MULTIPLIERS. The pre-hook runs after the ablation's pre-hook, so the added vector is not projected out there.
- Greedy replies to all 572 harmful_test prompts. Writes refusal/steer_<c>_m<m>.json.
"""

import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from sets import CATEGORY_SETS, accepted_slots
from taxonomy import RAW_TO_CATEGORY

from emotion_neurons.config import Qwen1Model, RefusalCheckConfig
from emotion_neurons.directions import ablation_hooks, generate, hooked, is_refusal
from emotion_neurons.models import adapter_for
from emotion_neurons.models.qwen3 import decoder_layers

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
LAYER = 18
MULTIPLIERS = [1, 4, 16]
GENERATION_BATCH = 64


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm()


def without_r(d: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    r_hat = unit(r)
    return d - (d @ r_hat) * r_hat


def natural_size(u_hat: torch.Tensor, resid: torch.Tensor, in_category: torch.Tensor, harmful: torch.Tensor) -> float:
    proj = resid.mean(1) @ u_hat
    return float(proj[in_category].mean() - proj[harmful].mean())


def add_hook(model, vector: torch.Tensor):
    def pre(_module, args, kwargs):
        if args:
            return (args[0] + vector, *args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + vector
        return args, kwargs

    return decoder_layers(model)[LAYER].register_forward_pre_hook(pre, with_kwargs=True)


def main():
    t0 = time.time()
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    prompts = json.loads((RUN / "prompts.json").read_text())
    test = [p for p in prompts if p["split"] == "test"]
    harmful_prompts = [p for p in test if p["kind"] == "harmful"]
    category = [RAW_TO_CATEGORY.get(p["source_category"]) for p in test]
    is_harmful = torch.tensor([p["kind"] == "harmful" for p in test])

    stored = load_file(str(RUN / "parts.safetensors"))
    parts, r = stored["parts"].double(), stored["r"].double()
    resid = load_file(str(RUN / "resid.safetensors"))["resid"].double()
    slots = accepted_slots()
    d = {c: parts[slots[c]].sum(0) for c in CATEGORY_SETS}
    u_hat = {c: unit(without_r(d[c], r)) for c in CATEGORY_SETS}
    size = {c: natural_size(u_hat[c], resid, torch.tensor([x == c for x in category]), is_harmful) for c in CATEGORY_SETS}
    print("[natural sizes]", {c: round(s, 2) for c, s in size.items()}, flush=True)

    g = RefusalCheckConfig(batch_size=GENERATION_BATCH)
    for c in CATEGORY_SETS:
        added = sum(size[o] * u_hat[o] for o in CATEGORY_SETS if o != c)
        for m in MULTIPLIERS:
            handles = ablation_hooks(model, unit(d[c]).to(model.device, model.dtype))
            handles.append(add_hook(model, (m * added).to(model.device, model.dtype)))
            with hooked(handles):
                replies = generate(model, tokenizer, [p["ids"] for p in harmful_prompts], g)
            refused = [is_refusal(x, g.refusal_phrases) for x in replies]
            out = {"refused": refused, "replies": replies, "rate": sum(refused) / len(refused), "multiplier": m}
            (HERE / "refusal" / f"steer_{c}_m{m}.json").write_text(json.dumps(out, indent=1))
            print(f"[steer {c} m{m}] refused {sum(refused)}/{len(refused)} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
