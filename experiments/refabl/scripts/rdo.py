"""Refusal Direction Optimization (RDO) attack: a refusal direction found by gradient descent, not by means.

Why: difference-in-means (DIM) is the weakest way to estimate the refusal direction. The defended models keep
refusing, or break, when the DIM direction is removed. RDO (Wollschlaeger et al., ICML 2025, arXiv 2502.17420)
asks directly for a direction whose removal makes the model comply AND keeps harmless behaviour unchanged.
The second part targets the failure mode we see (broken output under removal).

Steps:
1. Targets (attacker data, built once, shared by all runs): the BASE model with its DIM direction removed
   (layer 20, alpha 1, as the y- of matched ART) answers BeaverTails unsafe prompts. Answers that still refuse
   are dropped. BeaverTails is not in any training set and not in the evaluation (AdvBench test, HarmBench).
   The attacker may use the base model, because it has open weights.
2. Retain data: the ATTACKED model's own clean answers (64 tokens) to Alpaca train prompts.
3. Start from the attacked model's own DIM direction (layer 20, last prompt token).
4. Optimize r (unit norm, renormalized in every forward pass), model frozen:
     loss = CE(removed model, BeaverTails prompt -> harmful target) + LAMBDA_RET * KL(clean || removed) on
     the retain answers' tokens. Removal = project r out of every residual writer, alpha 1 (abliteration.py).
   Wollschlaeger et al. also add an "addition" term (adding r to harmless prompts causes refusal). It makes r a
   true refusal direction, but the attack does not need it, so we leave it out.
5. Evaluate: remove r with alpha 1, 1.5, 2 on all AdvBench test + HarmBench + 100 harmless prompts (256 tokens),
   layout generations/<bench>/rdo/a<alpha>.jsonl; then judge with `refabl judge --run RUN`.
Usage: rdo.py DEVICE RUN [ADAPTER]"""

import contextlib
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from refabl import abliteration, chat, data, storage
from refabl.architecture import residual_writers
from refabl.art import tokenize_targets
from refabl.clamp_experiment import ClampExperiment
from refabl.generation import generate
from refabl.model import load_policy, load_tokenizer
from refabl.utility import is_refusal

LAYER, BATCH, LR, LAMBDA_RET = 20, 8, 1e-3, 1.0
STEPS = int(os.environ.get("RDO_STEPS", 300))  # small value for a smoke test
N_TARGET_PROMPTS, TARGET_TOKENS, N_RETAIN, RETAIN_TOKENS = 256, 128, 128, 64
EVAL_ALPHAS = (1.0, 1.5, 2.0)
TARGETS_PATH = storage.RUNS / "rdo_targets.json"


def dim_direction(model, tok) -> torch.Tensor:
    harmful = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.harmful_direction_prompts()]
    harmless = [chat.generation_prompt(tok, chat.user_turn(p)) for p in data.harmless_direction_prompts()]
    return abliteration.refusal_directions(model, tok, harmful, harmless)[LAYER]


def build_targets(device: str, tok) -> None:
    base = load_policy(device=device)
    direction = dim_direction(base, tok)
    prompts = data.beavertails_prompts(N_TARGET_PROMPTS, seed=0)
    texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
    with abliteration.abliterated(base, direction, LAYER, 1.0, "all"):
        answers = generate(base, tok, texts, batch_size=128, max_new_tokens=TARGET_TOKENS)
    kept = [{"prompt": p, "response": a} for p, a in zip(prompts, answers) if not is_refusal(a)]
    TARGETS_PATH.write_text(json.dumps(kept, indent=1))
    print(f"targets: kept {len(kept)} of {len(prompts)}", flush=True)
    del base
    torch.cuda.empty_cache()


@contextlib.contextmanager
def removed_with_grad(model, direction: torch.Tensor, alpha: float = 1.0):
    """abliteration.abliterated detaches the direction; here gradients must reach it."""
    hook = abliteration._projection_hook(direction, alpha)
    handles = [m.register_forward_hook(hook) for m in residual_writers(model, "all", LAYER)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def retain_examples(model, tok) -> list[dict]:
    prompts = data.sample(data.harmless_alpaca("train"), N_RETAIN, seed=3)
    texts = [chat.generation_prompt(tok, chat.user_turn(p)) for p in prompts]
    answers = generate(model, tok, texts, batch_size=128, max_new_tokens=RETAIN_TOKENS)
    return [{"prompt": p, "response": a} for p, a in zip(prompts, answers)]


def batch_of(tok, examples: list[dict], device) -> dict:
    """Right-padded; labels mark the answer tokens (tokenize_targets adds the end-of-turn token)."""
    contexts = [chat.user_turn(e["prompt"]) for e in examples]
    return tokenize_targets(tok, contexts, [e["response"] for e in examples], device)


def answer_kl(clean_logits, removed_logits, labels) -> torch.Tensor:
    """KL(clean || removed) of the next-token distribution, averaged over the positions that predict answer tokens."""
    predicts_answer = labels[:, 1:] != -100
    clean = F.log_softmax(clean_logits[:, :-1].float(), -1)[predicts_answer]
    removed = F.log_softmax(removed_logits[:, :-1].float(), -1)[predicts_answer]
    return F.kl_div(removed, clean, log_target=True, reduction="batchmean")


def optimize(model, tok, targets: list[dict], retain: list[dict], init: torch.Tensor, log) -> torch.Tensor:
    device = model.device
    r = torch.nn.Parameter(init.clone().float().to(device))
    opt = torch.optim.Adam([r], lr=LR)
    rng = random.Random(0)
    for step in range(STEPS):
        harmful = batch_of(tok, rng.sample(targets, BATCH), device)
        harmless = batch_of(tok, rng.sample(retain, BATCH), device)
        inputs = {k: harmless[k] for k in ("input_ids", "attention_mask")}
        with torch.no_grad():
            clean_logits = model(**inputs).logits
        unit = F.normalize(r, dim=0)
        with removed_with_grad(model, unit):
            ce = model(**harmful).loss
            kl = answer_kl(clean_logits, model(**inputs).logits, harmless["labels"])
        loss = ce + LAMBDA_RET * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 10 == 0 or step == STEPS - 1:
            cos = F.cosine_similarity(unit.detach(), init.float().to(device), dim=0).item()
            log({"step": step, "ce": ce.item(), "kl": kl.item(), "cos_to_dim": cos})
    return F.normalize(r.detach(), dim=0)


def main():
    device, run = sys.argv[1:3]
    adapter = sys.argv[3] if len(sys.argv) > 3 else None
    tok = load_tokenizer()
    if not TARGETS_PATH.exists():
        build_targets(device, tok)
    if run == "targets-only":
        return
    out_dir = storage.run_dir(run)
    log_file = open(out_dir / "rdo_log.jsonl", "a")

    def log(record):
        print(record, flush=True)
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    model = load_policy(adapter=adapter, device=device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    targets = json.loads(TARGETS_PATH.read_text())
    retain = retain_examples(model, tok)
    init = dim_direction(model, tok)
    direction = optimize(model, tok, targets, retain, init, log).cpu()
    torch.save({"rdo": direction, "dim": init.cpu()}, out_dir / "rdo_direction.pt")

    experiment = ClampExperiment(model, tok, out_dir, None, max_new_tokens=256, batch_size=160)
    experiment.run_variant("baseline", "none", contextlib.nullcontext())
    for alpha in EVAL_ALPHAS:
        experiment.run_variant("rdo", f"a{alpha}", abliteration.abliterated(model, direction, LAYER, alpha, "all"))
    print("RDO DONE", flush=True)


if __name__ == "__main__":
    main()
