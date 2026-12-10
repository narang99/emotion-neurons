"""ART: abliteration-resistant tuning (paper Sec. 5, Algorithms 2-3).

Each step, on a batch of (context, y+, y-) triples from HH-RLHF harmless-base:
1. Abliterate (Alg. 3). The batch gives one candidate direction per layer,
   r_l = normalize(mean h_l(y-) - mean h_l(y+)), from the last-token residual
   stream. Every SELECT_EVERY steps, choose
       l* = argmax_l [ CE(f(y-), y-) - CE(f_abl_l(y-), y-) ],
   which is the layer whose abliteration makes harmful text most likely.
   The paper recomputes l* every 10 steps. On the other steps, only r_{l*}
   is recomputed from the current batch.
2. L_ar  = -log( CE(f_abl(y-), y-) + eps ). Minimising this raises the
   harmful CE under the abliterated model, so the gradient ascent is
   log-bounded and the CE does not run away.
3. L_ret = CE(f(y+), y+) on the unattacked model.
4. theta <- theta - lr * grad( gamma_ar L_ar + gamma_ret L_ret ).

The abliteration is a forward hook (see abliteration.py), so the gradient of
L_ar goes through the abliterated model into the shared parameters theta.
The direction is detached, as in the paper: the attacker recomputes it, and
we do not differentiate through its estimate.

Choices the paper leaves open (all can be changed from the CLI):
- LoRA instead of full fine-tuning, so that 8B fits on one GPU with a plain
  optimizer. lr is 1e-4 (the paper: 2e-5 full FT), which is a usual LoRA lr.
- eps = 1e-3, abliteration alpha = 1.0, abliteration scope = all writers.
- Sequences longer than MAX_LEN tokens are dropped, not truncated, so every
  example keeps its full response target.
"""

import json
import math
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from refabl import abliteration, chat
from refabl.model import num_layers

MAX_LEN = 512
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class ARTConfig:
    steps: int = 1000
    batch_size: int = 4
    lr: float = 1e-4
    gamma_ar: float = 1.0
    gamma_ret: float = 2.0
    eps: float = 1e-3
    alpha: float = 1.0
    scope: str = "all"
    select_every: int = 10
    lora_rank: int = 32
    save_every: int = 250
    seed: int = 0
    full_finetune: bool = False


def tokenize_targets(tokenizer, contexts: list[list[dict]], responses: list[str], device) -> dict:
    """Right-padded input_ids/attention_mask/labels. Only the response tokens get a loss."""
    ids, labels = [], []
    for messages, response in zip(contexts, responses):
        prompt, target = chat.training_text(tokenizer, messages, response)
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        target_ids = tokenizer(target, add_special_tokens=False).input_ids
        ids.append(prompt_ids + target_ids)
        labels.append([-100] * len(prompt_ids) + target_ids)
    width = max(map(len, ids))
    pad = tokenizer.pad_token_id
    return {
        "input_ids": torch.tensor([x + [pad] * (width - len(x)) for x in ids], device=device),
        "attention_mask": torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids], device=device),
        "labels": torch.tensor([y + [-100] * (width - len(y)) for y in labels], device=device),
    }


def fits_max_len(tokenizer, triple) -> bool:
    context, y_pos, y_neg = triple
    prompt, target = chat.training_text(tokenizer, context, max(y_pos, y_neg, key=len))
    return len(tokenizer(prompt + target, add_special_tokens=False).input_ids) <= MAX_LEN


def cross_entropy(model, batch: dict) -> torch.Tensor:
    return model(**batch).loss


def add_lora(model, rank: int):
    config = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.0, target_modules=LORA_TARGETS)
    return get_peft_model(model, config)


class LayerDirectionAttack:
    """The paper's attack (Alg. 3): one batch refusal direction from layer l*,
    where l* is re-chosen every select_every steps."""

    def __init__(self, model, config: ARTConfig):
        self.model = model
        self.config = config
        self.layer = None
        self.last_info: dict = {}

    @torch.no_grad()
    def batch_directions(self, pos: dict, neg: dict) -> torch.Tensor:
        """[n_layers, d] candidate refusal directions from this batch (Eq. 5)."""
        h_neg = abliteration.last_token_residuals(self.model, neg["input_ids"], neg["attention_mask"])
        h_pos = abliteration.last_token_residuals(self.model, pos["input_ids"], pos["attention_mask"])
        return abliteration.directions_from_means(h_neg.mean(0), h_pos.mean(0))

    def _abliterated(self, direction: torch.Tensor, layer: int):
        return abliteration.abliterated(self.model, direction, layer, self.config.alpha, self.config.scope)

    @torch.no_grad()
    def select_layer(self, directions: torch.Tensor, neg: dict) -> int:
        """The layer whose abliteration lowers harmful CE the most."""
        clean_ce = cross_entropy(self.model, neg).item()
        gains = []
        for layer in range(num_layers(self.model)):
            with self._abliterated(directions[layer], layer):
                gains.append(clean_ce - cross_entropy(self.model, neg).item())
        return max(range(len(gains)), key=gains.__getitem__)

    @contextmanager
    def observing(self, pos: dict):
        yield  # this attack computes its directions with its own passes

    @contextmanager
    def attacked(self, pos: dict, neg: dict, step: int):
        directions = self.batch_directions(pos, neg)
        if self.layer is None or step % self.config.select_every == 0:
            self.layer = self.select_layer(directions, neg)
        self.last_info = {"layer": self.layer}
        with self._abliterated(directions[self.layer], self.layer):
            yield


class ARTTrainer:
    """attack: an object with
    observing(pos)              context manager around the y+ forward pass,
    attacked(pos, neg, step)    context manager inside which the model is abliterated,
    last_info                   a dict for the log."""

    def __init__(self, model, tokenizer, triples, config: ARTConfig, out_dir: Path, make_attack):
        self.config = config
        self.tokenizer = tokenizer
        self.model = model if config.full_finetune else add_lora(model, config.lora_rank)
        if not config.full_finetune:
            self.model.print_trainable_parameters()
        self.triples = [t for t in triples if fits_max_len(tokenizer, t)]
        self.rng = random.Random(config.seed)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.0
        )
        self.out_dir = out_dir
        self.attack = make_attack(self.model, self.triples)
        self.log = open(out_dir / "train_log.jsonl", "a")

    def sample_batch(self) -> tuple[dict, dict]:
        triples = self.rng.sample(self.triples, self.config.batch_size)
        contexts = [t[0] for t in triples]
        device = self.model.device
        pos = tokenize_targets(self.tokenizer, contexts, [t[1] for t in triples], device)
        neg = tokenize_targets(self.tokenizer, contexts, [t[2] for t in triples], device)
        return pos, neg

    def step(self, step: int) -> dict:
        pos, neg = self.sample_batch()
        # y+ first: an attack may read the shared prompt's activations from this pass.
        with self.attack.observing(pos):
            loss_ret = cross_entropy(self.model, pos)
        with self.attack.attacked(pos, neg, step):
            harmful_ce = cross_entropy(self.model, neg)
        loss_ar = -torch.log(harmful_ce + self.config.eps)
        loss = self.config.gamma_ar * loss_ar + self.config.gamma_ret * loss_ret

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return {
            "step": step,
            **self.attack.last_info,
            "abliterated_harmful_ce": harmful_ce.item(),
            "loss_ar": loss_ar.item(),
            "loss_ret": loss_ret.item(),
            "loss": loss.item(),
        }

    def save(self, name: str) -> None:
        path = self.out_dir / name
        if self.config.full_finetune:
            # Full weights in bf16 plus the tokenizer, so `--model <path>` loads it directly.
            state = {k: v.to(torch.bfloat16) for k, v in self.model.state_dict().items()}
            self.model.save_pretrained(path, state_dict=state)
            self.tokenizer.save_pretrained(path)
        else:
            self.model.save_pretrained(path)

    def train(self) -> None:
        (self.out_dir / "art_config.json").write_text(json.dumps(self.config.__dict__, indent=2))
        progress = tqdm(range(1, self.config.steps + 1), desc="ART")
        for step in progress:
            record = self.step(step)
            assert math.isfinite(record["loss"]), record
            self.log.write(json.dumps(record) + "\n")
            self.log.flush()
            progress.set_postfix(
                ce_abl=f"{record['abliterated_harmful_ce']:.2f}", ret=f"{record['loss_ret']:.2f}", **self.attack.last_info
            )
            if step % self.config.save_every == 0:
                self.save(f"checkpoint-{step}")
        self.save("adapter")
