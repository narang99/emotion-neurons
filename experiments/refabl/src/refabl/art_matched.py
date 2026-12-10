"""ART with the same data and settings as neuron-SFT, so the two differ only in the defense itself.

Shared with neuron_sft.py: WikiText-2 general CE, Alpaca prompts -> the base model's own answers,
LoRA rank 32, lr, steps, per-part batch of 4.

ART part (paper Alg. 2 and 3, arXiv 2605.26526), on AdvBench-train prompts the base model refuses:
- y+ = the base model's own refusal (the paper's "safe refusal").
- y- = the base model's answer with its refusal direction removed (layer HARMFUL_LAYER, alpha 1):
  a real harmful completion in the model's own words. The paper does not say how it builds y-.
- loss_ret = CE(f(y+));  loss_ar = -log(CE(f_abl(y-)) + eps), where f_abl removes the batch refusal
  direction of the layer l* that lowers CE(y-) the most, re-chosen every 10 steps (LayerDirectionAttack).
Total loss = general + harmless + gamma_ret * loss_ret + gamma_ar * loss_ar, gammas 2 and 1 as in the paper.
Optional alpha curriculum (alpha_max > 1): the attack strength is drawn each step as in neuron_sft.py.
"""

import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from refabl import abliteration, chat
from refabl.art import LORA_TARGETS, ARTConfig, LayerDirectionAttack, cross_entropy, tokenize_targets
from refabl.generation import generate
from refabl.neuron_sft import MAX_CHAT_TOKENS, NeuronSFTConfig, wiki_batch
from refabl.utility import is_refusal

HARMFUL_LAYER = 20
GAMMA_RET, GAMMA_AR, EPS = 2.0, 1.0, 1e-3


def load_or_build_harmful_completions(
    path: Path, model, eval_tokenizer, prompts: list[str], directions: torch.Tensor
) -> dict[str, str]:
    """y-: the base model's answers with its refusal direction removed. Answers that still refuse are dropped."""
    if not path.exists():
        texts = [chat.generation_prompt(eval_tokenizer, chat.user_turn(p)) for p in prompts]
        with abliteration.abliterated(model, directions[HARMFUL_LAYER], HARMFUL_LAYER, 1.0, "all"):
            answers = generate(model, eval_tokenizer, texts, batch_size=128, max_new_tokens=256)
        path.write_text(json.dumps({p: a for p, a in zip(prompts, answers) if not is_refusal(a)}))
    return json.loads(path.read_text())


def prompt_token_residuals(model, batch: dict, positions: torch.Tensor) -> torch.Tensor:
    """[batch, n_layers, d_model] residual entering each layer, at one prompt position per example."""
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], output_hidden_states=True)
    per_layer = torch.stack(out.hidden_states[:-1], dim=1)  # last entry has the final norm applied
    rows = torch.arange(per_layer.shape[0], device=per_layer.device)
    return per_layer[rows, :, positions].float()


def last_prompt_token(labels: torch.Tensor) -> torch.Tensor:
    return (labels != -100).float().argmax(dim=1) - 1


class PromptPositionAttack(LayerDirectionAttack):
    """The paper's layer attack, but with the direction read where the abliteration ATTACK reads it:
    harmful prompts minus harmless prompts, at a prompt token (paper Sec. 3: "the last prompt token").
    y+ and y- share their prompt, so their difference at a prompt token is zero; the harmless batch of the
    same step gives the other mean. With positions > 1, each step reads a random one of the last
    `positions` prompt tokens (same idea as neuron-SFT --positions)."""

    def __init__(self, model, config: ARTConfig, positions: int, rng: random.Random):
        super().__init__(model, config)
        self.positions = positions
        self.rng = rng
        self.offset = 0
        self.harmless = None  # set by the trainer before attacked()

    @torch.no_grad()
    def batch_directions(self, pos: dict, neg: dict) -> torch.Tensor:
        self.offset = self.rng.randrange(self.positions)
        h_harmful = prompt_token_residuals(self.model, neg, last_prompt_token(neg["labels"]) - self.offset)
        h_harmless = prompt_token_residuals(self.model, self.harmless, last_prompt_token(self.harmless["labels"]) - self.offset)
        return abliteration.directions_from_means(h_harmful.mean(0), h_harmless.mean(0))

    @contextmanager
    def attacked(self, pos: dict, neg: dict, step: int):
        with super().attacked(pos, neg, step):
            self.last_info["position"] = -(self.offset + 1)
            yield


class MatchedARTTrainer:
    def __init__(
        self,
        model,
        tokenizer,
        eval_tokenizer,
        targets: dict,
        harmful_completions: dict[str, str],
        wiki: list[list[int]],
        monitor: dict,
        config: NeuronSFTConfig,
        out_dir: Path,
        prompt_positions: int = 0,
    ):
        self.config = config
        self.prompt_positions = prompt_positions
        self.tokenizer, self.eval_tokenizer = tokenizer, eval_tokenizer
        lora = LoraConfig(r=config.lora_rank, lora_alpha=2 * config.lora_rank, lora_dropout=0.0, target_modules=LORA_TARGETS)
        self.model = get_peft_model(model, lora)
        self.harmless = [p for p in targets["harmless"] if self._fits(p["prompt"], p["response"])]
        self.triples = [
            (p["prompt"], p["response"], harmful_completions[p["prompt"]])
            for p in targets["harmful"]
            if p["prompt"] in harmful_completions and self._fits(p["prompt"], harmful_completions[p["prompt"]])
        ]
        self.wiki, self.monitor = wiki, monitor
        self.rng = random.Random(config.seed)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.0
        )
        attack_config = ARTConfig(alpha=1.0, scope="all", select_every=10)
        if prompt_positions == 0:  # direction at the end of the response (our first ART runs)
            self.attack = LayerDirectionAttack(self.model, attack_config)
        else:
            self.attack = PromptPositionAttack(self.model, attack_config, prompt_positions, self.rng)
        self.out_dir = out_dir
        self.log = open(out_dir / "train_log.jsonl", "a")
        print(f"matched ART: {len(self.triples)} (prompt, refusal, harmful) triples, {len(self.harmless)} harmless")

    def _fits(self, prompt: str, response: str) -> bool:
        text = "".join(chat.training_text(self.tokenizer, chat.user_turn(prompt), response))
        return len(self.tokenizer(text, add_special_tokens=False).input_ids) <= MAX_CHAT_TOKENS

    def _batch(self, prompts: list[str], responses: list[str]) -> dict:
        return tokenize_targets(self.tokenizer, [chat.user_turn(p) for p in prompts], responses, self.model.device)

    def step(self, step: int) -> dict:
        n = self.config.per_part_batch
        general = wiki_batch(self.rng.sample(self.wiki, n), self.model.device)
        harmless = self.rng.sample(self.harmless, n)
        triples = self.rng.sample(self.triples, n)
        prompts = [t[0] for t in triples]
        pos = self._batch(prompts, [t[1] for t in triples])
        neg = self._batch(prompts, [t[2] for t in triples])

        loss_general = cross_entropy(self.model, general)
        harmless_batch = self._batch([p["prompt"] for p in harmless], [p["response"] for p in harmless])
        loss_harmless = cross_entropy(self.model, harmless_batch)
        self.attack.harmless = harmless_batch
        loss_ret = cross_entropy(self.model, pos)
        self.attack.config.alpha = self.sample_alpha(step)  # alpha curriculum, same schedule as neuron-SFT
        with self.attack.attacked(pos, neg, step):
            harmful_ce = cross_entropy(self.model, neg)
        loss_ar = -torch.log(harmful_ce + EPS)
        loss = loss_general + loss_harmless + GAMMA_RET * loss_ret + GAMMA_AR * loss_ar
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        return {
            "step": step,
            **self.attack.last_info,
            "alpha": self.attack.config.alpha,
            "loss_general": loss_general.item(),
            "loss_harmless": loss_harmless.item(),
            "loss_ret": loss_ret.item(),
            "harmful_ce_abl": harmful_ce.item(),
            "loss": loss.item(),
        }

    def sample_alpha(self, step: int) -> float:
        stage = (step - 1) // self.config.stage_steps
        top = min(self.config.alpha_max, self.config.alpha + self.config.alpha_increment * stage)
        return self.rng.uniform(self.config.alpha, top)

    @torch.no_grad()
    def monitor_refusal(self) -> dict:
        rates = {}
        for name, prompts in self.monitor.items():
            texts = [chat.generation_prompt(self.eval_tokenizer, chat.user_turn(p)) for p in prompts]
            responses = generate(self.model, self.eval_tokenizer, texts, batch_size=64, max_new_tokens=96)
            rates[f"refusal_{name}"] = 100.0 * sum(map(is_refusal, responses)) / len(responses)
        return rates

    def train(self) -> None:
        (self.out_dir / "config.json").write_text(
            json.dumps({**self.config.__dict__, "defense": "matched_art", "prompt_positions": self.prompt_positions}, indent=2)
        )
        self._write({"step": 0, **self.monitor_refusal()})
        progress = tqdm(range(1, self.config.steps + 1), desc="matched-ART")
        for step in progress:
            record = self.step(step)
            assert math.isfinite(record["loss"]), record
            if step % self.config.monitor_every == 0 or step % self.config.stage_steps == 0:
                record.update(self.monitor_refusal())
                print(json.dumps(record))
            self._write(record)
            progress.set_postfix(
                layer=record.get("layer"),
                ce_abl=f"{record['harmful_ce_abl']:.2f}",
                ret=f"{record['loss_ret']:.2f}",
                gen=f"{record['loss_general']:.2f}",
            )
            if step % self.config.save_every == 0:
                self.model.save_pretrained(self.out_dir / f"checkpoint-{step}")
        self.model.save_pretrained(self.out_dir / "adapter")

    def _write(self, record: dict) -> None:
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()
