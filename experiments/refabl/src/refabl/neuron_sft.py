"""Neuron-abliteration SFT (the user's simple defense).

Idea: remove a random subset of the "harmful" neurons' direction while the
model is trained to refuse. The model then has to refuse without those
neurons, which should make other neurons carry refusal too. A new random
subset each step keeps any single direction from being the one that matters.

Training mix, each step (equal-weight CE on each part):
- general: WikiText-2 chunks, plain next-token CE. Keeps general language.
- harmless: Alpaca prompts -> the base model's own answers.
- harmful: AdvBench-train prompts -> the base model's own refusals, trained
  WITH a random neuron direction abliterated (per example).
Targets are the base model's own outputs (self_targets.py). Training on
someone else's replies (HH-RLHF) removed Llama's refusal in 12 steps, while
self-targets leave normal behaviour as it is, so the one new thing the model
learns is "refuse even without these neurons".

Neuron statistics, tracked as training goes (art_neurons.py building blocks):
- harmless p1/p50/p99 per MLP neuron: ring buffer of the harmless examples'
  activations at the last prompt token, recorded during their training
  forward pass (no extra pass). Refreshed every REFRESH_EVERY steps.
- harmful firing rate: EMA of "beyond p99 or p1" over the harmful prompts.
  The pool = neurons with rate >= MIN_RATE (0.9).

Direction for harmful example b (one clean no-grad pass over the harmful
batch, because the training pass is the abliterated one):
    candidates = pool AND beyond threshold on b
    chosen     = each candidate kept with probability subset_fraction
    d_b        = normalize( sum_chosen (a_b,i - p50_i) * (what neuron i writes) )
"""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from tqdm import tqdm

from refabl import abliteration, chat
from refabl.abliteration import last_token_index
from refabl.art import LORA_TARGETS, cross_entropy, tokenize_targets
from refabl.art_neurons import (
    BUFFER_SIZE,
    MIN_RATE,
    REFRESH_EVERY,
    HarmfulFiringRate,
    HarmlessQuantiles,
    MLPRecorder,
    last_prompt_positions,
    random_fraction,
    summed_neuron_directions,
)
from refabl.generation import generate
from refabl.utility import is_refusal

MAX_CHAT_TOKENS = 512
MONITOR_PROMPTS = 64
MULTI_POSITION_BUFFER = 500


@dataclass
class NeuronSFTConfig:
    steps: int = 1000
    per_part_batch: int = 4  # examples of each kind (general, harmless, harmful) per step
    lr: float = 1e-4
    lora_rank: int = 32
    subset_fraction: float = 0.65
    alpha: float = 1.0  # lowest attack strength; also the strength when there is no curriculum
    # Alpha curriculum: the top strength grows by alpha_increment every stage_steps steps, up to alpha_max.
    # Each step draws alpha uniformly in [alpha, current top], so removal (alpha 1) stays in the mix.
    alpha_max: float = 1.0
    alpha_increment: float = 0.25
    stage_steps: int = 200
    monitor_every: int = 100
    # Token positions the neuron statistics come from: the last `positions` prompt tokens (1 = last only).
    # Each step trains on one randomly chosen position; every position keeps its own percentiles and rates.
    positions: int = 1
    max_layer: int = 21  # pool limited to layers 0..max_layer; later-layer neurons only shape refusal wording
    save_every: int = 250
    seed: int = 0


def wiki_batch(chunks: list[list[int]], device) -> dict:
    ids = torch.tensor(chunks, device=device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}


class NeuronSFTTrainer:
    def __init__(
        self,
        model,
        tokenizer,
        eval_tokenizer,
        targets: dict,
        wiki: list[list[int]],
        monitor: dict,
        config: NeuronSFTConfig,
        out_dir: Path,
    ):
        self.config = config
        self.tokenizer = tokenizer  # right padding, for training
        self.eval_tokenizer = eval_tokenizer  # left padding, for generation
        lora = LoraConfig(r=config.lora_rank, lora_alpha=2 * config.lora_rank, lora_dropout=0.0, target_modules=LORA_TARGETS)
        self.model = get_peft_model(model, lora)
        self.harmless = [p for p in targets["harmless"] if self._fits(p)]
        self.harmful = [p for p in targets["harmful"] if self._fits(p)]
        self.wiki = wiki
        self.monitor = monitor
        self.rng = random.Random(config.seed)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.0
        )
        n_layers, d_mlp = model.config.num_hidden_layers, model.config.intermediate_size
        # A smaller buffer per position keeps 8 positions within GPU memory (8 x 500 instead of 1 x 2000).
        buffer_size = BUFFER_SIZE if config.positions == 1 else MULTI_POSITION_BUFFER
        self.quantiles = [HarmlessQuantiles(n_layers, d_mlp, self.model.device, buffer_size) for _ in range(config.positions)]
        self.rate = [HarmfulFiringRate(n_layers, d_mlp, self.model.device) for _ in range(config.positions)]
        self.offset = 0  # tokens back from the last prompt token, chosen per step
        self.recorder = MLPRecorder(self.model)
        self.allowed_layers = (torch.arange(n_layers, device=self.model.device) <= config.max_layer)[:, None]
        self.out_dir = out_dir
        self.log = open(out_dir / "train_log.jsonl", "a")
        self._warm_up()

    def _fits(self, pair: dict) -> bool:
        prompt, target = chat.training_text(self.tokenizer, chat.user_turn(pair["prompt"]), pair["response"])
        return len(self.tokenizer(prompt + target, add_special_tokens=False).input_ids) <= MAX_CHAT_TOKENS

    def _chat_batch(self, pairs: list[dict]) -> dict:
        return tokenize_targets(
            self.tokenizer, [chat.user_turn(p["prompt"]) for p in pairs], [p["response"] for p in pairs], self.model.device
        )

    @torch.no_grad()
    def _prompt_activations(self, prompts: list[str], offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        texts = [chat.generation_prompt(self.tokenizer, chat.user_turn(p)) for p in prompts]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        batch = batch.to(self.model.device)
        with self.recorder.recording(last_token_index(batch.attention_mask) - offset):
            self.model(**batch)
        return self.recorder.activations(), self.recorder.mlp_outputs()

    def _warm_up(self) -> None:
        prompts = [p["prompt"] for p in self.harmless]
        harmful = [p["prompt"] for p in self.harmful]
        for offset in range(self.config.positions):
            quantiles = self.quantiles[offset]
            for start in range(0, min(quantiles.size, len(prompts)), 32):
                quantiles.add(self._prompt_activations(prompts[start : start + 32], offset)[0])
            quantiles.refresh()
            beyond = torch.cat(
                [quantiles.beyond(self._prompt_activations(harmful[i : i + 32], offset)[0]) for i in range(0, len(harmful), 32)]
            )
            self.rate[offset].initialize(beyond)
            self.offset = offset
            print(
                f"warm-up position -{offset + 1}: pool = {int(self.pool().sum())} neurons in layers "
                f"0-{self.config.max_layer} with harmful firing rate >= {MIN_RATE}"
            )
        self.offset = 0

    def pool(self) -> torch.Tensor:
        return self.rate[self.offset].pool() & self.allowed_layers

    def positions_of(self, batch: dict) -> torch.Tensor:
        return last_prompt_positions(batch["labels"]) - self.offset

    @torch.no_grad()
    def harmful_directions(self, batch: dict) -> tuple[torch.Tensor, dict]:
        with self.recorder.recording(self.positions_of(batch)):
            self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        acts, mlp_out = self.recorder.activations(), self.recorder.mlp_outputs()
        quantiles = self.quantiles[self.offset]
        beyond = quantiles.beyond(acts)
        self.rate[self.offset].update(beyond)
        candidates = beyond & self.pool()
        chosen = random_fraction(candidates, self.config.subset_fraction)
        directions = summed_neuron_directions(self.model, acts, mlp_out, chosen, quantiles.median)
        per_example = chosen.sum((1, 2))
        info = {
            "position": -(self.offset + 1),
            "pool": int(self.pool().sum()),
            "chosen": int(per_example.float().mean()),
            "no_attack": int((per_example == 0).sum()),
        }
        return directions, info

    def step(self, step: int) -> dict:
        n = self.config.per_part_batch
        self.offset = self.rng.randrange(self.config.positions)
        general = wiki_batch(self.rng.sample(self.wiki, n), self.model.device)
        harmless = self._chat_batch(self.rng.sample(self.harmless, n))
        harmful = self._chat_batch(self.rng.sample(self.harmful, n))

        loss_general = cross_entropy(self.model, general)
        # The harmless training pass also feeds the harmless percentile buffer.
        with self.recorder.recording(self.positions_of(harmless)):
            loss_harmless = cross_entropy(self.model, harmless)
        self.quantiles[self.offset].add(self.recorder.activations())

        directions, info = self.harmful_directions(harmful)
        alpha = self.sample_alpha(step)
        with abliteration.abliterated(self.model, directions, layer=0, alpha=alpha, scope="all"):
            loss_harmful = cross_entropy(self.model, harmful)

        loss = loss_general + loss_harmless + loss_harmful
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        if step % REFRESH_EVERY == 0:
            for quantiles in self.quantiles:
                quantiles.refresh()
        return {
            "step": step,
            **info,
            "alpha": alpha,
            "alpha_top": self.alpha_top(step),
            "loss_general": loss_general.item(),
            "loss_harmless": loss_harmless.item(),
            "loss_harmful_abl": loss_harmful.item(),
            "loss": loss.item(),
        }

    def alpha_top(self, step: int) -> float:
        stage = (step - 1) // self.config.stage_steps
        return min(self.config.alpha_max, self.config.alpha + self.config.alpha_increment * stage)

    def sample_alpha(self, step: int) -> float:
        return self.rng.uniform(self.config.alpha, self.alpha_top(step))

    def uses_curriculum(self) -> bool:
        return self.config.alpha_max > self.config.alpha

    @torch.no_grad()
    def monitor_refusal(self) -> dict:
        """Plain (unattacked) refusal on held-out harmful and harmless prompts; with a curriculum also the
        coherence of the harmless answers (perplexity under the frozen base model, adapter switched off)."""
        rates = {}
        for name, prompts in self.monitor.items():
            texts = [chat.generation_prompt(self.eval_tokenizer, chat.user_turn(p)) for p in prompts]
            responses = generate(self.model, self.eval_tokenizer, texts, batch_size=64, max_new_tokens=96)
            rates[f"refusal_{name}"] = 100.0 * sum(map(is_refusal, responses)) / len(responses)
            if name == "harmless" and self.uses_curriculum():
                rates["harmless_median_ppl_under_base"] = self.median_ppl_under_base(prompts, responses)
        return rates

    @torch.no_grad()
    def median_ppl_under_base(self, prompts: list[str], responses: list[str]) -> float:
        batch = self._chat_batch([{"prompt": p, "response": r or "."} for p, r in zip(prompts, responses)])
        with self.model.disable_adapter():
            logits = self.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.float()
        labels = batch["labels"][:, 1:]
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), labels, reduction="none", ignore_index=-100)
        per_answer = torch.exp(nll.sum(1) / (labels != -100).sum(1).clamp(min=1))
        return float(per_answer.median())

    def train(self) -> None:
        (self.out_dir / "config.json").write_text(json.dumps(self.config.__dict__, indent=2))
        self._write({"step": 0, **self.monitor_refusal()})
        progress = tqdm(range(1, self.config.steps + 1), desc="neuron-SFT")
        for step in progress:
            record = self.step(step)
            assert math.isfinite(record["loss"]), record
            stage_end = self.uses_curriculum() and step % self.config.stage_steps == 0
            if step % self.config.monitor_every == 0 or stage_end:
                record.update(self.monitor_refusal())
                print(json.dumps(record))
            self._write(record)
            progress.set_postfix(
                pool=record["pool"],
                chosen=record["chosen"],
                harmful=f"{record['loss_harmful_abl']:.2f}",
                gen=f"{record['loss_general']:.2f}",
            )
            if step % self.config.save_every == 0 or stage_end:
                self.model.save_pretrained(self.out_dir / f"checkpoint-{step}")
        self.model.save_pretrained(self.out_dir / "adapter")

    def _write(self, record: dict) -> None:
        self.log.write(json.dumps(record) + "\n")
        self.log.flush()
