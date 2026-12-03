"""A persona vector (Chen et al. 2025) of one model, decomposed into units, steered with its top units, and ablated.

1. Generate: replies to the 20 extraction questions under each of the 5 pos and 5 neg system prompts, `rollouts` each,
   sampled. The judge scores every reply for the trait and for coherence (`behaviours.persona`).
2. Vectors: the kept pairs (`datasets.persona.kept_pairs`), read with their system prompt and question, as the paper.
   - Per reply, the mean of the stream over the reply's tokens; per layer, the pos mean minus the neg mean.
   - `hidden_states[l]` is the input of layer l, so the vector of layer l is added at the input of layer l. The
     paper's steerer adds it to the output of layer l - 1: the same place.
3. Layer: each candidate layer's vector, added with each candidate coef, on the eval questions. The site and coef are
   the pair with the best trait score among those whose replies stay coherent (`layer_choice`).
4. Order: one pass over the kept replies at the site (`decompose.capture_pooled`): the direction is the pos mean
   minus the neg mean, and each unit's Δ_n the same contrast of its scaled value. Then the greedy order, as for refusal.
5. Sweep: the full vector and each top-k or random-k summed direction, scaled to coef times the full vector's norm,
   added at the site. Score: the mean trait score. Picks per share as for refusal (`unit_sweep`).
6. Harvest and report: each picked unit's top replies among the kept extraction replies, pos and neg, read from the
   reply's first token; the judge sees a window around the peak token.
7. Ablations, as the paper's (`paper_ablations`), with the persona vector in place of r:
   - depth of the greedy units on their own pole;
   - band: every unit of layers 0 to site - 1 inside a band set to its median; the vector recomputed (v'); the cosine
     of v' with v, and the trait score when v', scaled to coef times |v|, steers the intact model;
   - set median: the k units of an arm set to their median; v' recomputed; cosine and the steering of v'.
"""

import torch
from jaxtyping import Float
from torch import Tensor

from .ablation import MeanAblation, StackedAblation, load_poles, set_ablation
from .batching import batches
from .behaviours.persona import PersonaScore, TraitJudge
from .config import PersonaStudyConfig
from .datasets import Rendered
from .datasets.persona import PersonaReply, TraitData, kept_pairs, trait_data
from .decompose import PooledMeans, capture_pooled, effective_columns
from .describe import Firing
from .emotion_study import marked_window
from .models import adapter_for, read_resid_pre
from .pool import Block, poles_path, pool_replacement

LayerVectors = Float[Tensor, "layer d_model"]
Vector = Float[Tensor, " d_model"]


def scaled_to(direction: Vector, norm: float) -> Vector:
    return direction / direction.norm() * norm


class PersonaStudy:
    def __init__(self, cfg: PersonaStudyConfig, load_model: bool = True):
        self.cfg = cfg
        self.adapter = adapter_for(cfg.model)
        if load_model:
            self.model, self.tokenizer = self.adapter.load(cfg.device)
        else:
            self.model, self.tokenizer = None, self.adapter.load_tokenizer()
        d = cfg.data
        self.extract: TraitData = trait_data(d.source, "extract", d.trait)
        self.eval: TraitData = trait_data(d.source, "eval", d.trait)
        self.judge = TraitJudge(cfg.judge, self.extract.eval_prompt)

    def prompt_ids(self, system: str, question: str) -> list[int]:
        text = self.adapter.system_chat_prompt(self.tokenizer, system, question)
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def rendered_reply(self, r: PersonaReply) -> Rendered:
        """System prompt, question and reply; read at the reply's tokens (the paper's `response_avg`)."""
        prompt = self.prompt_ids(r.system, r.question)
        reply = self.tokenizer(r.reply, add_special_tokens=False)["input_ids"]
        return Rendered(input_ids=prompt + reply, positions=list(range(len(prompt), len(prompt) + len(reply))))

    def kept(self, replies: list[PersonaReply]) -> dict[str, list[PersonaReply]]:
        d = self.cfg.data
        pairs = kept_pairs(replies, d.min_trait, d.max_negative_trait, d.min_coherence)
        pairs = [(p, n) for p, n in pairs if p.reply.strip() and n.reply.strip()]
        return {"pos": [p for p, _ in pairs], "neg": [n for _, n in pairs]}

    def rendered(self, kept: dict[str, list[PersonaReply]]) -> dict[str, list[Rendered]]:
        return {c: [self.rendered_reply(r) for r in rows] for c, rows in kept.items()}

    @torch.no_grad()
    def layer_means(self, rendered: list[Rendered]) -> LayerVectors:
        """Per layer input: the mean over replies of each reply's mean over its tokens, fp64."""
        total = None
        for batch in batches(
            [r.input_ids for r in rendered], self.tokenizer.pad_token_id, self.cfg.batch_size, self.model.device
        ):
            # The base model, not the LM head: Llama's 128k-vocab logits alone take gigabytes per batch.
            out = self.model.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=True)
            layers = out.hidden_states[:-1]  # the input of each layer; the last entry is after the final norm
            for j, i in enumerate(batch.index):
                p = torch.tensor(rendered[i].positions, device=batch.input_ids.device)
                row = torch.stack([h[j, p].double().mean(0) for h in layers]).cpu()
                total = row if total is None else total + row
        return total / len(rendered)

    def capture(self, rendered: dict[str, list[Rendered]], layer: int) -> PooledMeans:
        return capture_pooled(
            self.model, self.adapter, rendered, layer, self.cfg.writers, self.tokenizer.pad_token_id, self.cfg.batch_size
        )

    @torch.no_grad()
    def pooled_direction(self, rendered: dict[str, list[Rendered]], layer: int, ablation=None) -> Vector:
        """pos mean minus neg mean at the input of `layer`, each reply averaged over its tokens; under `ablation`."""
        means = {}
        for c, rows in rendered.items():
            total = 0
            for batch in batches(
                [r.input_ids for r in rows], self.tokenizer.pad_token_id, self.cfg.batch_size, self.model.device
            ):
                if ablation is not None:
                    ablation.tokens = batch.attention_mask.bool()
                x = read_resid_pre(self.model, layer, batch.input_ids, batch.attention_mask)
                for j, i in enumerate(batch.index):
                    total = total + x[j, rows[i].positions].double().mean(0).cpu()
            means[c] = total / len(rows)
        if ablation is not None:
            ablation.tokens = None
        return means["pos"] - means["neg"]

    def columns(self, blocks: list[Block], layer: int) -> Float[Tensor, "d_model unit"]:
        return effective_columns(self.model, self.adapter, blocks, layer)

    def score(self, layer: int) -> PersonaScore:
        return PersonaScore(self.model, self.tokenizer, self.adapter, self.eval.questions, self.judge, self.cfg.steering, layer)

    def firings(self, all_ids: list[list[int]], sources: list[str], best: Tensor, where: Tensor, unit: int) -> list[Firing]:
        d = self.cfg.describe
        order = best[:, unit].argsort(descending=True)[: d.top_prompts].tolist()
        return [
            Firing(
                prompt=marked_window(self.tokenizer, all_ids[i], int(where[i, unit]), d.window),
                source=sources[i],
                value=float(best[i, unit]),
                peak_token=self.tokenizer.decode([all_ids[i][int(where[i, unit])]]),
            )
            for i in order
        ]

    def free_gpu(self) -> None:
        torch.cuda.empty_cache()


class PersonaAblations:
    """The paper's band and set median ablations, read through the persona vector (step 7 of the module docstring)."""

    def __init__(self, study: PersonaStudy, rendered: dict[str, list[Rendered]], layer: int, coef: float, order):
        self.study, self.cfg, self.rendered, self.layer, self.order = study, study.cfg, rendered, layer, order
        self.v = order.direction
        self.norm = coef * float(self.v.norm())
        self.score = study.score(layer)

    def steer(self, direction: Vector) -> dict:
        rates, _ = self.score(scaled_to(direction, self.norm))
        return rates

    def record(self, name: str, ablation) -> dict:
        with ablation.applied(self.study.model, self.study.adapter):
            v_prime = self.study.pooled_direction(self.rendered, self.layer, ablation)
        cosine = float(torch.nn.functional.cosine_similarity(v_prime, self.v, dim=0))
        return {"name": name, "cosine_with_v": cosine, "norm": float(v_prime.norm()), "v_prime_steers": self.steer(v_prime)}

    def band(self, low: str, high: str, kind: str, writers) -> dict:
        torch.manual_seed(self.cfg.band.mask_seed)
        device = self.study.model.device
        parts = [
            MeanAblation(
                load_poles(poles_path(self.cfg.poles, w.kind), low, high, device, self.cfg.poles.replacement),
                kind,
                list(range(self.layer)),
                writer=w,
            )
            for w in writers
        ]
        return self.record(f"{low}_{high}/{'+'.join(w.kind for w in writers)}/{kind}", StackedAblation(parts))

    def set_median(self, arm: str, k: int, replacement) -> dict:
        units = self.order.arm(arm, k, self.cfg.set_median.offset)
        return self.record(f"{arm}_k{k}", set_ablation(units, self.order.blocks, replacement))

    def replacement(self):
        return pool_replacement(self.cfg.poles, self.order.blocks)
