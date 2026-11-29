"""Emotion vectors, as in the emotions paper, in three steps.

- capture (GPU): one pass over every story, pooled sums of the layer's sites.
  - runs/<run_id>/sums.safetensors: per site and range (early, late), an fp32 [story, dim] sum over that range's
    real tokens, plus `counts` [story, 2]. Late: the example set's positions (token 50 on); early: the rest.
  - runs/<run_id>/stories.json records the story order (`emotion_neurons.texts.load_stories`).
  - Checks: the most padded story, run alone, gives the same sums; the counted tokens equal the tokenized tokens.
- build (CPU): the vectors from the late-token means, by `vectors.recipe`.
  - results/<run_id>/vectors.safetensors (see `emotion_neurons.vectors.EmotionVectors`);
  - results/<run_id>/vectors_meta.json: emotions, sites, PCs removed per site, counts per split.
- check (CPU): results/<run_id>/checks.json: held-out nearest-vector accuracy per site, denoised vectors.
- select does nothing. tokens (GPU) and report (CPU) write token_scores.* and report.html.
"""

import json
import math
import subprocess
import time
from collections.abc import Iterator
from functools import cached_property
from typing import ClassVar

import torch
from jaxtyping import Float, Int
from pydantic import BaseModel
from safetensors.torch import save_file
from torch import Tensor
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..batching import Batch, batches, chunks, longest_first, position_mask
from ..capture import late_means, pooled_sums
from ..config import EmotionVectorsExtraction, ExtractionRunConfig
from ..datasets import Rendered, example_set
from ..emotions import EMOTIONS, SITES
from ..models import adapter_for, read_layer
from ..reports import build_emotion_vectors_report, write_report
from ..result_files import ResultFile
from ..texts import StoriesMeta, Story, StoryRecord, StorySplit, load_stories, load_story_records
from ..token_scores import save_token_scores, story_token_scores
from ..vectors import RECIPES, EmotionVectors
from ..vectors.checks import heldout_accuracy
from ..vectors.recipes import DenoiseInfo

BatchSums = dict[str, Float[Tensor, "batch dim"]]
StorySums = dict[str, Float[Tensor, "story dim"]]
"""fp32 sums keyed `<site>/<early|late>`."""
StoryCounts = Int[Tensor, "story 2"]
"""Tokens per story in each range (early, late)."""


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"


def batch_sums(
    model: PreTrainedModel, layer: int, batch: Batch, rendered: list[Rendered]
) -> tuple[BatchSums, Int[Tensor, "batch 2"]]:
    late = position_mask([rendered[i].positions for i in batch.index], batch.input_ids.shape[1])
    acts = read_layer(model, layer, batch.input_ids, batch.attention_mask)
    return pooled_sums(acts, batch.attention_mask, late.to(batch.attention_mask.device))


def story_batches(
    model: PreTrainedModel, pad_id: int, rendered: list[Rendered], batch_size: int, order: list[int]
) -> Iterator[Batch]:
    return batches([r.input_ids for r in rendered], pad_id, batch_size, model.device, order=order)


def pad_tokens_per_story(lengths: list[int], order: list[int], batch_size: int) -> dict[int, int]:
    """Pad tokens each story gets: its batch's longest story minus its own length. Batches follow `order`."""
    pad = {}
    for batch in chunks(order, batch_size):
        longest = max(lengths[i] for i in batch)
        pad.update({i: longest - lengths[i] for i in batch})
    return pad


def padding_check(model, pad_id: int, cfg: ExtractionRunConfig, stories, rendered, order, sums, counts) -> None:
    """The most padded story, run alone, must give the batched sums: padding must not leak into them."""
    extract = cfg.emotion_vectors.extract
    pad = pad_tokens_per_story([len(r.input_ids) for r in rendered], order, extract.batch_size)
    i = max(pad, key=pad.get)
    print(f"[padding check] {stories[i].id} had {pad[i]} pad tokens in its batch")
    alone, c = batch_sums(model, extract.layer, next(story_batches(model, pad_id, rendered, 1, [i])), rendered)
    assert torch.equal(c.cpu()[0], counts[i]), "token counts differ alone vs batched"
    for site, v in alone.items():
        rel = ((v.cpu()[0] - sums[site][i]).norm() / sums[site][i].norm()).item()
        print(f"[padding check] {stories[i].id} {site}: rel diff alone vs batched {rel:.2e}")
        assert rel < 2e-2, f"{site} differs alone vs batched ({rel:.2e}); padding leaks into the sums"


def token_lengths(rendered: list[Rendered], cfg: ExtractionRunConfig) -> list[int]:
    lengths = [len(r.input_ids) for r in rendered]
    assert max(lengths) <= cfg.emotion_vectors.extract.max_length, f"longest story is {max(lengths)} tokens"
    assert min(lengths) > cfg.stories.split_token, f"shortest story is {min(lengths)} tokens"
    print(f"[tokens] min {min(lengths)}, median {sorted(lengths)[len(lengths) // 2]}, max {max(lengths)}")
    return lengths


def extract_all(
    model: PreTrainedModel, pad_id: int, cfg: ExtractionRunConfig, rendered: list[Rendered], order: list[int]
) -> tuple[StorySums, StoryCounts]:
    """Pooled sums for every story, batched in `order`."""
    extract = cfg.emotion_vectors.extract
    sums: StorySums = {}
    counts = torch.zeros(len(rendered), 2, dtype=torch.int64)
    batched = story_batches(model, pad_id, rendered, extract.batch_size, order)
    for batch in tqdm(batched, total=math.ceil(len(order) / extract.batch_size), desc="extract"):
        out, c = batch_sums(model, extract.layer, batch, rendered)
        for site, v in out.items():
            sums.setdefault(site, torch.zeros(len(rendered), v.shape[1], dtype=torch.float32))[batch.index] = v.cpu()
        counts[batch.index] = c.cpu()
    return sums, counts


def save_sums(cfg: ExtractionRunConfig, stories: list[Story], lengths, sums, counts, n_layers: int) -> None:
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    save_file({**sums, "counts": counts}, str(cfg.run_dir / "sums.safetensors"))
    StoriesMeta(
        config=json.loads(cfg.model_dump_json()),
        git_commit=git_commit(),
        torch=torch.__version__,
        n_layers=n_layers,
        dims={k: v.shape[1] for k, v in sums.items()},
        stories=[StoryRecord(**s.model_dump(exclude={"text"}), n_tokens=n) for s, n in zip(stories, lengths)],
    ).save(cfg.run_dir)
    print(f"[saved] {cfg.run_dir}/sums.safetensors, {len(sums)} arrays + counts")


class VectorsMeta(ResultFile):
    """`vectors_meta.json`, next to `vectors.safetensors`: what the vectors are and what they were built from."""

    filename: ClassVar[str] = "vectors_meta.json"

    emotions: list[str]
    sites: list[str]
    keys: str
    """How the tensors in vectors.safetensors are named."""
    average: str
    """How each story's activations were averaged."""
    denoise: dict[str, DenoiseInfo]
    n_train: dict[str, int]
    """Stories per emotion and neutral, in the train split."""
    n_heldout: dict[str, int]
    model: str
    layer: int
    extract_git_commit: str
    """The commit of the capture step that made the sums (`StoriesMeta.git_commit`)."""


class SiteCheck(BaseModel):
    acc_heldout: float
    """Held-out 12-way nearest-vector accuracy."""


class Checks(ResultFile):
    """`checks.json` of the check step, one entry per site."""

    filename: ClassVar[str] = "checks.json"

    sites: dict[str, SiteCheck]


def story_counts(split: StorySplit, mask) -> dict[str, int]:
    """Stories of each emotion, then neutral ones, within `mask` (the train or the held-out split)."""
    per_emotion = {e: int((mask & (split.label == i)).sum()) for i, e in enumerate(EMOTIONS)}
    return per_emotion | {"neutral": int((mask & split.neutral).sum())}


def vectors_meta(
    cfg: ExtractionRunConfig, split: StorySplit, denoise: dict[str, DenoiseInfo], extract_commit: str
) -> VectorsMeta:
    return VectorsMeta(
        emotions=list(EMOTIONS),
        sites=list(SITES),
        keys="<site>/<mean|neutral>/<raw|denoised> [12, dim]; <site>/neutral_pcs; <site>/grand_mean; <site>/neutral_mean",
        average=f"mean over tokens {cfg.stories.split_token}+ per story, then over stories",
        denoise=denoise,
        n_train=story_counts(split, split.train),
        n_heldout=story_counts(split, split.heldout),
        model=cfg.model.name,
        layer=cfg.emotion_vectors.extract.layer,
        extract_git_commit=extract_commit,
    )


class EmotionVectorsMethod:
    def __init__(self, cfg: ExtractionRunConfig):
        assert isinstance(cfg.extraction, EmotionVectorsExtraction), "not an emotion_vectors run"
        self.cfg = cfg
        self.adapter = adapter_for(cfg.model)

    @cached_property
    def loaded(self) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
        """Loaded by the first step that needs the model, then shared by the later steps."""
        return self.adapter.load(self.cfg.device)

    def capture(self) -> None:
        t0 = time.time()
        stories = load_stories(self.cfg.stories)
        examples_of = example_set(self.cfg.data)
        examples = examples_of.examples()
        assert [e.id for e in examples] == [s.id for s in stories], "the example set's order differs from the stories'"
        model, tokenizer = self.loaded
        n_layers = len(model.model.layers)
        layer = self.cfg.emotion_vectors.extract.layer
        print(
            f"[load] {self.cfg.model.name}: {n_layers} layers, hooking layer {layer}, {len(stories)} stories, {time.time() - t0:.0f}s"
        )

        rendered = [examples_of.render(e, tokenizer, self.adapter) for e in examples]
        lengths = token_lengths(rendered, self.cfg)
        order = longest_first([r.input_ids for r in rendered])
        sums, counts = extract_all(model, tokenizer.pad_token_id, self.cfg, rendered, order)
        print(f"[extract] done, {time.time() - t0:.0f}s")

        padding_check(model, tokenizer.pad_token_id, self.cfg, stories, rendered, order, sums, counts)
        assert counts.sum() == sum(lengths), "counted tokens != tokenized tokens"
        assert all(torch.isfinite(v).all() for v in sums.values()), "non-finite sums"
        save_sums(self.cfg, stories, lengths, sums, counts, n_layers)

    def build(self) -> None:
        split = StorySplit.of(load_story_records(self.cfg.run_dir))
        vectors, denoise = RECIPES[self.cfg.emotion_vectors.vectors.recipe](
            late_means(self.cfg.run_dir), split, self.cfg.emotion_vectors.vectors
        )
        self.cfg.result_dir.mkdir(parents=True, exist_ok=True)
        vectors.save(self.cfg.result_dir / "vectors.safetensors")
        extract_commit = StoriesMeta.load(self.cfg.run_dir).git_commit
        vectors_meta(self.cfg, split, denoise, extract_commit).save(self.cfg.result_dir)
        print(f"[saved] {self.cfg.result_dir}/vectors.safetensors ({len(vectors.tensors)} arrays), vectors_meta.json")

    def check(self) -> None:
        split = StorySplit.of(load_story_records(self.cfg.run_dir))
        means = late_means(self.cfg.run_dir)
        vectors = EmotionVectors.load(self.cfg.result_dir / "vectors.safetensors")
        checks = Checks(sites={})
        for site in SITES:
            x, pcs = means[site], vectors.neutral_pcs(site).double()
            accuracy = heldout_accuracy(x, split, pcs)
            checks.sites[site] = SiteCheck(acc_heldout=accuracy)
            print(f"[{site}] held-out accuracy {accuracy:.3f}")
        checks.save(self.cfg.result_dir)
        print(f"[saved] {self.cfg.result_dir}/checks.json")

    def select(self) -> None:
        """Nothing to select: the config fixes the layer, and every emotion keeps its vector."""

    def tokens(self) -> None:
        index, scores = story_token_scores(self.cfg, *self.loaded)
        save_token_scores(self.cfg.result_dir, index, scores)
        print(f"[saved] {self.cfg.result_dir}/token_scores.*: {len(index.texts)} texts, {scores.shape[0]} tokens")

    def report(self) -> None:
        path = write_report("emotion_vectors.html", build_emotion_vectors_report(self.cfg), self.cfg.result_dir / "report.html")
        print(f"[saved] {path}")
