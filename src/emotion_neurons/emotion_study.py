"""The emotion vectors of one model: their sparse sets of units, the smallest set that steers, and what it fires on.

1. Order: one pass over the train stories (`decompose.capture_pooled`) gives each category's mean stream at the site
   and each unit's mean scaled value. For emotion e:
   - the direction is μ_e minus the mean of the 12 emotions' μ (the `mean_contrast` recipe, raw);
   - Δ_n is the same contrast of the unit's scaled value, so the parts Δ_n w'_n sum to the direction exactly;
   - the greedy order and a random control, as for refusal (`decompose.greedy_order`).
2. Sweep (`behaviours.emotion.SteeringScore`): steering by addition at the site layer, scored by a judge.
   - Strength: the smallest strength at which the full vector's score reaches `steering.min_score` with few broken
     replies. Without one, the strength with the best score. Every set then steers at that same norm.
   - Arms top-k and random-k. The pick per share is as for refusal (`unit_sweep`), with the same refinement.
3. Harvest: the units of the pick at `describe.share` read over every story (train and held out, all 13 labels), from
   token `data.split_token` on.
   - A unit's top stories are those with the strongest signed value at one token; the judge sees `describe.window`
     tokens around that token, with the peak token marked.
   - The report's "source" column is the story's label, so a unit that fires on its own emotion's stories shows it.
"""

import torch
from jaxtyping import Float
from torch import Tensor

from .config import EmotionStudyConfig
from .datasets import Rendered, example_set, render_split
from .decompose import PooledMeans, capture_pooled, effective_columns
from .describe import Firing
from .emotions import EMOTIONS
from .models import adapter_for
from .pool import Block

STORY_JUDGE_SYSTEM = """You describe what a set of text excerpts has in common. The excerpts were chosen because one
internal unit of a language model responds strongly to them; each comes with the token where the response peaks,
which is also marked in the text as [[token]].
1. Name 2 to 8 short categories (a few words each, e.g. "grief after a death", "praise from others", "physical danger")
   that together cover the excerpts. Be specific about the situation, the feeling, or the kind of word at the peak.
2. Give each excerpt exactly one of your categories, in order.
3. In one sentence, say what stands out: e.g. a shared feeling, a shared situation, or a pattern in the peak tokens.
Answer with a JSON object only:
{"categories": [...], "prompt_categories": [...], "stands_out": "..."}"""


def emotion_contrast(rows: Float[Tensor, "category dim"], categories: list[str], emotion: str) -> Float[Tensor, " dim"]:
    """The emotion's row minus the mean of the 12 emotions' rows; neutral is left out of the mean."""
    emotion_rows = rows[[categories.index(e) for e in EMOTIONS]]
    return rows[categories.index(emotion)] - emotion_rows.mean(0)


def marked_window(tokenizer, ids: list[int], peak: int, window: int) -> str:
    start, stop = max(0, peak - window // 2), min(len(ids), peak + window // 2)
    before = tokenizer.decode(ids[start:peak])
    token = tokenizer.decode(ids[peak : peak + 1])
    after = tokenizer.decode(ids[peak + 1 : stop])
    return f"{before}[[{token}]]{after}"


class EmotionStudy:
    def __init__(self, cfg: EmotionStudyConfig, load_model: bool = True):
        self.cfg = cfg
        self.adapter = adapter_for(cfg.model)
        if load_model:
            self.model, self.tokenizer = self.adapter.load(cfg.device)
        else:
            self.model, self.tokenizer = None, self.adapter.load_tokenizer()
        stories = example_set(cfg.data)
        self.train: dict[str, list[Rendered]] = render_split(stories, "train", self.tokenizer, self.adapter)
        self.val: dict[str, list[Rendered]] = render_split(stories, "val", self.tokenizer, self.adapter)

    def capture(self) -> PooledMeans:
        return capture_pooled(
            self.model,
            self.adapter,
            self.train,
            self.cfg.layer,
            self.cfg.writers,
            self.tokenizer.pad_token_id,
            self.cfg.batch_size,
        )

    def columns(self, blocks: list[Block]) -> Float[Tensor, "d_model unit"]:
        return effective_columns(self.model, self.adapter, blocks, self.cfg.layer)

    def all_stories(self) -> tuple[list[list[int]], list[str]]:
        """Every story's tokens and its label, train then held out."""
        ids, labels = [], []
        for split in (self.train, self.val):
            for label, rows in split.items():
                ids += [r.input_ids for r in rows]
                labels += [label] * len(rows)
        return ids, labels

    def firings(
        self, all_ids: list[list[int]], labels: list[str], best: Tensor, where: Tensor, unit: int, top: int
    ) -> list[Firing]:
        order = best[:, unit].argsort(descending=True)[:top].tolist()
        return [
            Firing(
                prompt=marked_window(self.tokenizer, all_ids[i], int(where[i, unit]), self.cfg.describe.window),
                source=labels[i],
                value=float(best[i, unit]),
                peak_token=self.tokenizer.decode([all_ids[i][int(where[i, unit])]]),
            )
            for i in order
        ]

    def free_gpu(self) -> None:
        torch.cuda.empty_cache()
