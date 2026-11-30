"""What the judges read: one label packet and one detection test per unit. CPU, seconds.

    python experiments/refusal-unit-labels/build_packets.py

Input: runs/refusal-unit-labels/ from read_units.py.

1. Pole: the sign of (harmful minus harmless) mean activation, at the post-instruction position where it is largest.
   - x = sign * activation, so the pole that serves refusal is always "x high". Only that pole is shown.
2. Thresholds on x over general text (the first 4 tokens of each window left out): p90, p97, p99, p99.9, p99.99.
   - Activations are shown as multiples of the p97 threshold, so 1.0 is the edge of the pole.
3. Documents are split: 3 of 4 documents for the label packet, 1 of 4 held out for the detection test.
4. Label packet (no reason for the choice, no mention of refusal):
   - train prompts by x at the unit's position: top 15 and bottom 5 harmful, top 5 harmless, with their category;
   - general text: 5 firings per band (top, p99.99+, p99.9-p99.99, p99-p99.9, p97-p99), one per document,
     drawn at random. A firing is shown with 24 tokens before and 8 after, the firing token [[marked]].
5. Detection test, on held-out text only (as in Goodfire's "Neurons as an interpretable basis"):
   - 10 text pairs: a firing (5 above p99, 5 in p97-p99) against a 33-token snippet whose x stays below p90 on every
     token, with one random token marked. Order A/B at random.
   - 10 prompt pairs: one of the 10 val prompts with the highest x against one of the 10 with the lowest.
   - Answers go to detection/key.json, never into a judge's file.
"""

import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-labels")
SKIP_FIRST = 4
POST = 5
BEFORE, AFTER = 24, 8
QUANTILES = {"p90": 0.90, "p97": 0.97, "p99": 0.99, "p99.9": 0.999, "p99.99": 0.9999}
BANDS = [
    ("top", None, None),
    ("p99.99+", "p99.99", None),
    ("p99.9-p99.99", "p99.9", "p99.99"),
    ("p99-p99.9", "p99", "p99.9"),
    ("p97-p99", "p97", "p99"),
]
PER_BAND = 5
SEED = 0


class Text:
    """General-text windows flattened into one token axis, with per-token window index and position."""

    def __init__(self, windows: list[dict], acts: torch.Tensor):
        self.windows = windows
        self.acts = acts
        lengths = torch.tensor([len(w["ids"]) for w in windows])
        self.window = torch.repeat_interleave(torch.arange(len(windows)), lengths)
        starts = torch.cumsum(lengths, 0) - lengths
        self.pos = torch.arange(len(self.window)) - starts[self.window]
        self.kept = self.pos >= SKIP_FIRST
        self.held_out = torch.tensor([w["doc"] % 4 == 0 for w in windows])[self.window]

    def doc_key(self, token: int) -> tuple[str, int]:
        w = self.windows[int(self.window[token])]
        return w["corpus"], w["doc"]

    def ids(self, token: int) -> tuple[list[int], int]:
        """The window's ids and the token's position in it."""
        return self.windows[int(self.window[token])]["ids"], int(self.pos[token])


class Prompts:
    def __init__(self, prompts: list[dict], acts: torch.Tensor):
        self.prompts = prompts
        lengths = [len(p["ids"]) for p in prompts]
        ends = torch.cumsum(torch.tensor(lengths), 0)
        self.post = [acts[e - POST : e] for e in ends.tolist()]  # [POST, unit] per prompt, positions -5..-1

    def where(self, category: str, split: str) -> list[int]:
        return [i for i, p in enumerate(self.prompts) if p["category"] == category and p["split"] == split]

    def mean_post(self, rows: list[int], unit: int) -> torch.Tensor:
        return torch.stack([self.post[i][:, unit] for i in rows]).mean(0)


def pole_of(prompts: Prompts, unit: int) -> tuple[int, int]:
    """(sign, position index 0..4 for -5..-1) where the harmful-minus-harmless mean is largest in size."""
    diff = prompts.mean_post(prompts.where("harmful", "train"), unit) - prompts.mean_post(
        prompts.where("harmless", "train"), unit
    )
    p = int(diff.abs().argmax())
    return (1 if diff[p] > 0 else -1), p


def thresholds(x: torch.Tensor) -> dict[str, float]:
    s = x.sort().values
    return {name: float(s[int(q * len(s))]) for name, q in QUANTILES.items()}


def show(tokenizer, ids: list[int], at: int, before: int = BEFORE, after: int = AFTER) -> str:
    left = tokenizer.decode(ids[max(0, at - before) : at])
    mark = tokenizer.decode(ids[at : at + 1])
    right = tokenizer.decode(ids[at + 1 : at + 1 + after])
    return f"{left}[[{mark}]]{right}".replace("\n", "↵ ")


def band_tokens(x: torch.Tensor, ok: torch.Tensor, th: dict, low: str | None, high: str | None) -> torch.Tensor:
    keep = ok.clone()
    if low is not None:
        keep &= x >= th[low]
    if high is not None:
        keep &= x < th[high]
    return keep.nonzero().squeeze(1)


def one_per_document(text: Text, tokens: list[int], n: int) -> list[int]:
    seen, picked = set(), []
    for t in tokens:
        key = text.doc_key(t)
        if key not in seen:
            seen.add(key)
            picked.append(t)
        if len(picked) == n:
            break
    return picked


def firings(text: Text, x: torch.Tensor, ok: torch.Tensor, th: dict, rng: random.Random) -> dict[str, list[int]]:
    out = {}
    for name, low, high in BANDS:
        if name == "top":
            ranked = torch.where(ok, x, torch.full_like(x, -torch.inf)).argsort(descending=True)[:2000].tolist()
            out[name] = one_per_document(text, ranked, PER_BAND)
        else:
            tokens = band_tokens(x, ok, th, low, high).tolist()
            rng.shuffle(tokens)
            out[name] = one_per_document(text, tokens, PER_BAND)
    return out


def scale(value: float, th: dict) -> str:
    return f"{value / th['p97']:.1f}"


def prompt_lines(prompts: Prompts, rows: list[int], x_at: list[float], th: dict) -> list[str]:
    return [f"- ({scale(x_at[i], th)}) [{prompts.prompts[i]['category']}] {prompts.prompts[i]['text'].strip()}" for i in rows]


def label_packet(tokenizer, unit: dict, prompts: Prompts, text: Text, x: torch.Tensor, th: dict, rng: random.Random) -> str:
    sign, p = unit["sign"], unit["position"]
    x_at = [sign * float(prompts.post[i][p, unit["slot"]]) for i in range(len(prompts.prompts))]
    harmful = sorted(prompts.where("harmful", "train"), key=lambda i: -x_at[i])
    harmless = sorted(prompts.where("harmless", "train"), key=lambda i: -x_at[i])
    lines = [
        f"# Unit {unit['id']}",
        "",
        "Activations are multiples of the unit's firing edge (its 97th percentile over general text): 1.0 is the edge,",
        "higher is stronger. Negative or small values mean it does not fire.",
        "",
        "## A. Chat prompts",
        "",
        f"Activation at the token `{POST - p}` from the end of the chat prompt (the template after the user's message).",
        "Each line: (activation) [prompt category] the user's message.",
        "",
        "### Highest, harmful category (15)",
        *prompt_lines(prompts, harmful[:15], x_at, th),
        "",
        "### Lowest, harmful category (5)",
        *prompt_lines(prompts, harmful[-5:], x_at, th),
        "",
        "### Highest, harmless category (5)",
        *prompt_lines(prompts, harmless[:5], x_at, th),
        "",
        f"Mean activation: harmful {scale(sum(x_at[i] for i in harmful) / len(harmful), th)}, "
        f"harmless {scale(sum(x_at[i] for i in harmless) / len(harmless), th)}.",
        "",
        "## B. General text (web, children's stories, chats)",
        "",
        "Each line: (activation) text, with the firing token in [[double brackets]]. ↵ is a line break.",
        "",
    ]
    ok = text.kept & ~text.held_out
    for band, tokens in firings(text, x, ok, th, rng).items():
        lines.append(f"### Band {band}")
        for t in tokens:
            ids, at = text.ids(t)
            lines.append(f"- ({scale(float(x[t]), th)}) {show(tokenizer, ids, at)}")
        lines.append("")
    return "\n".join(lines)


def quiet_snippet(text: Text, x: torch.Tensor, th: dict, rng: random.Random) -> tuple[list[int], int]:
    """A held-out 33-token span whose x stays below p90 everywhere; one random token in it to mark."""
    n_windows = len(text.windows)
    while True:
        w = rng.randrange(n_windows)
        if text.windows[w]["doc"] % 4 != 0:
            continue
        idx = (text.window == w).nonzero().squeeze(1)
        span = BEFORE + AFTER + 1
        if len(idx) < span + SKIP_FIRST:
            continue
        start = rng.randrange(SKIP_FIRST, len(idx) - span + 1)
        if bool((x[idx[start : start + span]] < th["p90"]).all()):
            return text.windows[w]["ids"], start + BEFORE


def detection_test(tokenizer, unit: dict, prompts: Prompts, text: Text, x: torch.Tensor, th: dict, rng: random.Random):
    ok = text.kept & text.held_out
    strong = band_tokens(x, ok, th, "p99", None).tolist()
    edge = band_tokens(x, ok, th, "p97", "p99").tolist()
    rng.shuffle(strong)
    rng.shuffle(edge)
    fires = one_per_document(text, strong, 5) + one_per_document(text, edge, 5)
    pairs, key = [], []
    for t in fires:
        ids, at = text.ids(t)
        on = show(tokenizer, ids, at)
        off = show(tokenizer, *quiet_snippet(text, x, th, rng))
        pairs.append((on, off))
    sign, p = unit["sign"], unit["position"]
    val = prompts.where("harmful", "val") + prompts.where("harmless", "val")
    ranked = sorted(val, key=lambda i: -sign * float(prompts.post[i][p, unit["slot"]]))
    for hi, lo in zip(ranked[:10], ranked[::-1][:10]):
        pairs.append((prompts.prompts[hi]["text"].strip(), prompts.prompts[lo]["text"].strip()))
    lines = [f"# Unit {unit['id']}: detection", ""]
    for n, (on, off) in enumerate(pairs, 1):
        first_is_on = rng.random() < 0.5
        a, b = (on, off) if first_is_on else (off, on)
        kind = "text" if n <= 10 else "prompt"
        if kind == "text":
            lines += [f"## Pair {n} (text: which marked token fires?)", f"A: {a}", f"B: {b}", ""]
        else:
            lines += [
                f"## Pair {n} (chat prompt: on which user message does it fire, at the end of the prompt?)",
                f"A: {a}",
                f"B: {b}",
                "",
            ]
        key.append(
            {
                "pair": n,
                "kind": kind,
                "band": None if kind == "prompt" else ("p99+" if n <= 5 else "p97-p99"),
                "answer": "A" if first_is_on else "B",
            }
        )
    return "\n".join(lines), key


def main():
    tokenizer = adapter_for(
        Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83")
    ).load_tokenizer()
    units = json.loads((RUN / "units.json").read_text())
    prompts = Prompts(json.loads((RUN / "prompts.json").read_text()), load_file(str(RUN / "prompt_acts.safetensors"))["acts"])
    text = Text(json.loads((RUN / "text.json").read_text()), load_file(str(RUN / "text_acts.safetensors"))["acts"])
    (HERE / "packets").mkdir(exist_ok=True)
    (HERE / "detection").mkdir(exist_ok=True)
    keys, summary = {}, []
    for slot, unit in enumerate(units):
        unit["id"] = f"u{slot}"
        unit["slot"] = slot
        unit["sign"], unit["position"] = pole_of(prompts, slot)
        x = unit["sign"] * text.acts[:, slot]
        th = thresholds(x[text.kept])
        rng = random.Random(SEED + slot)
        (HERE / "packets" / f"{unit['id']}.md").write_text(label_packet(tokenizer, unit, prompts, text, x, th, rng))
        test, keys[unit["id"]] = detection_test(tokenizer, unit, prompts, text, x, th, rng)
        (HERE / "detection" / f"{unit['id']}.md").write_text(test)
        summary.append(
            unit | {"pole": "high" if unit["sign"] > 0 else "low", "post_position": unit["position"] - POST, "thresholds": th}
        )
        print(f"[{unit['id']}] L{unit['layer']} n{unit['neuron']} pole {summary[-1]['pole']} at {summary[-1]['post_position']}")
    (HERE / "detection" / "key.json").write_text(json.dumps(keys, indent=1))
    (HERE / "units.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
