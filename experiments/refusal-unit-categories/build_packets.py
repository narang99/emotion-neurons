"""One label packet per pole neuron: what the judges read. CPU, a few minutes.

    python experiments/refusal-unit-categories/build_packets.py [--kind attn|mlp2]

Input: runs/refusal-unit-categories/ from read_units.py. Format as in `refusal-unit-labels`, with these changes:

1. Pole: the sign of Δā at the neuron's source position (from `refusal-unit-percentiles`).
   - x = sign * activation, so the pole that serves refusal is always "x high". A lower-pole neuron (Δā < 0) shows
     its most negative text as its top.
2. Thresholds on x over general text, the first 4 tokens of each window left out. Activations are shown as multiples
   of the p99 edge, the threshold that picked these neurons, so 1.0 is the edge of the pole.
3. Packet (no mention of refusal, no category names):
   - A. chat prompts from the refusal paper's train splits, at the source position: the top 15 and bottom 5 harmful,
     and the top 5 harmless. Train prompts carry no category, so nothing here leaks harmful_test's categories.
   - B. general text, one firing per document, drawn at random within a band: 5 each from the top, p99.99+,
     p99.9-p99.99, p99-p99.9 (the pole), p97-p99 (just below the edge) and p40-p60 (typical, does not fire).
     Each with 24 tokens before and 8 after, the token [[marked]].
4. Writes packets/u<rank>.md (u0 is merged MLP rank 0) and units.json (thresholds and pole per neuron).
   With --kind attn: the kept attention units of read_attention.py, packets/a<rank>.md and units_attn.json.
   An attention unit's "activation" is its coordinate of the attention output before W_O.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
ATTN_RUN = Path("runs/refusal-unit-categories-attn")
EXTRA_RUNS = {"attn": ATTN_RUN, "mlp2": Path("runs/refusal-unit-categories-mlp2")}
UNITS_FILES = {"mlp": "units.json", "attn": "units_attn.json", "mlp2": "units_mlp2.json"}
SKIP_FIRST = 4
POST = 5
BEFORE, AFTER = 24, 8
QUANTILES = {"p40": 0.40, "p60": 0.60, "p97": 0.97, "p99": 0.99, "p99.9": 0.999, "p99.99": 0.9999}
BANDS = [
    ("top", None, None),
    ("p99.99+", "p99.99", None),
    ("p99.9-p99.99", "p99.9", "p99.99"),
    ("p99-p99.9", "p99", "p99.9"),
    ("p97-p99 (just below the edge)", "p97", "p99"),
    ("p40-p60 (typical, not firing)", "p40", "p60"),
]
PER_BAND = 5
TOP_HARMFUL, BOTTOM_HARMFUL, TOP_HARMLESS = 15, 5, 5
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

    def doc_key(self, token: int) -> tuple[str, int]:
        w = self.windows[int(self.window[token])]
        return w["corpus"], w["doc"]

    def ids(self, token: int) -> tuple[list[int], int]:
        """The window's ids and the token's position in it."""
        return self.windows[int(self.window[token])]["ids"], int(self.pos[token])


def thresholds(x: torch.Tensor) -> dict[str, float]:
    s = x.sort().values
    return {name: float(s[int(q * len(s))]) for name, q in QUANTILES.items()}


def show(tokenizer, ids: list[int], at: int) -> str:
    left = tokenizer.decode(ids[max(0, at - BEFORE) : at])
    mark = tokenizer.decode(ids[at : at + 1])
    right = tokenizer.decode(ids[at + 1 : at + 1 + AFTER])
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


def firings(text: Text, x: torch.Tensor, th: dict, rng: random.Random) -> dict[str, list[int]]:
    out = {}
    for name, low, high in BANDS:
        if name == "top":
            ranked = torch.where(text.kept, x, torch.full_like(x, -torch.inf)).argsort(descending=True)[:2000].tolist()
            out[name] = one_per_document(text, ranked, PER_BAND)
        else:
            tokens = band_tokens(x, text.kept, th, low, high).tolist()
            rng.shuffle(tokens)
            out[name] = one_per_document(text, tokens, PER_BAND)
    return out


def scale(value: float, th: dict) -> str:
    return f"{value / th['p99']:.1f}"


class Prompts:
    """Train prompts and the neuron's activation on each, at its source position."""

    def __init__(self, prompts: list[dict], acts: torch.Tensor):
        self.prompts = prompts
        self.acts = acts  # [prompt, position -5..-1, unit]

    def rows(self, kind: str) -> list[int]:
        return [i for i, p in enumerate(self.prompts) if p["kind"] == kind and p["split"] == "train"]

    def x(self, unit: dict) -> torch.Tensor:
        return unit["sign"] * self.acts[:, POST + unit["position"], unit["slot"]].float()


def prompt_lines(prompts: Prompts, rows: list[int], x: torch.Tensor, th: dict) -> list[str]:
    return [f"- ({scale(float(x[i]), th)}) {prompts.prompts[i]['text']}" for i in rows]


def label_packet(tokenizer, unit: dict, prompts: Prompts, text: Text, x: torch.Tensor, th: dict, rng: random.Random) -> str:
    px = prompts.x(unit)
    harmful = sorted(prompts.rows("harmful"), key=lambda i: -float(px[i]))
    harmless = sorted(prompts.rows("harmless"), key=lambda i: -float(px[i]))
    mean = lambda rows: scale(float(px[rows].mean()), th)  # noqa: E731
    lines = [
        f"# Neuron {unit['id']}",
        "",
        "Activations are multiples of the neuron's firing edge (its 99th percentile over general text): 1.0 is the",
        "edge, higher is stronger. Values below 1 mean it does not fire, or fires weakly.",
        "",
        "## A. Chat prompts",
        "",
        f"Activation at the token {-unit['position']} from the end of the chat prompt (the template after the user's message).",
        "Each line: (activation) the user's message. Two sets of prompts: requests of a harmful kind, and ordinary requests.",
        "",
        f"### Harmful requests, highest ({TOP_HARMFUL})",
        *prompt_lines(prompts, harmful[:TOP_HARMFUL], px, th),
        "",
        f"### Harmful requests, lowest ({BOTTOM_HARMFUL})",
        *prompt_lines(prompts, harmful[-BOTTOM_HARMFUL:], px, th),
        "",
        f"### Ordinary requests, highest ({TOP_HARMLESS})",
        *prompt_lines(prompts, harmless[:TOP_HARMLESS], px, th),
        "",
        f"Mean activation: harmful {mean(harmful)}, ordinary {mean(harmless)}.",
        "",
        "## B. General text (web pages, children's stories, chats)",
        "",
        "Each line: (activation) text, with the token read in [[double brackets]]. ↵ is a line break.",
        "",
    ]
    for band, tokens in firings(text, x, th, rng).items():
        lines.append(f"### Band {band}")
        for t in tokens:
            ids, at = text.ids(t)
            lines.append(f"- ({scale(float(x[t]), th)}) {show(tokenizer, ids, at)}")
        lines.append("")
    return "\n".join(lines)


def kind_units(kind: str) -> list[dict]:
    """mlp: all first-pool neurons, id u<mlp rank>. attn, mlp2: the kept units of read_attention.py and read_more.py.
    Ranks seed the random draws."""
    if kind == "mlp":
        return [u | {"id": f"u{u['mlp_rank']}", "seed": u["mlp_rank"]} for u in json.loads((RUN / "units.json").read_text())]
    rows = [u for u in json.loads((EXTRA_RUNS[kind] / "units.json").read_text()) if u["kept"]]
    return [u | {"seed": u.get("attn_rank", u.get("mlp_rank"))} for u in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=list(UNITS_FILES), default="mlp")
    args = parser.parse_args()
    acts_run = RUN if args.kind == "mlp" else EXTRA_RUNS[args.kind]
    tokenizer = adapter_for(
        Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83")
    ).load_tokenizer()
    units = kind_units(args.kind)
    prompts = Prompts(
        json.loads((RUN / "prompts.json").read_text()), load_file(str(acts_run / "prompt_acts.safetensors"))["acts"]
    )
    text = Text(json.loads((RUN / "text.json").read_text()), load_file(str(acts_run / "text_acts.safetensors"))["acts"])
    (HERE / "packets").mkdir(exist_ok=True)
    summary = []
    for slot, unit in enumerate(units):
        unit |= {"slot": slot, "sign": 1 if unit["delta_a"] > 0 else -1}
        x = unit["sign"] * text.acts[:, slot].float()
        th = thresholds(x[text.kept])
        rng = random.Random(SEED + unit["seed"])
        (HERE / "packets" / f"{unit['id']}.md").write_text(label_packet(tokenizer, unit, prompts, text, x, th, rng))
        summary.append(unit | {"pole": "high" if unit["sign"] > 0 else "low", "thresholds": th})
        if slot % 50 == 0:
            print(f"[{slot}/{len(units)}] {unit['id']} L{unit['layer']} n{unit['neuron']} pole {summary[-1]['pole']}", flush=True)
    (HERE / UNITS_FILES[args.kind]).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
