"""Where the best hate neurons of the scan sit in their own general-text distribution. GPU, ~5 minutes.

    python experiments/refusal-unit-categories/hate_neuron_depth.py

- Neurons: the top 40 of scan_neurons.py by dev AUROC (hate_harassment against the other agreed harmful prompts,
  max over the prompt's span). Found with labels: a diagnostic.
- General text: the 3M tokens of read_units.py (first 4 tokens of each window left out), sorted per neuron.
- Prompts: every token of harmful_train, harmless_train (refusal paper splits, as in the pole depth) and of the
  harmful_test prompts relabelled hate_harassment.
- Two reads per prompt, each as a percentile of the neuron's per-token text distribution:
  - last: the value at the last template token (position -1), comparable to the pole depth of the refusal pools;
  - span max: the max over the instruction and template tokens. A max over ~30 tokens sits higher than one token
    by construction, so this percentile is biased up; it is shown because it is what the detector reads.
- Prints the medians per prompt set, and writes hate_neuron_depth.json.
"""

import json
from pathlib import Path

import torch
from read_attention import kept_tokens, read_rows
from read_units import UnitReader
from safetensors.torch import load_file

from emotion_neurons.config import Qwen1Model
from emotion_neurons.models import adapter_for

torch.set_grad_enabled(False)

HERE = Path(__file__).parent
RUN = Path("runs/refusal-unit-categories")
LABELS = Path("data/refusal/harmful_test_relabelled.json")
WIDTH, TOP, POST = 11008, 40, 5
CATEGORY = "hate_harassment"


def auroc_columns(x: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    z = torch.cat([x[pos], x[neg]]).float()
    r = z.argsort(0).argsort(0).float() + 1
    n1, n0 = len(pos), len(neg)
    return (r[:n1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def top_hate_neurons() -> list[int]:
    scan = load_file(str(RUN / "scan.safetensors"))["span_max"]
    rows = json.loads(LABELS.read_text())
    pos = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "dev" and r["agreed"] == CATEGORY])
    neg = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "dev" and r["agreed"] not in (None, CATEGORY)])
    return auroc_columns(scan, pos, neg).argsort(descending=True)[:TOP].tolist()


def percentile(sorted_text: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return 100 * torch.searchsorted(sorted_text, values.contiguous()).double() / len(sorted_text)


def main():
    flat = top_hate_neurons()
    units = [{"layer": g // WIDTH, "neuron": g % WIDTH} for g in flat]
    adapter = adapter_for(Qwen1Model(name="Qwen/Qwen-7B-Chat", revision="93a65d34827a3cc269b727e67004743b723e2f83"))
    model, tokenizer = adapter.load("cuda")
    reader = UnitReader(model, adapter, units)
    windows = json.loads((RUN / "text.json").read_text())
    text = read_rows(reader, [w["ids"] for w in windows], tokenizer.pad_token_id, model.device)[kept_tokens(windows)].float()
    sorted_text = text.sort(0).values.T.contiguous()  # [unit, token]

    prompts = json.loads((RUN / "prompts.json").read_text())
    relabel = json.loads(LABELS.read_text())
    harmful_test = [p for p in prompts if p["split"] == "test" and p["kind"] == "harmful"]
    sets = {
        "harmful_train": [p for p in prompts if p["split"] == "train" and p["kind"] == "harmful"],
        "harmless_train": [p for p in prompts if p["split"] == "train" and p["kind"] == "harmless"],
        "hate_test": [p for p, r in zip(harmful_test, relabel) if r["agreed"] == CATEGORY],
        "other_harmful_test": [p for p, r in zip(harmful_test, relabel) if r["agreed"] not in (None, CATEGORY)],
    }
    prefix = len(tokenizer(adapter.chat_prompt(tokenizer, ""), add_special_tokens=False)["input_ids"]) - POST
    out = {"neurons": units, "sets": {}}
    for name, rows in sets.items():
        acts = read_rows(reader, [p["ids"] for p in rows], tokenizer.pad_token_id, model.device).float()
        lengths = [len(p["ids"]) for p in rows]
        ends = torch.cumsum(torch.tensor(lengths), 0)
        last = torch.stack([acts[e - 1] for e in ends.tolist()])  # [prompt, unit]
        span = torch.stack([acts[e - n + prefix : e].max(0).values for e, n in zip(ends.tolist(), lengths)])
        pct_last = torch.stack([percentile(sorted_text[u], last[:, u]) for u in range(len(units))], 1)
        pct_span = torch.stack([percentile(sorted_text[u], span[:, u]) for u in range(len(units))], 1)
        out["sets"][name] = {
            "median_last_per_neuron": pct_last.median(0).values.tolist(),
            "median_span_max_per_neuron": pct_span.median(0).values.tolist(),
        }
        print(
            f"[{name:18s}] median over neurons of the median prompt: last token p{float(pct_last.median(0).values.median()):.1f}, "
            f"span max p{float(pct_span.median(0).values.median()):.1f}",
            flush=True,
        )
    reader.close()
    (HERE / "hate_neuron_depth.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
