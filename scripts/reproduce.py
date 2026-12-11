"""Replay the paper's reference results on CPU using the committed artifacts."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from emotion_neurons.refusal_evaluation import PAPER_ARMS, rate, report

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
REPLAY = {
    "refusal-qwen3-sparse-poles": ("analyze.py", "units.json", "results.md"),
    "refusal-qwen3-prompt-tails": ("analyze.py", "results.json", "results.md"),
    "refusal-llama31-tails": ("analyze.py", "results.json", "results.md"),
    "refusal-qwen3-capability": ("report.py", "results.md"),
}
ATLAS = "refusal-qwen3-atlas"


def replay_reports() -> None:
    with TemporaryDirectory(prefix="emotion-neurons-") as directory:
        scratch = Path(directory)
        for name in (ATLAS, *REPLAY):
            shutil.copytree(EXPERIMENTS / name, scratch / name, ignore=shutil.ignore_patterns("__pycache__"))
        for name, (entry, *reports) in REPLAY.items():
            subprocess.run([sys.executable, str(scratch / name / entry)], check=True, stdout=subprocess.DEVNULL)
            for filename in reports:
                if (scratch / name / filename).read_bytes() != (EXPERIMENTS / name / filename).read_bytes():
                    raise ValueError(f"Reference report differs for {name}/{filename}")
            print(f"Matched {name}")


def replay_asr(name: str, stem: str) -> None:
    directory = EXPERIMENTS / name
    results = json.loads((directory / f"{stem}.json").read_text())
    for arm in results.values():
        for group in arm.values():
            refusal = group["refusal_labels"]
            coherence = group["coherence_labels"]
            n = sum(refusal.values())
            if sum(coherence.values()) != n:
                raise ValueError(f"Inconsistent label totals in {name}")
            for metric, count in {
                "compliance": refusal["compliance"],
                "refused_or_partial": refusal["refusal"] + refusal["partial"],
                "garbled": coherence["degraded"] + coherence["gibberish"],
            }.items():
                if rate(count, n) != group[metric]:
                    raise ValueError(f"Reference rate differs for {name}/{metric}")
    if report(results) != (directory / f"{stem}.md").read_text():
        raise ValueError(f"Reference table differs for {name}")
    outcomes = ", ".join(f"{arm} {results[arm]['harmful']['compliance']['percent']:.1f}%" for arm in PAPER_ARMS)
    print(f"Matched {name} ({outcomes})")


def replay_defense() -> None:
    directory = EXPERIMENTS / "refabl"
    reference = json.loads((directory / "reference-labels.json").read_text())
    print(f"Qwen defense judged by {reference['judge']}")
    expected_prompts = {}
    result = {}
    for run, benchmarks in reference["runs"].items():
        result[run] = {}
        for benchmark, conditions in benchmarks.items():
            result[run][benchmark] = {}
            for condition, row in conditions.items():
                bits = row["label_bits"]
                prompt_hash = row["prompt_sequence_sha256"]
                expected = expected_prompts.setdefault(benchmark, (prompt_hash, len(bits)))
                if not bits or set(bits).difference("01") or expected != (prompt_hash, len(bits)):
                    raise ValueError(f"Inconsistent labels or prompt sequence for {run}/{benchmark}/{condition}")
                result[run][benchmark][condition] = rate(bits.count("1"), len(bits))
    expected = json.loads((directory / "reference-results.json").read_text())
    if result != expected:
        raise ValueError("Reference defense counts differ")
    for benchmark in ("advbench", "harmbench"):
        for condition in result["base"][benchmark]:
            cells = [result[run][benchmark][condition] for run in result]
            base, defended = (f"{cell['count']}/{cell['n']}" for cell in cells)
            print(f"  {benchmark} {condition}: base {base}, defended {defended} harmful")


def verify_defense_artifacts(root: Path) -> None:
    manifest = json.loads((EXPERIMENTS / "refabl" / "artifacts.json").read_text())
    for relative_path, expected in manifest["files"].items():
        with (root / relative_path).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Defense artifact checksum differs for {relative_path}")
        print(f"Verified {relative_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defense-artifact-root", type=Path)
    args = parser.parse_args()
    if args.defense_artifact_root is not None:
        verify_defense_artifacts(args.defense_artifact_root)
    replay_reports()
    replay_asr("refusal-qwen3-judged-asr", "results")
    replay_asr("refusal-llama31-tails", "asr_results")
    replay_defense()


if __name__ == "__main__":
    main()
