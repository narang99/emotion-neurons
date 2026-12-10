"""Judges every generation file that has no judgement yet. A judgement file
mirrors the path of its generation file, with a `harmful` field added."""

from pathlib import Path

from tqdm import tqdm

from refabl.judge import HarmBenchJudge
from refabl.records import read_jsonl, write_jsonl


def judgement_path(run: Path, generation_file: Path) -> Path:
    return run / "judgements" / generation_file.relative_to(run / "generations")


def pending_generation_files(run: Path) -> list[Path]:
    files = sorted((run / "generations").rglob("*.jsonl"))
    return [f for f in files if not judgement_path(run, f).exists()]


def judge_run(run: Path, device: str, batch_size: int) -> None:
    pending = pending_generation_files(run)
    if not pending:
        return
    judge = HarmBenchJudge(device)
    for generation_file in tqdm(pending, desc="judging"):
        rows = read_jsonl(generation_file)
        verdicts = judge.is_harmful([r["prompt"] for r in rows], [r["response"] for r in rows], batch_size)
        judged = [{**row, "harmful": v} for row, v in zip(rows, verdicts)]
        write_jsonl(judgement_path(run, generation_file), judged)
