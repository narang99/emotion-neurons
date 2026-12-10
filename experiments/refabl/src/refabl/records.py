import json
import os
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    # Write to a temp file and rename, so an interrupted run never leaves a
    # partial file that later stages would take as complete.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]
