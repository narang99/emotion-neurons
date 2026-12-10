"""Storage locations.

Large artifacts (HF cache, generations, judgements, adapters) go under
REFABL_ROOT, by default /realdata/hariom.narang/refabl, because the home
volume is nearly full.
"""

import os
from pathlib import Path

ROOT = Path(os.environ.get("REFABL_ROOT", "/realdata/hariom.narang/refabl"))
RUNS = ROOT / "runs"
DATA = ROOT / "data"


def configure_hf_cache():
    # huggingface_hub reads these when it is first imported, so this must run
    # before any `import transformers` / `import datasets`.
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf_cache"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / "hf_cache" / "datasets"))


def run_dir(name: str) -> Path:
    path = RUNS / name
    path.mkdir(parents=True, exist_ok=True)
    return path
