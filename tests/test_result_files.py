"""Every committed results file loads into its model, and dumps back to the same JSON.

- So each model describes exactly what its writer wrote: no field missing, renamed or extra.
- Fields an older file leaves out take their defaults on load, and stay out of the dump (`exclude_unset`).
- `results/poles/meta.json` is not covered: it predates the experiment folders, and nothing reads it.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from emotion_neurons.ablation import AblationFile
from emotion_neurons.directions import DirectionSummary
from emotion_neurons.extraction.emotion_vectors import Checks, VectorsMeta
from emotion_neurons.poles import PolesMeta
from emotion_neurons.refusal_ablation import RefusalAblationResults
from emotion_neurons.result_files import ResultFile

EXPERIMENTS = Path(__file__).parent.parent / "experiments"
MODELS: list[type[ResultFile]] = [AblationFile, PolesMeta, RefusalAblationResults, DirectionSummary, VectorsMeta, Checks]
FILES = [(model, path) for model in MODELS for path in sorted(EXPERIMENTS.rglob(model.filename))]


def test_every_model_has_committed_files():
    assert {model for model, _ in FILES} == set(MODELS)


@pytest.mark.parametrize("model, path", FILES, ids=[str(p.relative_to(EXPERIMENTS)) for _, p in FILES])
def test_a_committed_file_round_trips(model: type[ResultFile], path: Path):
    loaded = model.load(path.parent)
    assert json.loads(loaded.model_dump_json(exclude_unset=True)) == json.loads(path.read_text())


def test_an_unknown_key_is_refused(tmp_path: Path):
    path = next(p for m, p in FILES if m is AblationFile)
    data = json.loads(path.read_text()) | {"surprise": 1}
    (tmp_path / AblationFile.filename).write_text(json.dumps(data))
    with pytest.raises(ValidationError, match="surprise"):
        AblationFile.load(tmp_path)


def test_save_then_load_gives_the_same_model(tmp_path: Path):
    path = next(p for m, p in FILES if m is RefusalAblationResults)
    original = RefusalAblationResults.load(path.parent)
    original.save(tmp_path)
    assert RefusalAblationResults.load(tmp_path) == original
