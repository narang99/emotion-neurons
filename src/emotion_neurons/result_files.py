"""The JSON files a run writes, each written from and read back into one pydantic model.

- A subclass names its file (`filename`) and declares its fields. The writer calls `save`, every reader `load`.
  - So a writer and its readers cannot drift apart: a renamed or missing field fails at `load`.
- Unknown keys are refused, so a file always holds exactly what its model says.
- A field added after older runs were committed gets a default that says what those runs did.
  - e.g. `AblationFile.replacement` defaults to `mean`: runs before `goodfire-median` always used the band mean.

Example:

    class Checks(ResultFile):
        filename: ClassVar[str] = "checks.json"
        accuracy: float

    Checks(accuracy=0.84).save(result_dir)   # writes result_dir/checks.json
    Checks.load(result_dir).accuracy         # 0.84
"""

from pathlib import Path
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict


class ResultFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: ClassVar[str]

    def save(self, result_dir: Path) -> Path:
        result_dir.mkdir(parents=True, exist_ok=True)
        path = result_dir / self.filename
        path.write_text(self.model_dump_json(indent=1))
        return path

    @classmethod
    def load(cls, result_dir: Path) -> Self:
        return cls.model_validate_json((result_dir / cls.filename).read_text())
