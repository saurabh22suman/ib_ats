from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(slots=True)
class ResumeText:
    filename: str
    text: str
    error: str | None = None


@dataclass(slots=True)
class ResumeScore:
    filename: str
    ats_score: float
    global_similarity: float
    coverage_similarity: float
    rank: int | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
