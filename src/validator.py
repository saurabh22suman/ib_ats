"""Extraction quality validator — heuristic checks on parsed text.

Since we rely on rule-based extraction (PyMuPDF / pdfplumber / python-docx)
without a model to verify parsing, this module applies lightweight
heuristics to detect bad extractions *before* they enter the scoring
pipeline.

Each check returns a diagnostic signal.  The overall quality score lets
the UI warn users when a resume likely didn't parse correctly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ── Thresholds ───────────────────────────────────────────────────────

_MIN_CHAR_COUNT = 50          # very short text → likely bad parse
_MIN_WORD_COUNT = 15          # below this → almost certainly garbage
_MIN_ALPHA_RATIO = 0.50       # if < 50% alpha chars → encoding junk
_MAX_REPEAT_RATIO = 0.40      # if > 40% of words are the same → garbled
_EXPECTED_PATTERNS = [         # at least 1 should appear in a real resume
    r"\b(experience|education|skills?|work|projects?|summary|objective)\b",
    r"\b(university|college|degree|bachelor|master|phd|b\.\s?s|m\.\s?s)\b",
    r"\b(manager|engineer|developer|analyst|designer|consultant|intern)\b",
    r"\b\d{4}\b",              # a year (e.g. 2020, 2023)
    r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",  # email address
]


@dataclass(slots=True)
class QualityCheck:
    """Result of a single heuristic check."""

    name: str
    passed: bool
    detail: str


@dataclass(slots=True)
class ExtractionQuality:
    """Overall extraction quality report for one document."""

    filename: str
    char_count: int
    word_count: int
    alpha_ratio: float
    quality_score: float       # 0.0 (bad) → 1.0 (good)
    confidence: str            # "high", "medium", "low"
    checks: list[QualityCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# ── Individual checks ────────────────────────────────────────────────


def _check_length(text: str) -> QualityCheck:
    char_count = len(text)
    passed = char_count >= _MIN_CHAR_COUNT
    return QualityCheck(
        name="text_length",
        passed=passed,
        detail=f"{char_count} chars ({'ok' if passed else f'below minimum {_MIN_CHAR_COUNT}'})",
    )


def _check_word_count(words: list[str]) -> QualityCheck:
    count = len(words)
    passed = count >= _MIN_WORD_COUNT
    return QualityCheck(
        name="word_count",
        passed=passed,
        detail=f"{count} words ({'ok' if passed else f'below minimum {_MIN_WORD_COUNT}'})",
    )


def _check_alpha_ratio(text: str) -> QualityCheck:
    if not text:
        return QualityCheck(name="alpha_ratio", passed=False, detail="empty text")
    alpha_space = sum(1 for c in text if c.isalpha() or c.isspace())
    ratio = alpha_space / len(text)
    passed = ratio >= _MIN_ALPHA_RATIO
    return QualityCheck(
        name="alpha_ratio",
        passed=passed,
        detail=f"{ratio:.0%} alpha/space ({'ok' if passed else 'possible encoding issues'})",
    )


def _check_repetition(words: list[str]) -> QualityCheck:
    if not words:
        return QualityCheck(name="repetition", passed=True, detail="no words")
    freq: dict[str, int] = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    max_freq = max(freq.values())
    ratio = max_freq / len(words)
    passed = ratio <= _MAX_REPEAT_RATIO
    return QualityCheck(
        name="repetition",
        passed=passed,
        detail=f"top word repeats {ratio:.0%} ({'ok' if passed else 'suspiciously repetitive'})",
    )


def _check_resume_patterns(text: str) -> QualityCheck:
    lower = text.lower()
    hits = sum(1 for pat in _EXPECTED_PATTERNS if re.search(pat, lower))
    passed = hits >= 1
    return QualityCheck(
        name="resume_patterns",
        passed=passed,
        detail=f"{hits}/{len(_EXPECTED_PATTERNS)} expected patterns found",
    )


# ── Public API ───────────────────────────────────────────────────────


def validate_extraction(text: str, filename: str = "") -> ExtractionQuality:
    """Run all heuristic checks on *text* and return quality diagnostics.

    Parameters
    ----------
    text : str
        The extracted (normalised) text from a resume.
    filename : str
        Original filename for labelling.

    Returns
    -------
    ExtractionQuality
        Contains per-check results, an overall score, confidence label,
        and a list of human-readable warnings.
    """
    words = text.lower().split()
    char_count = len(text)
    word_count = len(words)
    alpha_count = sum(1 for c in text if c.isalpha() or c.isspace())
    alpha_ratio = alpha_count / max(char_count, 1)

    checks = [
        _check_length(text),
        _check_word_count(words),
        _check_alpha_ratio(text),
        _check_repetition(words),
        _check_resume_patterns(text),
    ]

    passed_count = sum(1 for c in checks if c.passed)
    quality_score = round(passed_count / len(checks), 2) if checks else 0.0

    # Derive confidence label
    if quality_score >= 0.8:
        confidence = "high"
    elif quality_score >= 0.5:
        confidence = "medium"
    else:
        confidence = "low"

    # Build human-readable warnings
    warnings: list[str] = []
    for check in checks:
        if not check.passed:
            if check.name == "text_length":
                warnings.append(f"Very short text ({char_count} chars) — the file may not have parsed correctly.")
            elif check.name == "word_count":
                warnings.append(f"Only {word_count} words extracted — check if the file is a valid resume.")
            elif check.name == "alpha_ratio":
                warnings.append("Text contains many non-alphabetic characters — possible encoding or formatting issues.")
            elif check.name == "repetition":
                warnings.append("Extracted text is suspiciously repetitive — may indicate garbled output.")
            elif check.name == "resume_patterns":
                warnings.append("No typical resume patterns detected (e.g. 'Experience', 'Education', email, dates).")

    return ExtractionQuality(
        filename=filename,
        char_count=char_count,
        word_count=word_count,
        alpha_ratio=round(alpha_ratio, 3),
        quality_score=quality_score,
        confidence=confidence,
        checks=checks,
        warnings=warnings,
    )
