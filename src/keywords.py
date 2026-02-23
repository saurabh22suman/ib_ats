"""Keyword extraction and gap analysis for ATS resume screening.

Extracts meaningful keywords / phrases from the job description and
checks each resume for coverage.  Results include both exact-match
tokens and semantically similar hits so the reviewer can see which
JD requirements a resume meets and which it misses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.scoring import EncoderLike, _to_numpy

# ── stop-words (lightweight, no nltk dependency) ──────────────────────
_STOP_WORDS: frozenset[str] = frozenset(
    "a an the and or but in on at to for of is are was were be been being "
    "has have had do does did will would shall should may might can could "
    "this that these those it its i me my we our you your he she they them "
    "with from by as into about between through during before after above "
    "below up down out off over under not no nor so if then than too very "
    "just also each every all any both few more most other some such only "
    "own same well back even still already how what which who whom whose "
    "where when why how much many here there".split()
)

# Minimum token length to consider
_MIN_TOKEN_LEN = 2

# Semantic similarity threshold for "close enough" keyword match
_SEMANTIC_MATCH_THRESHOLD = 0.55


@dataclass(slots=True)
class KeywordMatch:
    """Result of matching one JD keyword against a resume."""

    keyword: str
    found_exact: bool
    semantic_score: float  # best cosine similarity (0..1)
    matched: bool  # True if exact OR above threshold


@dataclass(slots=True)
class KeywordReport:
    """Full gap analysis for one resume against the JD."""

    filename: str
    total_keywords: int
    matched_count: int
    missing_count: int
    match_pct: float
    matches: list[KeywordMatch] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)


# ── extraction helpers ────────────────────────────────────────────────


def _tokenize(text: str) -> list[str]:
    """Lowercase tokenisation, dropping stop-words and short tokens."""
    tokens = re.findall(r"[a-zA-Z0-9#+.\-]+", text.lower())
    return [
        t for t in tokens
        if t not in _STOP_WORDS and len(t) >= _MIN_TOKEN_LEN
    ]


def extract_keywords(text: str, max_keywords: int = 40) -> list[str]:
    """Return the most frequent meaningful tokens from *text*.

    De-duplicated, frequency-ordered, capped at *max_keywords*.
    """
    tokens = _tokenize(text)
    if not tokens:
        return []

    freq: dict[str, int] = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1

    sorted_kw = sorted(freq, key=lambda k: freq[k], reverse=True)
    return sorted_kw[:max_keywords]


# ── bigram / phrase extraction ────────────────────────────────────────


def extract_phrases(text: str, max_phrases: int = 15) -> list[str]:
    """Extract meaningful bigram phrases from *text*.

    Only keeps bigrams where both tokens are non-stop-word.
    De-duplicated, frequency-ordered, capped at *max_phrases*.
    """
    tokens = _tokenize(text)
    if len(tokens) < 2:
        return []

    freq: dict[str, int] = {}
    for a, b in zip(tokens, tokens[1:]):
        phrase = f"{a} {b}"
        freq[phrase] = freq.get(phrase, 0) + 1

    sorted_phrases = sorted(freq, key=lambda k: freq[k], reverse=True)
    return sorted_phrases[:max_phrases]


# ── matching ──────────────────────────────────────────────────────────


def _exact_in(keyword: str, resume_lower: str) -> bool:
    """Check if keyword appears as a whole word in the resume."""
    pattern = rf"\b{re.escape(keyword)}\b"
    return bool(re.search(pattern, resume_lower))


def match_keywords(
    jd_keywords: list[str],
    resume_text: str,
    model: EncoderLike | None = None,
) -> list[KeywordMatch]:
    """Match each JD keyword against the resume text.

    Uses exact matching first; if a *model* is supplied, also computes
    semantic similarity between the keyword and each sentence of the
    resume so partial / synonym matches are captured.
    """
    resume_lower = resume_text.lower()

    # Pre-compute resume sentence embeddings once
    resume_sentences: list[str] = []
    resume_embs: np.ndarray | None = None

    if model is not None:
        resume_sentences = [
            s.strip()
            for s in re.split(r"[.\n]", resume_text)
            if s.strip()
        ]
        if resume_sentences:
            resume_embs = _to_numpy(
                model.encode(resume_sentences, normalize_embeddings=True)
            )

    results: list[KeywordMatch] = []
    for kw in jd_keywords:
        exact = _exact_in(kw, resume_lower)
        sem_score = 0.0

        if model is not None and resume_embs is not None and resume_embs.size > 0:
            kw_emb = _to_numpy(model.encode([kw], normalize_embeddings=True))[0]
            sims = resume_embs @ kw_emb
            sem_score = float(np.max(sims)) if sims.size else 0.0
            sem_score = max(0.0, min(1.0, sem_score))

        matched = exact or sem_score >= _SEMANTIC_MATCH_THRESHOLD
        results.append(KeywordMatch(keyword=kw, found_exact=exact, semantic_score=round(sem_score, 4), matched=matched))

    return results


# ── public API ────────────────────────────────────────────────────────


def build_keyword_report(
    jd_text: str,
    resume_filename: str,
    resume_text: str,
    model: EncoderLike | None = None,
    max_keywords: int = 40,
) -> KeywordReport:
    """Full keyword gap analysis for a single resume.

    Parameters
    ----------
    jd_text:
        Raw job description text.
    resume_filename:
        Filename for labelling.
    resume_text:
        Raw resume text.
    model:
        Optional sentence-transformer encoder for semantic matching.
    max_keywords:
        Maximum keywords to extract from the JD.
    """
    keywords = extract_keywords(jd_text, max_keywords=max_keywords)
    if not keywords:
        return KeywordReport(
            filename=resume_filename,
            total_keywords=0,
            matched_count=0,
            missing_count=0,
            match_pct=0.0,
        )

    matches = match_keywords(keywords, resume_text, model=model)
    matched_count = sum(1 for m in matches if m.matched)
    missing = [m.keyword for m in matches if not m.matched]

    return KeywordReport(
        filename=resume_filename,
        total_keywords=len(keywords),
        matched_count=matched_count,
        missing_count=len(missing),
        match_pct=round(matched_count / len(keywords) * 100, 1) if keywords else 0.0,
        matches=matches,
        missing_keywords=missing,
    )
