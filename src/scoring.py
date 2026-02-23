from __future__ import annotations

from dataclasses import replace
from typing import Protocol

import numpy as np

from src.models import ResumeScore, ResumeText

DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 120


class EncoderLike(Protocol):
    def encode(self, texts, normalize_embeddings: bool = True):  # noqa: ANN001
        ...


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 1.0
    return numerator / denominator


def calculate_structured_ats_score(
    *,
    total_required_skills: int,
    matched_skills: int,
    total_keywords: int,
    matched_keywords: int,
    semantic_similarity: float,
    total_critical_skills: int,
    missing_critical_skills: int,
    required_years_experience: float,
    candidate_years_experience: float,
) -> dict[str, float | int]:
    skills_score = _clamp_01(_safe_ratio(matched_skills, total_required_skills))
    keyword_score = _clamp_01(_safe_ratio(matched_keywords, total_keywords))
    semantic_score = _clamp_01(semantic_similarity)
    experience_score = _clamp_01(_safe_ratio(candidate_years_experience, required_years_experience))

    base_score = (
        0.35 * skills_score
        + 0.25 * semantic_score
        + 0.20 * keyword_score
        + 0.20 * experience_score
    )

    if total_critical_skills == 0:
        penalty = 0.0
    else:
        critical_miss_ratio = _clamp_01(_safe_ratio(missing_critical_skills, total_critical_skills))
        penalty = 0.20 * critical_miss_ratio

    final_score = base_score * (1 - penalty)

    if skills_score > 0.85:
        final_score += 0.05

    final_score = _clamp_01(final_score)

    return {
        "skills_score": round(skills_score, 3),
        "keyword_score": round(keyword_score, 3),
        "semantic_score": round(semantic_score, 3),
        "experience_score": round(experience_score, 3),
        "base_score": round(base_score, 3),
        "penalty_applied": round(penalty, 3),
        "final_score": round(final_score, 3),
        "final_score_percentage": int(round(final_score * 100)),
    }


def _chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []

    paragraphs = [part.strip() for part in stripped.split("\n") if part.strip()]
    if not paragraphs:
        paragraphs = [stripped]

    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if not current:
            current = paragraph
            continue

        proposed = f"{current}\n{paragraph}"
        if len(proposed) <= chunk_size:
            current = proposed
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n{paragraph}".strip()

    if current:
        chunks.append(current)

    normalized_chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return normalized_chunks or [stripped]


def _to_numpy(embeddings) -> np.ndarray:  # noqa: ANN001
    if isinstance(embeddings, np.ndarray):
        return embeddings
    return np.asarray(embeddings, dtype=float)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    value = float(np.dot(a, b))
    return max(0.0, min(1.0, value))


def _coverage_similarity(jd_chunk_embs: np.ndarray, resume_chunk_embs: np.ndarray) -> float:
    if jd_chunk_embs.size == 0 or resume_chunk_embs.size == 0:
        return 0.0

    maxima: list[float] = []
    for jd_emb in jd_chunk_embs:
        similarities = resume_chunk_embs @ jd_emb
        best = float(np.max(similarities)) if similarities.size else 0.0
        maxima.append(max(0.0, min(1.0, best)))

    if not maxima:
        return 0.0
    return float(np.mean(maxima))


def _score_single_resume(jd_text: str, resume: ResumeText, model: EncoderLike) -> ResumeScore:
    if resume.error:
        return ResumeScore(
            filename=resume.filename,
            ats_score=0.0,
            global_similarity=0.0,
            coverage_similarity=0.0,
            rank=None,
            error=resume.error,
        )

    if not resume.text.strip():
        return ResumeScore(
            filename=resume.filename,
            ats_score=0.0,
            global_similarity=0.0,
            coverage_similarity=0.0,
            rank=None,
            error="Resume text is empty",
        )

    try:
        jd_chunks = _chunk_text(jd_text)
        resume_chunks = _chunk_text(resume.text)

        full_embeddings = _to_numpy(model.encode([jd_text, resume.text], normalize_embeddings=True))
        jd_full_emb = full_embeddings[0]
        resume_full_emb = full_embeddings[1]
        global_similarity = _cosine(jd_full_emb, resume_full_emb)

        jd_chunk_embs = _to_numpy(model.encode(jd_chunks, normalize_embeddings=True))
        resume_chunk_embs = _to_numpy(model.encode(resume_chunks, normalize_embeddings=True))
        coverage_similarity = _coverage_similarity(jd_chunk_embs, resume_chunk_embs)

        final_score = (0.65 * coverage_similarity + 0.35 * global_similarity) * 100
        final_score = round(max(0.0, min(100.0, final_score)), 2)
    except Exception as exc:  # pylint: disable=broad-except
        return ResumeScore(
            filename=resume.filename,
            ats_score=0.0,
            global_similarity=0.0,
            coverage_similarity=0.0,
            rank=None,
            error=str(exc) or "Failed to score resume",
        )

    return ResumeScore(
        filename=resume.filename,
        ats_score=final_score,
        global_similarity=round(global_similarity, 4),
        coverage_similarity=round(coverage_similarity, 4),
        rank=None,
        error=None,
    )


def score_resumes(jd_text: str, resumes: list[ResumeText], model: EncoderLike) -> list[ResumeScore]:
    if not jd_text.strip():
        raise ValueError("Job description text must be non-empty")

    scored_rows = [_score_single_resume(jd_text, resume, model) for resume in resumes]

    valid = [row for row in scored_rows if not row.error]
    valid_sorted = sorted(valid, key=lambda row: row.ats_score, reverse=True)

    rank_by_filename = {row.filename: idx + 1 for idx, row in enumerate(valid_sorted)}

    ranked_rows: list[ResumeScore] = []
    for row in scored_rows:
        if row.error:
            ranked_rows.append(row)
        else:
            ranked_rows.append(replace(row, rank=rank_by_filename[row.filename]))

    ranked_rows.sort(
        key=lambda row: (
            row.error is not None,
            row.rank if row.rank is not None else float("inf"),
            row.filename.lower(),
        )
    )

    return ranked_rows
