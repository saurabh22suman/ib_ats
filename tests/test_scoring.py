from __future__ import annotations

import numpy as np

from src.models import ResumeScore, ResumeText
from src.scoring import score_resumes


class DummyEncoder:
    """Deterministic semantic encoder for unit tests."""

    _weights = {
        "pipeline": np.array([2.0, 0.0, 0.2, 0.0]),
        "etl": np.array([2.0, 0.0, 0.2, 0.0]),
        "airflow": np.array([1.5, 0.0, 0.6, 0.0]),
        "spark": np.array([1.5, 0.0, 0.6, 0.0]),
        "warehouse": np.array([1.3, 0.0, 0.3, 0.0]),
        "data": np.array([1.0, 0.0, 0.2, 0.0]),
        "stakeholder": np.array([0.2, 1.7, 0.0, 0.0]),
        "collaborate": np.array([0.2, 1.5, 0.0, 0.0]),
        "mentor": np.array([0.1, 1.5, 0.0, 0.0]),
        "lead": np.array([0.1, 1.2, 0.0, 0.0]),
        "python": np.array([0.0, 0.0, 1.2, 0.0]),
        "sql": np.array([0.0, 0.0, 1.2, 0.0]),
        "aws": np.array([0.0, 0.0, 1.2, 0.0]),
        "photoshop": np.array([0.0, 0.0, 0.0, 2.2]),
        "branding": np.array([0.0, 0.0, 0.0, 2.0]),
        "social": np.array([0.0, 0.0, 0.0, 1.8]),
    }

    def encode(self, texts, normalize_embeddings: bool = True):
        if isinstance(texts, str):
            texts = [texts]

        embeddings = np.vstack([self._embed(text) for text in texts])
        if normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            embeddings = embeddings / norms
        return embeddings

    def _embed(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vector = np.zeros(4, dtype=float)
        for token, weight in self._weights.items():
            if token in lowered:
                vector += weight
        return vector


def _lookup(results: list[ResumeScore]) -> dict[str, ResumeScore]:
    return {result.filename: result for result in results}


def test_contextually_relevant_resume_scores_higher_than_unrelated() -> None:
    jd_text = (
        "Build scalable data pipelines with Airflow and Spark. "
        "Collaborate with stakeholders and mentor engineers."
    )
    resumes = [
        ResumeText(
            filename="relevant.pdf",
            text=(
                "Built ETL pipeline orchestration in Airflow and Spark for warehouse analytics. "
                "Collaborated closely with stakeholders and mentored junior engineers."
            ),
        ),
        ResumeText(
            filename="unrelated.pdf",
            text=(
                "Led social branding campaigns in Photoshop and Illustrator. "
                "Focused on ad creatives and social media engagement."
            ),
        ),
    ]

    results = score_resumes(jd_text, resumes, model=DummyEncoder())
    indexed = _lookup(results)

    assert indexed["relevant.pdf"].ats_score > indexed["unrelated.pdf"].ats_score


def test_keyword_stuffed_resume_does_not_beat_context_relevant_resume() -> None:
    jd_text = (
        "Design and operate ETL pipelines, partner with stakeholders, and mentor teammates "
        "to improve data platform reliability."
    )
    resumes = [
        ResumeText(
            filename="contextual.pdf",
            text=(
                "Owned ETL pipeline reliability and collaborated with stakeholders on roadmap priorities. "
                "Mentored engineers and improved production data quality."
            ),
        ),
        ResumeText(
            filename="keyword_stuffed.pdf",
            text=(
                "Python SQL AWS Python SQL AWS Python SQL AWS. "
                "Python SQL AWS Python SQL AWS."
            ),
        ),
    ]

    results = score_resumes(jd_text, resumes, model=DummyEncoder())
    indexed = _lookup(results)

    assert indexed["contextual.pdf"].ats_score > indexed["keyword_stuffed.pdf"].ats_score


def test_scores_are_bounded_between_zero_and_hundred() -> None:
    jd_text = "Build data pipelines and collaborate with stakeholders"
    resumes = [
        ResumeText(filename="good.pdf", text="Built data pipelines and collaborated on platform goals"),
        ResumeText(filename="bad.pdf", text="Photoshop branding social campaigns"),
    ]

    results = score_resumes(jd_text, resumes, model=DummyEncoder())

    for result in results:
        if not result.error:
            assert 0.0 <= result.ats_score <= 100.0


def test_valid_resumes_are_ranked_by_score_descending() -> None:
    jd_text = "Build ETL pipeline systems and collaborate with stakeholders"
    resumes = [
        ResumeText(filename="best.pdf", text="ETL pipeline Airflow Spark collaborate with stakeholder teams"),
        ResumeText(filename="middle.pdf", text="Data pipeline development with SQL and some collaboration"),
        ResumeText(filename="lowest.pdf", text="Branding and social design in Photoshop"),
    ]

    results = score_resumes(jd_text, resumes, model=DummyEncoder())
    valid = [row for row in results if not row.error]

    assert [row.filename for row in valid] == ["best.pdf", "middle.pdf", "lowest.pdf"]
    assert [row.rank for row in valid] == [1, 2, 3]


def test_per_file_failures_do_not_break_batch() -> None:
    jd_text = "Build ETL pipelines and mentor engineering teams"
    resumes = [
        ResumeText(filename="good.pdf", text="Built ETL pipeline systems and mentored engineers"),
        ResumeText(filename="corrupt.pdf", text="", error="Could not extract PDF text"),
        ResumeText(filename="also_good.pdf", text="Improved data pipeline reliability in production"),
    ]

    results = score_resumes(jd_text, resumes, model=DummyEncoder())
    indexed = _lookup(results)

    assert indexed["corrupt.pdf"].error == "Could not extract PDF text"
    assert indexed["corrupt.pdf"].rank is None

    valid = [row for row in results if not row.error]
    assert len(valid) == 2
    assert {row.rank for row in valid} == {1, 2}
