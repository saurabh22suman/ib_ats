"""Shared test fixtures for the ib_ats test suite."""

from __future__ import annotations

import numpy as np
import pytest


class DummyEncoder:
    """Deterministic semantic encoder used across tests."""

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


@pytest.fixture()
def dummy_encoder() -> DummyEncoder:
    """Return a deterministic encoder for unit tests."""
    return DummyEncoder()


@pytest.fixture()
def sample_jd_text() -> str:
    """A realistic data-engineering job description for testing."""
    return (
        "Build scalable data pipelines with Airflow and Spark. "
        "Collaborate with stakeholders and mentor engineers. "
        "Strong Python and SQL skills required. "
        "Experience with AWS cloud infrastructure preferred."
    )


@pytest.fixture()
def sample_resume_text_relevant() -> str:
    """A resume that matches the sample JD well."""
    return (
        "Built ETL pipeline orchestration in Airflow and Spark for warehouse analytics. "
        "Collaborated closely with stakeholders and mentored junior engineers. "
        "Proficient in Python, SQL, and AWS."
    )


@pytest.fixture()
def sample_resume_text_unrelated() -> str:
    """A resume that does NOT match the sample JD."""
    return (
        "Led social branding campaigns in Photoshop and Illustrator. "
        "Focused on ad creatives and social media engagement."
    )
