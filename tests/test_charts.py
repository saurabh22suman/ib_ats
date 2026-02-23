from __future__ import annotations

import altair as alt
import pandas as pd

from src.charts import build_score_chart


def test_build_score_chart_returns_altair_chart() -> None:
    results_df = pd.DataFrame(
        [
            {"filename": "resume_a.pdf", "ats_score": 72.1},
            {"filename": "resume_b.pdf", "ats_score": 88.4},
        ]
    )

    chart = build_score_chart(results_df)

    assert isinstance(chart, alt.Chart)


def test_build_score_chart_sorts_scores_descending() -> None:
    results_df = pd.DataFrame(
        [
            {"filename": "low.pdf", "ats_score": 45.0},
            {"filename": "high.pdf", "ats_score": 91.5},
            {"filename": "mid.pdf", "ats_score": 74.2},
        ]
    )

    chart = build_score_chart(results_df)

    assert chart.data["filename"].tolist() == ["high.pdf", "mid.pdf", "low.pdf"]
    assert chart.data["ats_score"].tolist() == [91.5, 74.2, 45.0]


def test_build_score_chart_handles_single_and_multiple_rows() -> None:
    single_df = pd.DataFrame([{"filename": "only.pdf", "ats_score": 80.0}])
    multiple_df = pd.DataFrame(
        [
            {"filename": "one.pdf", "ats_score": 65.0},
            {"filename": "two.pdf", "ats_score": 70.0},
        ]
    )

    single_chart = build_score_chart(single_df)
    multiple_chart = build_score_chart(multiple_df)

    assert len(single_chart.data) == 1
    assert len(multiple_chart.data) == 2
