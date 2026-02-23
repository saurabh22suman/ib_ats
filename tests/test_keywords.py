"""Tests for src/keywords.py — keyword extraction and gap analysis."""

from __future__ import annotations

from src.keywords import (
    KeywordReport,
    build_keyword_report,
    extract_keywords,
    extract_phrases,
    match_keywords,
)


class TestExtractKeywords:
    def test_returns_meaningful_tokens(self) -> None:
        text = "Build scalable data pipelines with Airflow and Spark"
        keywords = extract_keywords(text)
        assert "build" in keywords
        assert "data" in keywords
        assert "pipelines" in keywords
        # stop-words should be excluded
        assert "with" not in keywords
        assert "and" not in keywords

    def test_respects_max_keywords(self) -> None:
        text = "python java ruby go rust swift kotlin scala php perl bash lua"
        keywords = extract_keywords(text, max_keywords=5)
        assert len(keywords) <= 5

    def test_frequency_ordering(self) -> None:
        text = "data data data pipeline pipeline airflow"
        keywords = extract_keywords(text)
        assert keywords[0] == "data"
        assert keywords[1] == "pipeline"

    def test_empty_text_returns_empty(self) -> None:
        assert extract_keywords("") == []
        assert extract_keywords("   ") == []


class TestExtractPhrases:
    def test_returns_bigrams(self) -> None:
        text = "Build scalable data pipelines and data warehouse systems"
        phrases = extract_phrases(text)
        assert len(phrases) > 0
        assert any("data" in p for p in phrases)

    def test_empty_text_returns_empty(self) -> None:
        assert extract_phrases("") == []

    def test_single_word_returns_empty(self) -> None:
        assert extract_phrases("python") == []


class TestMatchKeywords:
    def test_exact_match_detected(self) -> None:
        results = match_keywords(["python", "sql"], "I know Python and SQL well")
        assert results[0].found_exact is True
        assert results[0].matched is True

    def test_missing_keyword_not_matched(self) -> None:
        results = match_keywords(["kubernetes"], "I know Python and SQL")
        assert results[0].found_exact is False
        assert results[0].matched is False

    def test_semantic_match_with_model(self, dummy_encoder) -> None:
        # "etl" and "pipeline" share the same embedding direction in DummyEncoder
        results = match_keywords(
            ["pipeline"],
            "Built ETL systems at scale",
            model=dummy_encoder,
        )
        assert results[0].semantic_score > 0.0

    def test_no_model_gives_zero_semantic(self) -> None:
        results = match_keywords(["kubernetes"], "Docker container orchestration")
        assert results[0].semantic_score == 0.0


class TestBuildKeywordReport:
    def test_full_report_structure(self) -> None:
        jd = "Build data pipelines with Python and SQL on AWS"
        resume = "Experienced Python developer with SQL and AWS skills data pipeline"
        report = build_keyword_report(jd, "test.pdf", resume)

        assert isinstance(report, KeywordReport)
        assert report.filename == "test.pdf"
        assert report.total_keywords > 0
        assert report.matched_count > 0
        assert 0.0 <= report.match_pct <= 100.0

    def test_empty_jd_gives_zero_report(self) -> None:
        report = build_keyword_report("", "test.pdf", "Some resume text")
        assert report.total_keywords == 0
        assert report.matched_count == 0

    def test_missing_keywords_listed(self) -> None:
        jd = "kubernetes docker terraform ansible"
        resume = "I know Python and SQL"
        report = build_keyword_report(jd, "test.pdf", resume)
        assert report.missing_count > 0
        assert len(report.missing_keywords) == report.missing_count

    def test_with_semantic_model(self, dummy_encoder) -> None:
        jd = "Build data pipelines and collaborate with stakeholders"
        resume = "Built ETL pipeline systems and worked with stakeholder teams"
        report = build_keyword_report(jd, "match.pdf", resume, model=dummy_encoder)

        assert report.matched_count > 0
        assert report.match_pct > 0.0
