"""Tests for src/validator.py — extraction quality validation."""

from __future__ import annotations

from src.validator import ExtractionQuality, validate_extraction


class TestValidateExtraction:
    def test_good_resume_gets_high_confidence(self) -> None:
        text = (
            "John Doe john.doe@example.com "
            "Experience "
            "Senior Data Engineer at Acme Corp 2020-2023. "
            "Built ETL pipelines using Airflow and Spark. "
            "Education "
            "B.S. Computer Science, MIT, 2018. "
            "Skills "
            "Python, SQL, AWS, Docker, Kubernetes."
        )
        result = validate_extraction(text, filename="good_resume.pdf")

        assert isinstance(result, ExtractionQuality)
        assert result.confidence == "high"
        assert result.quality_score >= 0.8
        assert len(result.warnings) == 0

    def test_empty_text_gets_low_confidence(self) -> None:
        result = validate_extraction("", filename="empty.pdf")

        assert result.confidence == "low"
        assert result.quality_score <= 0.4
        assert len(result.warnings) > 0

    def test_short_text_warns(self) -> None:
        result = validate_extraction("Hello world", filename="short.pdf")

        assert result.confidence == "low"
        assert any("short" in w.lower() or "chars" in w.lower() for w in result.warnings)

    def test_garbled_text_warns(self) -> None:
        # Simulate encoding garbage
        garbage = "♠♣♦♥☺☻ ▲▼◄►" * 20
        result = validate_extraction(garbage, filename="garbled.pdf")

        assert result.confidence != "high"
        assert any("non-alphabetic" in w or "encoding" in w for w in result.warnings)

    def test_repetitive_text_warns(self) -> None:
        # Simulate a garbled extraction with extreme repetition
        repetitive = " ".join(["python"] * 100)
        result = validate_extraction(repetitive, filename="repetitive.pdf")

        assert any("repetitive" in w.lower() for w in result.warnings)

    def test_no_resume_patterns_warns(self) -> None:
        text = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore"
        result = validate_extraction(text, filename="lorem.pdf")

        assert any("patterns" in w.lower() for w in result.warnings)

    def test_real_resume_like_text(self) -> None:
        text = (
            "Jane Smith jane@example.com 555-1234 "
            "Professional Summary "
            "Senior software engineer with 8 years of experience building "
            "distributed systems and data pipelines. "
            "Work Experience "
            "Lead Engineer at TechCorp 2019-2023 "
            "Designed microservices architecture serving 10M requests daily. "
            "Software Engineer at StartupCo 2015-2019 "
            "Built real-time analytics pipeline processing 500K events per second. "
            "Education "
            "Master of Science in Computer Science, Stanford University, 2015 "
            "Bachelor of Science in Mathematics, UC Berkeley, 2013 "
            "Technical Skills "
            "Python Java Go SQL PostgreSQL Redis Docker Kubernetes AWS Terraform "
            "Certifications "
            "AWS Solutions Architect Professional 2022"
        )
        result = validate_extraction(text, filename="jane_smith.pdf")

        assert result.confidence == "high"
        assert result.quality_score == 1.0
        assert result.warnings == []
        assert result.word_count > 50

    def test_checks_count(self) -> None:
        result = validate_extraction("some text here", filename="test.pdf")
        assert len(result.checks) == 5  # length, words, alpha, repetition, patterns

    def test_filename_preserved(self) -> None:
        result = validate_extraction("test", filename="my_resume.docx")
        assert result.filename == "my_resume.docx"
