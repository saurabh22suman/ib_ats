"""Tests for src/sections.py — resume section parsing."""

from __future__ import annotations

from src.sections import ParsedResume, parse_resume_sections


class TestParseResumeSections:
    def test_detects_common_sections(self) -> None:
        text = (
            "John Doe\njohn@example.com\n\n"
            "Summary\n"
            "Experienced data engineer with 5 years of pipeline work.\n\n"
            "Experience\n"
            "Senior Data Engineer at Acme Corp — Built ETL pipelines.\n\n"
            "Education\n"
            "B.S. Computer Science, MIT, 2018\n\n"
            "Skills\n"
            "Python, SQL, Airflow, Spark\n"
        )
        parsed = parse_resume_sections(text, filename="test.pdf")

        assert isinstance(parsed, ParsedResume)
        assert parsed.filename == "test.pdf"
        assert "summary" in parsed.section_names
        assert "experience" in parsed.section_names
        assert "education" in parsed.section_names
        assert "skills" in parsed.section_names

    def test_contact_block_extracted(self) -> None:
        text = (
            "Jane Smith\njane@example.com\n555-1234\n\n"
            "Experience\n"
            "Built things at SomeCo.\n"
        )
        parsed = parse_resume_sections(text, filename="jane.pdf")

        assert "Jane Smith" in parsed.contact_block
        assert "jane@example.com" in parsed.contact_block

    def test_section_content_populated(self) -> None:
        text = (
            "Skills\n"
            "Python, SQL, Airflow, Docker, Kubernetes\n"
        )
        parsed = parse_resume_sections(text)
        skills = parsed.get_section("skills")

        assert skills is not None
        assert "Python" in skills.content
        assert "Kubernetes" in skills.content

    def test_no_headings_falls_back_to_other(self) -> None:
        text = "Just some random text without any known headings whatsoever."
        parsed = parse_resume_sections(text)

        assert len(parsed.sections) == 1
        assert parsed.sections[0].name == "other"
        assert parsed.sections[0].content == text.strip()

    def test_empty_text_returns_other(self) -> None:
        parsed = parse_resume_sections("")
        # empty text means no sections at all
        assert len(parsed.sections) == 0 or parsed.sections[0].name == "other"

    def test_has_section_helper(self) -> None:
        text = "Education\nBS CS from MIT\n\nProjects\nBuilt cool things\n"
        parsed = parse_resume_sections(text)

        assert parsed.has_section("education") is True
        assert parsed.has_section("projects") is True
        assert parsed.has_section("certifications") is False

    def test_professional_summary_variant(self) -> None:
        text = "Professional Summary\nHighly motivated data professional.\n"
        parsed = parse_resume_sections(text)
        assert parsed.has_section("summary") is True

    def test_work_experience_variant(self) -> None:
        text = "Work Experience\nSenior Engineer at FooCorp.\n"
        parsed = parse_resume_sections(text)
        assert parsed.has_section("experience") is True

    def test_technical_skills_variant(self) -> None:
        text = "Technical Skills\nPython, Java, SQL\n"
        parsed = parse_resume_sections(text)
        assert parsed.has_section("skills") is True

    def test_certifications_section(self) -> None:
        text = "Certifications\nAWS Solutions Architect\nCKA\n"
        parsed = parse_resume_sections(text)
        assert parsed.has_section("certifications") is True
