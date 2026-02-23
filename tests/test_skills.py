"""Tests for src/skills.py — skill extraction and comparison."""

from __future__ import annotations

from src.skills import SkillReport, compare_skills, extract_skills


class TestExtractSkills:
    def test_finds_known_skills(self) -> None:
        text = "Proficient in Python, Java, SQL, and Docker. Used Airflow for ETL."
        report = extract_skills(text, filename="dev.pdf")

        assert isinstance(report, SkillReport)
        assert report.total_found > 0
        skill_names = [s.skill for s in report.skills]
        assert "python" in skill_names
        assert "java" in skill_names
        assert "sql" in skill_names
        assert "docker" in skill_names
        assert "airflow" in skill_names

    def test_categorises_skills(self) -> None:
        text = "Python, Docker, Kubernetes, AWS, PostgreSQL, machine learning"
        report = extract_skills(text)

        assert "programming_languages" in report.categories
        assert "python" in report.categories["programming_languages"]
        assert "devops_tools" in report.categories
        assert "cloud_platforms" in report.categories

    def test_no_skills_returns_empty(self) -> None:
        text = "I enjoy hiking and cooking in my free time."
        report = extract_skills(text)

        assert report.total_found == 0
        assert report.skills == []

    def test_case_insensitive(self) -> None:
        text = "PYTHON and DOCKER and KUBERNETES"
        report = extract_skills(text)

        skill_names = [s.skill for s in report.skills]
        assert "python" in skill_names
        assert "docker" in skill_names
        assert "kubernetes" in skill_names

    def test_multi_word_skills(self) -> None:
        text = "Experience with machine learning, natural language processing, and spring boot"
        report = extract_skills(text)

        skill_names = [s.skill for s in report.skills]
        assert "machine learning" in skill_names
        assert "natural language processing" in skill_names
        assert "spring boot" in skill_names

    def test_no_duplicates(self) -> None:
        text = "Python Python Python Python"
        report = extract_skills(text)

        assert report.total_found == 1


class TestCompareSkills:
    def test_matched_and_missing(self) -> None:
        jd = "Looking for Python, SQL, Kubernetes, and Terraform expertise"
        resume = "I know Python and SQL well. Also experienced with Docker."

        result = compare_skills(jd, resume, filename="test.pdf")

        assert "python" in result["matched"]
        assert "sql" in result["matched"]
        assert "kubernetes" in result["missing"]
        assert "terraform" in result["missing"]
        assert "docker" in result["extra"]

    def test_perfect_match(self) -> None:
        jd = "Python SQL Docker"
        resume = "Python SQL Docker"

        result = compare_skills(jd, resume)

        assert result["miss_count"] == 0
        assert result["match_count"] == 3

    def test_no_overlap(self) -> None:
        jd = "Kubernetes Terraform Ansible"
        resume = "Photoshop Illustrator InDesign"

        result = compare_skills(jd, resume)

        assert result["match_count"] == 0
        assert result["miss_count"] > 0
