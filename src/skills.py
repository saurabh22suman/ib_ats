"""Skill extraction module — extracts and categorises skills from resume text.

Uses a curated, extensible taxonomy of technical and soft skills.
No external model required — pure string matching with normalisation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── Skill taxonomy ───────────────────────────────────────────────────
# Each category maps to a frozenset of known skills (lowercased).
# This is intentionally all-in-one to keep the project lightweight.

SKILL_TAXONOMY: dict[str, frozenset[str]] = {
    "programming_languages": frozenset({
        "python", "java", "javascript", "typescript", "c", "c++", "c#",
        "go", "golang", "rust", "ruby", "php", "swift", "kotlin",
        "scala", "r", "matlab", "perl", "bash", "shell", "lua",
        "dart", "objective-c", "groovy", "haskell", "elixir", "clojure",
    }),
    "web_frameworks": frozenset({
        "react", "reactjs", "angular", "vue", "vuejs", "next.js", "nextjs",
        "nuxt", "nuxtjs", "express", "expressjs", "django", "flask",
        "fastapi", "spring", "spring boot", "rails", "ruby on rails",
        "asp.net", "laravel", "svelte", "gatsby", "remix",
    }),
    "data_engineering": frozenset({
        "spark", "pyspark", "hadoop", "hive", "kafka", "airflow",
        "dbt", "snowflake", "databricks", "bigquery", "redshift",
        "flink", "nifi", "etl", "data pipeline", "data warehouse",
        "data lake", "medallion architecture", "delta lake",
    }),
    "databases": frozenset({
        "sql", "mysql", "postgresql", "postgres", "mongodb", "redis",
        "cassandra", "dynamodb", "elasticsearch", "neo4j", "sqlite",
        "oracle", "sql server", "mariadb", "cockroachdb", "firestore",
        "cosmosdb", "couchdb", "influxdb", "timescaledb",
    }),
    "cloud_platforms": frozenset({
        "aws", "azure", "gcp", "google cloud", "heroku", "digitalocean",
        "cloudflare", "vercel", "netlify", "oracle cloud",
    }),
    "cloud_services": frozenset({
        "ec2", "s3", "lambda", "ecs", "eks", "fargate", "cloudformation",
        "sagemaker", "glue", "kinesis", "sqs", "sns", "api gateway",
        "step functions", "rds", "aurora", "emr",
        "azure functions", "azure devops", "aks", "azure ml",
        "cloud run", "cloud functions", "gke", "pub/sub", "dataflow",
    }),
    "devops_tools": frozenset({
        "docker", "kubernetes", "k8s", "terraform", "ansible", "puppet",
        "chef", "jenkins", "github actions", "gitlab ci", "circleci",
        "travis ci", "argo cd", "helm", "istio", "prometheus",
        "grafana", "datadog", "new relic", "splunk", "pagerduty",
        "vagrant", "ci/cd", "nginx", "apache",
    }),
    "ml_ai": frozenset({
        "machine learning", "deep learning", "nlp",
        "natural language processing", "computer vision", "tensorflow",
        "pytorch", "keras", "scikit-learn", "sklearn", "xgboost",
        "lightgbm", "hugging face", "transformers", "bert", "gpt",
        "llm", "langchain", "rag", "mlflow", "mlops", "feature store",
        "model serving", "reinforcement learning", "generative ai",
        "openai", "stable diffusion", "neural network",
    }),
    "data_analysis": frozenset({
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
        "tableau", "power bi", "looker", "excel", "jupyter",
        "data visualization", "statistics", "a/b testing",
    }),
    "version_control": frozenset({
        "git", "github", "gitlab", "bitbucket", "svn", "mercurial",
    }),
    "soft_skills": frozenset({
        "leadership", "communication", "teamwork", "collaboration",
        "problem solving", "critical thinking", "time management",
        "mentoring", "agile", "scrum", "kanban", "stakeholder management",
        "project management", "cross-functional", "presentation",
    }),
    "testing": frozenset({
        "pytest", "junit", "mocha", "jest", "cypress", "selenium",
        "playwright", "unit testing", "integration testing",
        "test automation", "tdd", "bdd",
    }),
    "security": frozenset({
        "oauth", "jwt", "ssl", "tls", "encryption", "sso",
        "penetration testing", "soc2", "gdpr", "hipaa", "owasp",
        "iam", "rbac", "zero trust",
    }),
}


@dataclass(slots=True)
class ExtractedSkill:
    """One skill found in text."""

    skill: str
    category: str


@dataclass(slots=True)
class SkillReport:
    """Aggregated skill extraction result."""

    filename: str
    skills: list[ExtractedSkill] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    total_found: int = 0


# ── extraction ───────────────────────────────────────────────────────


def _normalise(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_skills(text: str, filename: str = "") -> SkillReport:
    """Scan *text* for known skills from the taxonomy.

    Returns a ``SkillReport`` with categorised skill hits.
    """
    normalised = _normalise(text)

    found: list[ExtractedSkill] = []
    cats: dict[str, list[str]] = {}
    seen: set[str] = set()

    # Check multi-word skills first (longer patterns), then single-word
    for category, skills in SKILL_TAXONOMY.items():
        # Sort descending by length so "spring boot" is matched before "spring"
        for skill in sorted(skills, key=len, reverse=True):
            if skill in seen:
                continue
            # Word-boundary match
            pattern = rf"\b{re.escape(skill)}\b"
            if re.search(pattern, normalised):
                seen.add(skill)
                found.append(ExtractedSkill(skill=skill, category=category))
                cats.setdefault(category, []).append(skill)

    return SkillReport(
        filename=filename,
        skills=found,
        categories=cats,
        total_found=len(found),
    )


@dataclass(slots=True)
class SkillComparison:
    """Result of comparing JD skills against resume skills."""

    filename: str
    jd_skills: list[str]
    resume_skills: list[str]
    matched: list[str]
    missing: list[str]
    extra: list[str]
    match_count: int
    miss_count: int

    def get(self, key: str, default=None):
        """Dict-like access for backward compatibility."""
        return getattr(self, key, default)

    def __getitem__(self, key: str):
        return getattr(self, key)


def compare_skills(
    jd_text: str,
    resume_text: str,
    filename: str = "",
) -> SkillComparison:
    """Compare JD-required skills against resume skills.

    Returns a ``SkillComparison`` with matched/missing/extra skill lists.
    """
    jd_report = extract_skills(jd_text, filename="jd")
    resume_report = extract_skills(resume_text, filename=filename)

    jd_set = {s.skill for s in jd_report.skills}
    resume_set = {s.skill for s in resume_report.skills}

    matched = sorted(jd_set & resume_set)
    missing = sorted(jd_set - resume_set)
    extra = sorted(resume_set - jd_set)

    return SkillComparison(
        filename=filename,
        jd_skills=sorted(jd_set),
        resume_skills=sorted(resume_set),
        matched=matched,
        missing=missing,
        extra=extra,
        match_count=len(matched),
        miss_count=len(missing),
    )
