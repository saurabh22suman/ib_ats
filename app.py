from __future__ import annotations

import html
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None

from src.keywords import build_keyword_report, KeywordReport
from src.models import ResumeScore, ResumeText
from src.parser import extract_text
from src.scoring import calculate_structured_ats_score, score_resumes
from src.sections import parse_resume_sections, ParsedResume
from src.skills import compare_skills
from src.validator import validate_extraction, ExtractionQuality

_FAVICON_PATH = Path(__file__).resolve().parent / "static" / "favicon.svg"
_HOW_IT_WORKS_QUERY_VALUE = "1"


def _render_header_html() -> str:
    how_it_works_button = (
        f'<a class="how-it-works-link" href="?how_it_works={_HOW_IT_WORKS_QUERY_VALUE}" '
        'target="_self" role="button" aria-label="How it works">How it works</a>'
    )
    return _HEADER_HTML.replace("__HOW_IT_WORKS_BUTTON__", how_it_works_button)


def load_embedding_model() -> Any:
    cache_dir = os.getenv("IB_ATS_MODEL_CACHE_DIR")
    if not cache_dir:
        cache_dir = str(Path(__file__).resolve().parent / ".model_cache")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not available")
    return SentenceTransformer("all-MiniLM-L6-v2", cache_folder=cache_dir, local_files_only=True)

def run_screening_pipeline(jd_text: str, resume_uploads: list[Any], model: Any) -> pd.DataFrame:
    resumes: list[ResumeText] = []
    for upload in resume_uploads:
        filename = getattr(upload, "name", "unknown")
        try:
            raw_bytes = upload.getvalue()
            extracted_text = extract_text(raw_bytes, filename)
            resumes.append(ResumeText(filename=filename, text=extracted_text, error=None))
        except Exception as exc:
            resumes.append(ResumeText(filename=filename, text="", error=str(exc)))
    scored: list[ResumeScore] = score_resumes(jd_text, resumes, model)
    return pd.DataFrame([row.to_dict() for row in scored])


def _extract_experience_years(text: str) -> float:
    lower = text.lower()
    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)",
        r"(?:experience|exp)[^\d]{0,20}(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)",
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs)[^\n]{0,20}(?:experience|exp)",
    ]
    candidates: list[float] = []
    for pattern in patterns:
        for match in re.findall(pattern, lower):
            try:
                candidates.append(float(match))
            except ValueError:
                continue
    if not candidates:
        return 0.0
    return max(candidates)


def _build_structured_scores(
    jd_text: str,
    resume_uploads: list[Any],
    results_df: pd.DataFrame,
    keyword_reports: list[KeywordReport],
    skill_comparisons: list[dict],
) -> dict[str, dict[str, float | int]]:
    filename_to_text: dict[str, str] = {}
    for upload in resume_uploads:
        filename = getattr(upload, "name", "unknown")
        try:
            filename_to_text[filename] = extract_text(upload.getvalue(), filename)
        except Exception:
            continue

    kw_by_filename = {report.filename: report for report in keyword_reports}
    sk_by_filename = {comp["filename"]: comp for comp in skill_comparisons}

    jd_skill_comp = compare_skills(jd_text, jd_text, filename="jd")
    total_critical_skills = len(jd_skill_comp.get("jd_skills", []))
    required_years_experience = _extract_experience_years(jd_text)

    structured_scores: dict[str, dict[str, float | int]] = {}

    for _, row in results_df.iterrows():
        filename = row["filename"]
        if pd.notna(row.get("error")):
            continue

        kw = kw_by_filename.get(filename)
        sk = sk_by_filename.get(filename, {})
        resume_text = filename_to_text.get(filename, "")

        total_required_skills = int(sk.get("match_count", 0) + sk.get("miss_count", 0))
        matched_skills = int(sk.get("match_count", 0))

        total_keywords = int(kw.total_keywords) if kw else 0
        matched_keywords = int(kw.matched_count) if kw else 0

        missing_critical_skills = int(sk.get("miss_count", 0))
        candidate_years_experience = _extract_experience_years(resume_text)

        structured_scores[filename] = calculate_structured_ats_score(
            total_required_skills=total_required_skills,
            matched_skills=matched_skills,
            total_keywords=total_keywords,
            matched_keywords=matched_keywords,
            semantic_similarity=float(row.get("global_similarity", 0.0)),
            total_critical_skills=total_critical_skills,
            missing_critical_skills=missing_critical_skills,
            required_years_experience=required_years_experience,
            candidate_years_experience=candidate_years_experience,
        )

    return structured_scores


def _apply_structured_scores_to_results(
    results_df: pd.DataFrame,
    structured_scores: dict[str, dict[str, float | int]],
) -> pd.DataFrame:
    updated = results_df.copy()

    for idx, row in updated.iterrows():
        payload = structured_scores.get(row["filename"])
        if not payload or pd.notna(row.get("error")):
            continue
        updated.at[idx, "ats_score"] = float(payload["final_score"] * 100)

    valid = updated[updated["error"].isna()].copy()
    valid = valid.sort_values(["ats_score", "filename"], ascending=[False, True]).reset_index(drop=True)
    rank_map = {row["filename"]: i + 1 for i, (_, row) in enumerate(valid.iterrows())}

    updated["rank"] = updated["filename"].map(rank_map)
    return updated

def _collect_detailed_analysis(
    jd_text: str, resume_uploads: list[Any], model: Any,
) -> tuple[list[KeywordReport], list[ParsedResume], list[dict], list[ExtractionQuality]]:
    keyword_reports: list[KeywordReport] = []
    parsed_resumes: list[ParsedResume] = []
    skill_comparisons: list[dict] = []
    quality_reports: list[ExtractionQuality] = []
    for upload in resume_uploads:
        filename = getattr(upload, "name", "unknown")
        try:
            text = extract_text(upload.getvalue(), filename)
        except Exception:
            continue
        quality_reports.append(validate_extraction(text, filename=filename))
        keyword_reports.append(build_keyword_report(jd_text, filename, text, model=model))
        parsed_resumes.append(parse_resume_sections(text, filename=filename))
        skill_comparisons.append({"filename": filename, **compare_skills(jd_text, text, filename=filename)})
    return keyword_reports, parsed_resumes, skill_comparisons, quality_reports

_SUPPORTED_EXTENSIONS = (".pdf", ".docx")

def _is_supported_file(filename: str) -> bool:
    return any(filename.lower().endswith(ext) for ext in _SUPPORTED_EXTENSIONS)

def _sc(score: float, for_gradient: bool = False) -> str:
    if score >= 80: return "linear-gradient(135deg, #10B981 0%, #047857 100%)" if for_gradient else "#10B981"
    if score >= 60: return "linear-gradient(135deg, #F59E0B 0%, #B45309 100%)" if for_gradient else "#F59E0B"
    return "linear-gradient(135deg, #EF4444 0%, #991B1B 100%)" if for_gradient else "#EF4444"

def _ring(score: float, sz: int = 160) -> str:
    r = (sz - 16) / 2
    c = math.pi * 2 * r
    pct = max(0.0, min(score, 100.0)) / 100.0
    col = _sc(score)
    return (
        f'<svg width="{sz}" height="{sz}" viewBox="0 0 {sz} {sz}">'
        f'<circle cx="{sz//2}" cy="{sz//2}" r="{r}" fill="none" stroke="#E5E7EB" stroke-width="14"/>'
        f'<circle cx="{sz//2}" cy="{sz//2}" r="{r}" fill="none" stroke="{col}" stroke-width="14" '
        f'stroke-dasharray="{c}" stroke-dashoffset="{c*(1-pct)}" stroke-linecap="round" '
        f'transform="rotate(-90 {sz//2} {sz//2})" style="transition: stroke-dashoffset 1.5s ease-in-out"/>'
        f'<text x="50%" y="54%" text-anchor="middle" dominant-baseline="middle" '
        f'font-family="Inter,sans-serif" font-size="{sz//3.5}" font-weight="800" fill="#0e1a2b">'
        f'{score:.0f}</text></svg>'
    )

def _progress_bar_html(label: str, value: float, max_val: float = 100.0) -> str:
    pct = min(value / max(max_val, 1) * 100, 100)
    col = _sc(pct)
    return (
        f'<div style="margin-bottom:1rem">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.95rem;margin-bottom:6px">'
        f'<span style="color:#0e1a2b;font-weight:700">{label}</span>'
        f'<span style="color:{col};font-weight:800">{pct:.0f}%</span></div>'
        f'<div style="background:#F3F4F6;border-radius:10px;height:10px;overflow:hidden">'
        f'<div style="width:{pct:.0f}%;height:100%;background:{"linear-gradient(90deg, "+col+", "+col+"ee)"};'
        f'border-radius:10px;transition:width 1s cubic-bezier(0.4, 0, 0.2, 1)"></div></div></div>'
    )

def _badge(score: float) -> str:
    grad = _sc(score, for_gradient=True)
    return (
        f'<span style="display:inline-block;padding:6px 18px;border-radius:24px;'
        f'font-weight:800;font-size:1rem;color:#fff;background:{grad};'
        f'box-shadow:0 4px 10px rgba(0,0,0,0.1)">{score:.0f}</span>'
    )


def _loading_cta_html() -> str:
    return (
        "<div class='loading-cta'><span class='loading-cta-spinner'></span>"
        "<span>Analyzing...</span></div>"
    )


def _submit_progress_hint_html() -> str:
    return "<div class='submit-progress-hint'>Processing resumes... Please wait.</div>"


def _extract_candidate_name(contact_block: str, filename: str) -> str:
    """Try to extract a human name from the contact block of a resume.
    Falls back to a cleaned-up version of the filename."""
    # Try first non-empty line of contact block
    if contact_block:
        for line in contact_block.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            # Skip lines that look like emails, phones, URLs, or addresses
            if re.search(r'@|(\d[\s.\-]?){7,}|https?://|www\.|^\d{5}', stripped):
                continue
            # Skip lines that are too long (likely a summary sentence)
            if len(stripped) > 50:
                continue
            # Skip lines with too many words (likely not a name)
            words = stripped.split()
            if 1 <= len(words) <= 4:
                # Clean up any trailing punctuation or special chars
                name = re.sub(r'[|:;,]+$', '', stripped).strip()
                if name:
                    return name
    # Fallback: clean up filename
    name = re.sub(r'\.(pdf|docx?)$', '', filename, flags=re.IGNORECASE)
    name = re.sub(r'[_\-]+', ' ', name)
    name = re.sub(r'\s*(resume|cv|curriculum\s*vitae)\s*', ' ', name, flags=re.IGNORECASE)
    name = re.sub(r'\d{4}', '', name)  # remove years
    return name.strip().title() or filename

def _candidate_name_html(display_name: str) -> str:
    return f"<div class='res-name'>{html.escape(display_name)}</div>"


_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

/* Global Design System */
.stApp {
    background: linear-gradient(180deg, #f5f2eb 0%, #f9fafc 100%) !important;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
}

.main .block-container {
    max-width: 1200px;
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
}

[data-testid="stHorizontalBlock"]:has(.upload-card) {
    margin-top: 24px;
    max-width: 1200px;
    margin-left: auto;
    margin-right: auto;
    display: grid !important;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 32px !important;
    align-items: stretch !important;
}

[data-testid="stHorizontalBlock"]:has(.upload-card) > [data-testid="stColumn"] {
    width: 100% !important;
    max-width: none !important;
    min-width: 0 !important;
    display: flex;
    flex-direction: column;
}
[data-testid="stColumn"]:has(.upload-card) > div {
    flex-grow: 1;
}

/* Top Enterprise Header */
.enterprise-header {
    background: #0e1a2b;
    height: 90px;
    margin: -4rem -4rem 3rem -4rem;
    padding: 0 4rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    border-bottom: 2px solid rgba(220,38,38,0.8);
}
.header-logo {
    color: white;
    font-size: 1.6rem;
    font-weight: 900;
    letter-spacing: 0.5px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.header-logo span {
    color: #DC2626;
}
.header-actions {
    display: flex;
    align-items: center;
}
.how-it-works-link {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 10px 24px;
    border-radius: 0px;
    border: none;
    color: #ffffff !important;
    background: #FE083D;
    font-size: 1.05rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    text-decoration: none !important;
    box-shadow: none;
    transition: background 0.2s ease-in-out;
}
.how-it-works-link:hover {
    background: #D90830 !important;
    color: #ffffff !important;
    text-decoration: none !important;
}

/* Hero Section Typography */
.hero-section {
    text-align: center;
    margin-bottom: 1rem;
    animation: fadeInDown 0.8s ease-out;
}
.hero-title {
    color: #0e1a2b !important;
    font-size: 52px !important;
    font-weight: 900 !important;
    letter-spacing: -1.5px !important;
    line-height: 1.1 !important;
    margin: 0 0 0.2rem 0 !important;
}
.hero-subtitle {
    color: #DC2626 !important;
    font-size: 46px !important;
    font-weight: 800 !important;
    letter-spacing: -1px !important;
    margin: 0 0 0.8rem 0 !important;
}
.hero-text {
    color: #6B7280;
    font-size: 1.25rem;
    font-weight: 500;
    max-width: none;
    margin: 0 auto;
    text-align: center;
    white-space: nowrap;
}

/* Card Redesign (JD + Resume) */
[data-testid="stColumn"]:has(.upload-card) {
    background: #FFFFFF !important;
    border-radius: 16px !important;
    padding: 24px !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.06) !important;
    transition: transform 0.2s ease-in-out, box-shadow 0.2s ease-in-out !important;
    border: 1px solid rgba(0, 0, 0, 0.03) !important;
    height: 100% !important;
}
[data-testid="stColumn"]:has(.upload-card):hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 16px 34px rgba(0,0,0,0.10) !important;
}
[data-testid="stColumn"]:has(.upload-card) h4 {
    color: #0e1a2b !important;
    font-weight: 600 !important;
    font-size: 1.32rem !important;
    border-bottom: 1px solid #EEF2F7 !important;
    padding-bottom: 1rem !important;
    margin-top: 0 !important;
    margin-bottom: 1.25rem !important;
}

/* Analyze Button Redesign */
div.stButton > button[kind="primary"] {
    background: #0e1a2b !important;
    color: white !important;
    border: 2px solid transparent !important;
    padding: 14px 48px !important;
    min-height: 52px !important;
    border-radius: 50px !important;
    text-transform: uppercase !important;
    font-weight: 600 !important;
    letter-spacing: 1.1px !important;
    font-size: 0.95rem !important;
    box-shadow: 0 12px 28px rgba(14,26,43,0.20) !important;
    transition: all 0.2s ease-in-out !important;
    width: 100% !important;
    max-width: 420px !important;
    margin: 0 auto !important;
    display: block !important;
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-3px) !important;
    background: #111f33 !important;
    box-shadow: 0 16px 34px rgba(14,26,43,0.26) !important;
    border-color: rgba(220,38,38,0.35) !important;
    color: #fff !important;
}
div.stButton > button[kind="primary"]:disabled {
    background: #2b3443 !important;
    box-shadow: 0 8px 18px rgba(14,26,43,0.14) !important;
    cursor: not-allowed !important;
    transform: none !important;
    border-color: transparent !important;
    opacity: 0.92;
}

.loading-cta {
    width: 100%;
    max-width: 420px;
    margin: 0 auto;
    min-height: 52px;
    border-radius: 50px;
    background: #2b3443;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 1.1px;
    box-shadow: 0 8px 18px rgba(14,26,43,0.14);
    pointer-events: none;
}

.loading-cta-spinner {
    width: 15px;
    height: 15px;
    border: 2px solid rgba(255, 255, 255, 0.35);
    border-top-color: #FFFFFF;
    border-radius: 50%;
    animation: spinCta 0.8s linear infinite;
}

@keyframes spinCta {
    to { transform: rotate(360deg); }
}

/* Results Table Container */
[data-testid="stVerticalBlock"]:has(> .element-container .results-container) {
    background: white !important;
    border-radius: 16px !important;
    padding: 24px !important;
    box-shadow: 0 10px 25px rgba(0,0,0,0.05) !important;
    margin-top: 2rem !important;
    border: none !important;
    animation: fadeIn 0.6s ease-out !important;
}
[data-testid="stVerticalBlock"]:has(> .element-container .results-container) h4 {
    color: #0e1a2b !important;
    font-weight: 600 !important;
    font-size: 1.32rem !important;
    margin-top: 0 !important;
    margin-bottom: 1rem !important;
}
.result-header {
    display: grid;
    grid-template-columns: 0.6fr 2.4fr 1.2fr 1.6fr 1.8fr 1.8fr 1fr;
    padding: 1rem 1.5rem;
    font-weight: 800;
    text-transform: uppercase;
    color: #6B7280;
    font-size: 0.85rem;
    letter-spacing: 0.5px;
    border-bottom: 2px solid #E5E7EB;
    margin-bottom: 0.5rem;
}
.result-row {
    display: grid;
    grid-template-columns: 0.6fr 2.4fr 1.2fr 1.6fr 1.8fr 1.8fr 1fr;
    padding: 1.2rem 1.5rem;
    align-items: center;
    border-radius: 12px;
    transition: background 0.2s ease, transform 0.2s ease;
    border-bottom: 1px solid #F3F4F6;
}
.result-row:hover {
    background: #f8fafc;
    transform: scale(1.005);
}

/* Row elements */
.res-rank { font-weight: 800; color: #9CA3AF; font-size: 1.1rem; }
.res-name { font-weight: 700; color: #0e1a2b; font-size: 1.05rem; }
.res-strength { font-size: 0.85rem; color: #059669; font-weight: 500;}
.res-weakness { font-size: 0.85rem; color: #DC2626; font-weight: 500;}

/* Candidate Detail Modal */
div[data-testid="stModal"] > div:first-child[data-testid="stModalOverlay"] {
    backdrop-filter: blur(6px) !important;
    background-color: rgba(0, 0, 0, 0.4) !important;
}

div[data-testid="stDialog"] > div {
    border-radius: 24px !important;
    box-shadow: 0 25px 50px -12px rgba(0,0,0,0.25) !important;
    padding: 2rem !important;
    background: #ffffff !important;
}
div[data-testid="stDialog"] h2 {
    font-weight: 900 !important;
    color: #0e1a2b !important;
    font-size: 2rem !important;
    text-align: center;
    margin-bottom: 0 !important;
    padding-bottom: 0 !important;
}
.modal-score {
    display: flex;
    justify-content: center;
    align-items: center;
    margin: 2rem 0;
}
.modal-section {
    background: #f9fafc;
    border-radius: 16px;
    padding: 1.5rem;
    border: 1px solid #e5e7eb;
    height: 100%;
    box-sizing: border-box;
}
/* Make dialog columns stretch to equal height */
div[role="dialog"] [data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}
div[role="dialog"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
}
div[role="dialog"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
    flex: 1 !important;
    display: flex !important;
    flex-direction: column !important;
}
div[role="dialog"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > .element-container {
    flex: 1 !important;
}
div[role="dialog"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > .element-container .modal-section {
    height: 100% !important;
}
.modal-section h5 {
    font-weight: 800;
    color: #0e1a2b;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-20px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

/* Inputs */
div[data-testid="stTextArea"] textarea {
    border: 1.5px solid #D9E0EA !important;
    border-radius: 12px !important;
    min-height: 150px !important;
    transition: border-color 0.2s ease-in-out, box-shadow 0.2s ease-in-out !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #1D4ED8 !important;
    box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.12) !important;
}

/* Upload drop zones */
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed #E3E6EB !important;
    border-radius: 12px !important;
    min-height: 150px !important;
    padding: 18px !important;
    background: #FFFFFF !important;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: background-color 0.2s ease-in-out, border-color 0.2s ease-in-out, transform 0.2s ease-in-out !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
    background: #F8FAFC !important;
    border-color: #CBD5E1 !important;
    transform: translateY(-1px);
}

/* File chips/list style */
div[data-testid="stFileUploaderFile"] {
    border: 1px solid #E5E7EB !important;
    border-radius: 999px !important;
    background: #F9FAFB !important;
    padding: 2px 10px !important;
}

/* Submit section spacing */
[data-testid="stHorizontalBlock"]:has(.submit-btn-marker) {
    margin-top: 16px !important;
    margin-bottom: 24px !important;
}

/* Responsive stack */
@media (max-width: 1024px) {
    .hero-text {
        white-space: normal;
    }
    [data-testid="stHorizontalBlock"]:has(.upload-card) {
        margin-top: 40px !important;
    }
    [data-testid="stHorizontalBlock"]:has(.upload-card) {
        grid-template-columns: 1fr;
        gap: 24px !important;
    }
}

.submit-progress-hint {
    text-align: center;
    color: #6B7280;
    margin-top: 8px;
}
</style>
"""

_HEADER_HTML = """
<div class="enterprise-header">
    <div class="header-logo">
        <svg width="150" height="47" viewBox="0 0 150 47" fill="none" xmlns="http://www.w3.org/2000/svg">
<g clip-path="url(#clip0_5570_19141)">
<path d="M4.00159 2.83105H0.264783C0.118548 2.83105 0 2.94371 0 3.08268V29.2769C0 29.4159 0.118548 29.5285 0.264783 29.5285H4.00159C4.14782 29.5285 4.26637 29.4159 4.26637 29.2769V3.08268C4.26637 2.94371 4.14782 2.83105 4.00159 2.83105Z" fill="white"></path>
<path d="M21.7164 12.7089C21.075 12.1407 20.3116 11.7114 19.4788 11.4507C18.6283 11.1835 17.738 11.0483 16.8421 11.0502C15.4807 11.0251 14.1355 11.3352 12.9375 11.9504C12.1497 12.3512 11.4715 12.9216 10.9572 13.6161V11.7449C10.9572 11.6781 10.9293 11.6141 10.8797 11.567C10.83 11.5198 10.7627 11.4933 10.6925 11.4933H7.18686C7.15226 11.4932 7.11801 11.4998 7.08609 11.5125C7.05418 11.5252 7.02523 11.5437 7.00094 11.5672C6.97665 11.5906 6.9575 11.6183 6.9446 11.6489C6.9317 11.6794 6.92531 11.712 6.92581 11.7449V29.2809C6.92531 29.3138 6.9317 29.3465 6.9446 29.377C6.9575 29.4075 6.97665 29.4353 7.00094 29.4587C7.02523 29.4821 7.05418 29.5007 7.08609 29.5134C7.11801 29.526 7.15226 29.5326 7.18686 29.5326H10.6925C10.7627 29.5326 10.83 29.5061 10.8797 29.4589C10.9293 29.4117 10.9572 29.3477 10.9572 29.2809V20.2542C10.9378 19.3913 11.0637 18.5311 11.3302 17.706C11.5394 17.0623 11.8917 16.4689 12.3632 15.9659C12.7841 15.5251 13.3096 15.1862 13.896 14.9771C14.9945 14.5847 16.1994 14.5523 17.3195 14.8849C17.7852 15.0298 18.2109 15.272 18.5651 15.5937C18.9519 15.9675 19.2495 16.4159 19.4378 16.9086C19.6741 17.5517 19.7865 18.23 19.7697 18.911V29.2809C19.7697 29.3477 19.7976 29.4117 19.8472 29.4589C19.8969 29.5061 19.9642 29.5326 20.0345 29.5326H23.5363C23.6066 29.5326 23.6739 29.5061 23.7236 29.4589C23.7732 29.4117 23.8011 29.3477 23.8011 29.2809V17.9966C23.8241 16.9359 23.6329 15.8808 23.238 14.8885C22.9035 14.0655 22.3842 13.3217 21.7164 12.7089Z" fill="white"></path>
<path d="M37.2222 13.1798C37.714 12.677 38.2451 12.2102 38.8109 11.7835C38.9825 11.663 38.7475 11.4929 38.6021 11.4929H32.0571V7.71133C32.0535 7.17123 32.0859 6.63145 32.154 6.09524C32.199 5.69298 32.3324 5.30419 32.5456 4.95405C32.7383 4.65023 33.0176 4.40448 33.3512 4.24523C33.805 4.05956 34.297 3.97355 34.7907 3.9936C35.1154 3.99251 35.4396 4.01621 35.7603 4.06448C36.0751 4.11858 36.3836 4.20167 36.6815 4.31257C36.7192 4.32596 36.7596 4.331 36.7997 4.32732C36.8397 4.32363 36.8784 4.31132 36.9127 4.2913C36.9473 4.27193 36.9768 4.24522 36.9988 4.21326C37.0208 4.18129 37.0347 4.14493 37.0395 4.10701L37.4124 1.14771C37.4217 1.08744 37.4069 1.02607 37.371 0.975596C37.3352 0.925124 37.2808 0.889187 37.2185 0.874818C36.7504 0.75313 36.2706 0.675963 35.7864 0.644454C35.3464 0.619645 34.9287 0.605469 34.5446 0.605469C32.1578 0.605469 30.4423 1.21859 29.4503 2.42358C28.4583 3.62856 27.9585 5.42541 27.9585 7.81411V11.4929H24.2814C24.2112 11.4929 24.1438 11.5194 24.0942 11.5666C24.0445 11.6137 24.0166 11.6778 24.0166 11.7445V14.6294C24.0166 14.6961 24.0445 14.7601 24.0942 14.8073C24.1438 14.8545 24.2112 14.881 24.2814 14.881H27.9884V29.2806C27.9879 29.3134 27.9943 29.3461 28.0071 29.3766C28.02 29.4071 28.0392 29.4349 28.0635 29.4583C28.0878 29.4817 28.1167 29.5003 28.1486 29.513C28.1806 29.5257 28.2148 29.5322 28.2494 29.5322H31.755C31.8252 29.5322 31.8926 29.5057 31.9422 29.4585C31.9919 29.4113 32.0198 29.3473 32.0198 29.2806V14.881H35.6708C35.8461 14.881 35.9356 14.881 36.0438 14.7215C36.3989 14.1825 36.7926 13.6674 37.2222 13.1798Z" fill="white"></path>
<path d="M75.4934 17.3295C74.9394 16.73 74.273 16.2336 73.528 15.8658C73.0364 15.6263 72.5134 15.4499 71.9729 15.3413C73.012 14.9185 73.9403 14.2832 74.6916 13.4806C75.6452 12.4094 76.1416 11.0374 76.0826 9.63532C76.1066 8.59463 75.8781 7.56266 75.4151 6.61931C74.9877 5.78438 74.3606 5.05613 73.584 4.49287C72.7611 3.91966 71.8327 3.49775 70.8466 3.2489C69.7439 2.96656 68.6061 2.82708 67.4641 2.83425H57.8685C57.8339 2.83424 57.7996 2.84078 57.7677 2.85346C57.7358 2.86615 57.7069 2.88474 57.6826 2.90816C57.6583 2.93157 57.6391 2.95934 57.6262 2.98985C57.6133 3.02036 57.607 3.053 57.6074 3.08588V29.2801C57.607 29.313 57.6133 29.3456 57.6262 29.3761C57.6391 29.4066 57.6583 29.4344 57.6826 29.4578C57.7069 29.4812 57.7358 29.4998 57.7677 29.5125C57.7996 29.5252 57.8339 29.5317 57.8685 29.5317H67.3298C68.6355 29.5424 69.9362 29.3778 71.1934 29.0427C72.3276 28.7409 73.3969 28.2514 74.3522 27.5967C75.249 26.9736 75.987 26.167 76.5115 25.2363C77.0523 24.2338 77.3239 23.1198 77.3021 21.9935C77.3175 20.2832 76.6788 18.6258 75.5046 17.3295H75.4934ZM71.1934 11.737C70.9499 12.1873 70.5971 12.576 70.1642 12.8711C69.7019 13.1828 69.1779 13.4022 68.6239 13.5161C67.9907 13.6479 67.3441 13.7132 66.6959 13.711H61.8701V6.44566H67.4828C68.9036 6.44566 69.9478 6.80006 70.593 7.50888C71.2434 8.20691 71.5958 9.11067 71.5813 10.0429C71.599 10.6292 71.4658 11.2107 71.1934 11.737ZM61.8701 17.3224H67.1322C68.8813 17.3224 70.2798 17.6981 71.2941 18.4352C72.3085 19.1724 72.7859 20.2463 72.7859 21.7348C72.8276 22.4827 72.6272 23.2248 72.2116 23.8612C71.8374 24.3816 71.3472 24.8172 70.7758 25.1371C70.2092 25.4549 69.586 25.6711 68.9372 25.775C68.3288 25.877 67.7126 25.9315 67.0949 25.938H61.8701V17.3224Z" fill="white"></path>
<path d="M95.1427 14.087C94.3663 13.1637 93.386 12.4136 92.2711 11.8897C90.9377 11.2964 89.4764 11.0087 88.0047 11.0498C86.6614 11.0332 85.3283 11.2743 84.0852 11.7586C82.9207 12.2194 81.8655 12.8979 80.9824 13.7539C80.1044 14.621 79.4117 15.6416 78.9424 16.7593C78.44 17.9476 78.1867 19.2177 78.1966 20.4983C78.187 21.7707 78.4169 23.0346 78.8753 24.2302C79.3049 25.3465 79.9655 26.3696 80.8183 27.2391C81.6887 28.1123 82.7436 28.8007 83.9137 29.2592C85.2046 29.749 86.5851 29.99 87.9749 29.968C91.5476 29.968 94.367 28.7276 96.3585 26.2822C96.3803 26.2567 96.3963 26.2271 96.4053 26.1953C96.4143 26.1636 96.4161 26.1304 96.4107 26.0979C96.407 26.065 96.3962 26.0332 96.3789 26.0045C96.3615 25.9758 96.3381 25.9509 96.31 25.9313L93.6622 24.0069C93.635 23.9861 93.6038 23.9706 93.5704 23.9614C93.5369 23.9521 93.5018 23.9492 93.4672 23.9528C93.4325 23.9564 93.399 23.9665 93.3684 23.9825C93.3379 23.9984 93.311 24.02 93.2892 24.0459C92.6831 24.7724 91.9548 25.3987 91.1337 25.8994C90.3204 26.3665 89.3835 26.6026 88.4336 26.5799C87.6723 26.5803 86.9161 26.4605 86.196 26.2255C85.5054 26.0039 84.8615 25.6679 84.2941 25.2331C83.7512 24.8109 83.3035 24.2889 82.9776 23.6986C82.6831 23.1657 82.5163 22.5775 82.489 21.9761H96.9999C97.0692 21.9761 97.1356 21.95 97.1845 21.9035C97.2335 21.8569 97.261 21.7938 97.261 21.728V20.5479C97.2616 19.3928 97.0947 18.2432 96.765 17.1314C96.4425 16.0242 95.891 14.9893 95.1427 14.087ZM87.9264 14.2146C88.682 14.1952 89.4344 14.3156 90.1417 14.569C90.735 14.7978 91.2684 15.1474 91.7043 15.5933C92.1235 16.0332 92.4422 16.5509 92.6403 17.1137C92.8333 17.665 92.9487 18.2382 92.9834 18.8184H82.4779C82.5147 18.3197 82.6409 17.8307 82.8508 17.3724C83.1164 16.7879 83.4889 16.2527 83.951 15.7917C84.4453 15.3075 85.0327 14.9177 85.6814 14.6434C86.3889 14.3498 87.1544 14.2036 87.9264 14.2146Z" fill="white"></path>
<path d="M114.629 26.0971V17.1447C114.63 16.3579 114.472 15.5781 114.163 14.8482C113.839 14.1004 113.343 13.4308 112.712 12.8883C111.988 12.2832 111.141 11.825 110.225 11.5416C109.071 11.1925 107.866 11.0261 106.656 11.0489C105.298 11.0541 103.952 11.2769 102.673 11.7081C101.372 12.1389 100.178 12.8179 99.1633 13.7035C99.1385 13.7266 99.1187 13.7541 99.1053 13.7845C99.0918 13.815 99.0849 13.8477 99.0849 13.8807C99.0849 13.9137 99.0918 13.9463 99.1053 13.9768C99.1187 14.0072 99.1385 14.0348 99.1633 14.0579L101.248 16.1453C101.292 16.1899 101.352 16.2172 101.416 16.2218C101.481 16.2264 101.544 16.208 101.595 16.1701C101.908 15.9504 102.233 15.7129 102.572 15.4613C102.907 15.2174 103.27 15.0094 103.653 14.8411C104.083 14.6534 104.53 14.5039 104.989 14.3945C105.547 14.269 106.119 14.2095 106.693 14.2173C107.328 14.2019 107.961 14.3017 108.558 14.5115C109.034 14.6909 109.467 14.9611 109.829 15.3054C110.153 15.6284 110.406 16.009 110.575 16.4253C110.739 16.8204 110.825 17.2409 110.829 17.6657V18.1548H108.524C107.184 18.1486 105.846 18.2553 104.526 18.4738C103.369 18.6541 102.25 19.0133 101.214 19.537C100.3 20.0003 99.5188 20.6696 98.9395 21.4862C98.4454 22.295 98.1598 23.2035 98.106 24.1373C98.0522 25.0711 98.2318 26.0038 98.63 26.859C98.9739 27.5319 99.4706 28.1238 100.084 28.5921C100.719 29.0652 101.443 29.4189 102.218 29.6341C103.042 29.8636 103.898 29.9758 104.757 29.9672C106.067 29.9947 107.367 29.7529 108.569 29.2584C109.548 28.8054 110.397 28.1327 111.041 27.2985C111.041 27.9683 111.093 28.6417 111.153 29.308C111.159 29.371 111.189 29.4296 111.238 29.4723C111.287 29.515 111.351 29.5386 111.418 29.5384H114.532C114.569 29.5389 114.605 29.5319 114.638 29.5178C114.672 29.5037 114.702 29.4829 114.726 29.4568C114.751 29.4308 114.77 29.3999 114.782 29.3663C114.793 29.3327 114.797 29.2971 114.793 29.2619C114.741 28.8012 114.703 28.3086 114.677 27.7947C114.651 27.2808 114.629 26.7102 114.629 26.0971ZM110.829 21.107V21.9647C110.825 22.5486 110.737 23.1294 110.568 23.6906C110.396 24.2589 110.107 24.789 109.717 25.25C109.3 25.7331 108.774 26.1207 108.177 26.3841C107.441 26.6914 106.643 26.8403 105.839 26.8201C104.876 26.8687 103.919 26.6521 103.083 26.1963C102.441 25.7958 102.132 25.1331 102.132 24.2223C102.12 23.9422 102.167 23.6626 102.271 23.4002C102.374 23.1378 102.533 22.8979 102.736 22.6948C103.2 22.2527 103.764 21.9159 104.384 21.7095C105.132 21.4605 105.908 21.2975 106.697 21.224C107.539 21.1433 108.386 21.1042 109.233 21.107H110.829Z" fill="white"></path>
<path d="M131.515 12.7079C130.875 12.1382 130.111 11.7088 129.278 11.4497C128.428 11.1825 127.539 11.0473 126.645 11.0493C125.283 11.0241 123.938 11.3343 122.74 11.9495C121.952 12.3512 121.273 12.9214 120.756 13.6152V11.7439C120.757 11.711 120.75 11.6784 120.737 11.6479C120.724 11.6174 120.705 11.5896 120.681 11.5662C120.657 11.5428 120.628 11.5242 120.596 11.5115C120.564 11.4988 120.53 11.4923 120.495 11.4923H116.989C116.919 11.4923 116.852 11.5188 116.802 11.566C116.753 11.6132 116.725 11.6772 116.725 11.7439V29.28C116.725 29.3467 116.753 29.4107 116.802 29.4579C116.852 29.5051 116.919 29.5316 116.989 29.5316H120.495C120.53 29.5316 120.564 29.5251 120.596 29.5124C120.628 29.4997 120.657 29.4811 120.681 29.4577C120.705 29.4343 120.724 29.4065 120.737 29.376C120.75 29.3455 120.757 29.3128 120.756 29.28V20.2532C120.737 19.3904 120.863 18.5301 121.129 17.705C121.34 17.062 121.692 16.4689 122.162 15.9649C122.584 15.524 123.111 15.1851 123.698 14.9761C124.797 14.5837 126.002 14.5513 127.122 14.8839C127.587 15.0289 128.011 15.2712 128.364 15.5928C128.752 15.9656 129.05 16.4143 129.237 16.9076C129.473 17.5507 129.585 18.229 129.568 18.91V29.28C129.568 29.3467 129.596 29.4107 129.646 29.4579C129.696 29.5051 129.763 29.5316 129.833 29.5316H133.339C133.409 29.5316 133.476 29.5051 133.526 29.4579C133.576 29.4107 133.604 29.3467 133.604 29.28V17.9956C133.627 16.9346 133.435 15.8791 133.037 14.8875C132.704 14.0638 132.184 13.3198 131.515 12.7079Z" fill="white"></path>
<path d="M149.565 22.0362C149.288 21.4502 148.879 20.9288 148.368 20.5087C147.836 20.0785 147.231 19.738 146.578 19.5022C145.872 19.2411 145.148 19.0268 144.411 18.8607L143.009 18.602C142.497 18.5105 141.997 18.3668 141.517 18.1732C141.087 18.0048 140.691 17.7648 140.35 17.4643C140.202 17.3261 140.087 17.1602 140.01 16.9772C139.934 16.7941 139.898 16.5979 139.906 16.4011C139.898 16.1444 139.968 15.8909 140.107 15.6705C140.245 15.45 140.448 15.2719 140.689 15.1571C141.31 14.8332 142.01 14.6718 142.718 14.6893C143.452 14.6662 144.178 14.8276 144.825 15.1571C145.386 15.4588 145.882 15.858 146.287 16.3338C146.308 16.3602 146.335 16.3824 146.365 16.399C146.395 16.4156 146.429 16.4264 146.463 16.4307C146.498 16.4349 146.533 16.4327 146.567 16.4239C146.601 16.4152 146.632 16.4002 146.66 16.3799L149.386 14.3739C149.438 14.3358 149.474 14.2809 149.486 14.2195C149.499 14.1581 149.487 14.0945 149.453 14.0408C148.789 12.9966 147.789 12.1838 146.6 11.7229C144.599 10.9437 142.382 10.819 140.298 11.3685C139.456 11.5892 138.661 11.9465 137.948 12.4247C137.256 12.8874 136.684 13.4933 136.274 14.1967C135.836 14.9666 135.617 15.8312 135.636 16.7059C135.612 17.4748 135.782 18.238 136.132 18.9316C136.449 19.5165 136.902 20.0254 137.456 20.4201C138.023 20.8181 138.653 21.1301 139.321 21.3451C140.003 21.5684 140.734 21.7704 141.499 21.9476C141.871 22.0185 142.33 22.1106 142.834 22.2205C143.311 22.325 143.778 22.4697 144.228 22.6529C144.635 22.8178 145.003 23.0588 145.31 23.3617C145.452 23.5023 145.562 23.6693 145.634 23.8523C145.705 24.0352 145.736 24.2301 145.724 24.4249C145.732 24.7245 145.633 25.0178 145.444 25.2578C145.237 25.5181 144.974 25.7333 144.672 25.8886C144.322 26.0704 143.945 26.1996 143.553 26.2714C143.129 26.3524 142.696 26.394 142.263 26.3954C141.4 26.4175 140.55 26.2021 139.813 25.7752C139.137 25.3706 138.512 24.8951 137.948 24.3576C137.9 24.316 137.836 24.293 137.771 24.293C137.706 24.293 137.643 24.316 137.594 24.3576L134.965 26.4238C134.937 26.4439 134.913 26.4691 134.896 26.498C134.879 26.5269 134.867 26.5589 134.863 26.5919C134.859 26.625 134.862 26.6585 134.872 26.6905C134.881 26.7225 134.898 26.7523 134.92 26.7782C135.717 27.8912 136.829 28.7672 138.127 29.3051C139.447 29.7748 140.85 29.9998 142.259 29.9678C143.19 29.968 144.117 29.867 145.023 29.6666C145.907 29.4787 146.748 29.1413 147.507 28.6707C148.238 28.2032 148.851 27.587 149.3 26.8668C149.783 26.0561 150.024 25.1361 149.998 24.2052C150.017 23.4612 149.87 22.7218 149.565 22.0362Z" fill="white"></path>
<path d="M36.8416 22.897C37.0542 22.7836 38.1804 22.0961 39.2694 21.5149C39.4077 21.4509 39.5593 21.4174 39.7131 21.4169C39.8668 21.4163 40.0188 21.4488 40.1575 21.5118C40.2962 21.5748 40.4182 21.6668 40.5143 21.7808C40.6104 21.8949 40.6782 22.0281 40.7127 22.1705C42.1298 26.2072 46.7952 26.5403 49.2902 24.2969L48.0558 23.5881C47.254 23.138 47.2651 22.4257 48.0856 22.0039L54.0899 18.9064C54.9066 18.4847 55.5816 18.8603 55.5816 19.7464V26.1966C55.5816 27.0826 54.9327 27.437 54.1272 26.9904L52.8368 26.2568C50.0659 30.7436 40.9029 31.8813 36.4836 24.7293C36.5097 24.7364 35.5885 23.5669 36.8416 22.897Z" fill="#EA1B3D"></path>
<path d="M40.0012 19.5726C40.1792 18.3607 40.7894 17.2436 41.73 16.4078C42.6705 15.572 43.8844 15.0683 45.1687 14.9808C46.4531 14.8932 47.7301 15.2272 48.7865 15.9268C49.8429 16.6265 50.6147 17.6495 50.9729 18.8248C50.984 18.8597 51.0027 18.8918 51.0277 18.9193C51.0528 18.9468 51.0837 18.969 51.1183 18.9843C51.1525 18.9985 51.1893 19.0057 51.2265 19.0056C51.2654 19.0063 51.3038 18.9977 51.3384 18.9808L54.6948 17.4533C54.7538 17.4263 54.8002 17.3795 54.825 17.3219C54.8498 17.2643 54.8512 17.2 54.829 17.1414C54.008 14.9463 52.3545 13.1213 50.1921 12.0238C48.0297 10.9263 45.5142 10.6352 43.1378 11.2075C40.7615 11.7799 38.6955 13.1744 37.3441 15.1182C35.9928 17.062 35.4535 19.415 35.8318 21.7168C35.8383 21.7577 35.8554 21.7965 35.8815 21.8296C35.9076 21.8628 35.9419 21.8893 35.9814 21.9068C36.0209 21.9243 36.0643 21.9323 36.1078 21.9301C36.1513 21.9279 36.1935 21.9155 36.2308 21.894L39.8744 19.7676C39.91 19.7467 39.9401 19.7182 39.9621 19.6844C39.9841 19.6506 39.9975 19.6123 40.0012 19.5726Z" fill="white"></path>
</g>
<g clip-path="url(#clip1_5570_19141)">
<path d="M74.1334 46.7482C73.7069 46.9153 73.2479 46.9938 72.7869 46.9786C71.3436 46.9786 70.262 46.1137 70.262 44.5223C70.2416 44.1838 70.2965 43.845 70.4231 43.528C70.5497 43.211 70.7451 42.9229 70.9967 42.6824C71.2483 42.442 71.5504 42.2546 71.8833 42.1326C72.2161 42.0105 72.5724 41.9564 72.9287 41.9739C73.3449 41.9558 73.7599 42.0298 74.1408 42.1901L73.9842 42.7005C73.66 42.5607 73.307 42.4917 72.9511 42.4985C71.7538 42.4985 70.9594 43.2251 70.9594 44.5011C70.9594 45.6884 71.6792 46.454 72.9212 46.454C73.2913 46.4583 73.6584 46.3895 73.9991 46.252L74.1334 46.7482Z" fill="white"></path>
<path d="M77.2363 42.1156C77.6537 42.0459 78.0769 42.0127 78.5007 42.0164C79.0332 41.9617 79.5674 42.1038 79.9925 42.4133C80.1246 42.5309 80.2285 42.6739 80.2974 42.8329C80.3662 42.9919 80.3984 43.1631 80.3916 43.3349C80.3953 43.6126 80.3032 43.8838 80.1295 44.1072C79.9557 44.3305 79.7098 44.4937 79.4294 44.5719V44.5931C79.6334 44.6803 79.8097 44.8168 79.9406 44.9892C80.0715 45.1615 80.1525 45.3635 80.1753 45.5749C80.2662 46.0292 80.3984 46.4751 80.5706 46.9076H79.8844C79.7329 46.5323 79.6193 46.1443 79.545 45.7486C79.3921 45.0787 79.1198 44.8235 78.5193 44.8022H77.9002V46.9076H77.2363V42.1156ZM77.8965 44.3273H78.5678C79.2765 44.3273 79.7203 43.9729 79.7203 43.4058C79.7203 42.7784 79.2429 42.5055 78.5454 42.4984C78.3275 42.4925 78.1096 42.5116 77.8965 42.5551V44.3273Z" fill="white"></path>
<path d="M86.2248 44.6311H84.248V46.3785H86.4597V46.9066H83.5879V42.0508H86.3478V42.5754H84.248V44.1101H86.2248V44.6311Z" fill="white"></path>
<path d="M90.4154 45.3877L89.8858 46.9154H89.207L90.9451 42.0596H91.7395L93.4849 46.9154H92.78L92.2281 45.3877H90.4154ZM92.0938 44.8986L91.5903 43.4986C91.4784 43.1831 91.4038 42.896 91.3255 42.6125C91.2509 42.9031 91.1688 43.1973 91.0681 43.4915L90.5684 44.9092L92.0938 44.8986Z" fill="white"></path>
<path d="M96.8894 42.5824H95.3379V42.0508H99.1197V42.5824H97.557V46.9066H96.8894V42.5824Z" fill="white"></path>
<path d="M102.633 42.0518V46.9076H101.962V42.0518H102.633Z" fill="white"></path>
<path d="M106.049 46.9076V42.0518H106.769L108.406 44.508C108.746 45.0149 109.053 45.5417 109.323 46.0853C109.264 45.4366 109.245 44.8483 109.245 44.0898V42.0588H109.868V46.9146H109.2L107.578 44.4513C107.226 43.9286 106.907 43.3866 106.623 42.828H106.601C106.638 43.4412 106.653 44.026 106.653 44.8305V46.9076H106.049Z" fill="white"></path>
<path d="M117.2 46.6912C116.696 46.8616 116.165 46.9514 115.63 46.9571C115.282 46.9875 114.931 46.9454 114.602 46.8335C114.273 46.7217 113.974 46.5428 113.725 46.3096C113.476 46.0763 113.284 45.7941 113.162 45.4829C113.041 45.1717 112.992 44.8389 113.019 44.5079C113.019 43.0583 114.071 42.002 115.783 42.002C116.22 41.991 116.654 42.0671 117.058 42.2253L116.898 42.7357C116.545 42.5902 116.164 42.5188 115.779 42.5266C115.504 42.5063 115.227 42.5429 114.969 42.634C114.71 42.725 114.475 42.8682 114.28 43.0538C114.085 43.2395 113.935 43.463 113.839 43.7092C113.744 43.9553 113.706 44.2181 113.728 44.4795C113.728 45.7094 114.507 46.4396 115.697 46.4396C115.997 46.4541 116.297 46.4094 116.577 46.3084V44.8623H115.537V44.3555H117.223L117.2 46.6912Z" fill="white"></path>
<path d="M125.196 46.9076L123.891 42.0518H124.588L125.196 44.508C125.349 45.1141 125.483 45.7166 125.569 46.188C125.651 45.7025 125.811 45.1247 125.987 44.5009L126.665 42.0518H127.355L127.978 44.5151C128.124 45.0928 128.258 45.667 128.351 46.181C128.456 45.6458 128.601 45.1176 128.758 44.5009L129.433 42.0518H130.108L128.661 46.9076H127.993L127.348 44.3769C127.207 43.8549 127.096 43.326 127.016 42.7925C126.914 43.3269 126.782 43.8557 126.621 44.3769L125.893 46.9076H125.196Z" fill="#EA1B3D"></path>
<path d="M137.414 44.4309C137.414 46.1003 136.347 46.9864 135.042 46.9864C133.736 46.9864 132.748 45.9939 132.748 44.523C132.748 42.9812 133.755 41.9746 135.12 41.9746C136.485 41.9746 137.414 42.9883 137.414 44.4309ZM133.449 44.5088C133.449 45.5474 134.042 46.476 135.079 46.476C136.116 46.476 136.716 45.5615 136.716 44.4592C136.716 43.4916 136.187 42.485 135.09 42.485C133.994 42.485 133.449 43.442 133.449 44.5088Z" fill="#EA1B3D"></path>
<path d="M141.381 46.9066L140.083 42.0508H140.78L141.388 44.507C141.538 45.1131 141.676 45.7157 141.761 46.1871C141.847 45.7015 142.004 45.1238 142.179 44.4999L142.862 42.0508H143.552L144.174 44.5141C144.316 45.0919 144.454 45.6661 144.529 46.18C144.637 45.6448 144.779 45.1167 144.939 44.4999L145.614 42.0508H146.289L144.842 46.9066H144.152L143.507 44.3759C143.365 43.8539 143.253 43.3251 143.171 42.7916C143.072 43.3262 142.941 43.8552 142.78 44.3759L142.052 46.9066H141.381Z" fill="#EA1B3D"></path>
<path d="M149.082 46.5389C149.078 46.4812 149.087 46.4234 149.108 46.3691C149.129 46.3148 149.162 46.2651 149.203 46.2232C149.245 46.1813 149.296 46.1481 149.352 46.1256C149.408 46.1031 149.469 46.0918 149.529 46.0924C149.654 46.0924 149.774 46.1394 149.862 46.2232C149.95 46.3069 149.999 46.4205 149.999 46.5389C149.999 46.6574 149.95 46.771 149.862 46.8547C149.774 46.9385 149.654 46.9855 149.529 46.9855C149.469 46.9861 149.408 46.9748 149.352 46.9523C149.296 46.9298 149.245 46.8965 149.203 46.8547C149.162 46.8128 149.129 46.7631 149.108 46.7088C149.087 46.6545 149.078 46.5967 149.082 46.5389ZM149.272 45.5111L149.164 42.0518H149.91L149.805 45.5111H149.272Z" fill="#EA1B3D"></path>
</g>
<defs>
<clipPath id="clip0_5570_19141">
<rect width="150" height="29.3651" fill="white" transform="translate(0 0.605469)"></rect>
</clipPath>
<clipPath id="clip1_5570_19141">
<rect width="79.7417" height="5.01505" fill="white" transform="translate(70.2578 41.9707)"></rect>
</clipPath>
</defs>
</svg>
    </div>
    <div class="header-actions">__HOW_IT_WORKS_BUTTON__</div>
</div>
"""

_HERO_HTML = """
<div class="hero-section">
    <h1 class="hero-title">ATS Scanner</h1>
    <h2 class="hero-subtitle">Analyze. Rank. Hire Better.</h2>
    <p class="hero-text">Match resumes against job descriptions with intelligent scoring, automated insights, and precise ranking.</p>
</div>
"""

@st.dialog("How ATS scoring works")
def _show_how_it_works() -> None:
    st.markdown("""
    <div style="font-size:1.02rem; color:#374151; line-height:1.7">
        We score each resume on four simple parts. Think of it like a balanced report card:
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:1rem; background:#F9FAFB; border:1px solid #E5E7EB; border-radius:14px; padding:1rem 1.1rem">
        <div style="font-weight:800; color:#111827">1) Skills match <span style="color:#DC2626">(35%)</span></div>
        <div style="color:#4B5563; margin-top:0.25rem">How many required skills from the job are clearly present in the resume.</div>
    </div>
    <div style="margin-top:0.7rem; background:#F9FAFB; border:1px solid #E5E7EB; border-radius:14px; padding:1rem 1.1rem">
        <div style="font-weight:800; color:#111827">2) Meaning match <span style="color:#DC2626">(25%)</span></div>
        <div style="color:#4B5563; margin-top:0.25rem">How closely the resume content matches the intent of the job description.</div>
    </div>
    <div style="margin-top:0.7rem; background:#F9FAFB; border:1px solid #E5E7EB; border-radius:14px; padding:1rem 1.1rem">
        <div style="font-weight:800; color:#111827">3) Keyword match <span style="color:#DC2626">(20%)</span></div>
        <div style="color:#4B5563; margin-top:0.25rem">How many important job keywords are found in the resume.</div>
    </div>
    <div style="margin-top:0.7rem; background:#F9FAFB; border:1px solid #E5E7EB; border-radius:14px; padding:1rem 1.1rem">
        <div style="font-weight:800; color:#111827">4) Experience fit <span style="color:#DC2626">(20%)</span></div>
        <div style="color:#4B5563; margin-top:0.25rem">How close the candidate's years of experience are to the role requirement.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:1rem; background:#FEF2F2; border:1px solid #FECACA; border-radius:14px; padding:1rem 1.1rem">
        <div style="font-weight:800; color:#991B1B">Important adjustment</div>
        <div style="color:#7F1D1D; margin-top:0.25rem">
            If key required skills are missing, the final score is reduced.
            If skills match is very high, a small boost is added.
        </div>
    </div>
    <div style="margin-top:0.9rem; color:#374151; font-size:0.98rem">
        Final score is shown out of 100.
    </div>
    """, unsafe_allow_html=True)


@st.dialog("Candidate Overview", width="large")
def _show_detail(row, kw_map, sk_map, qu_map):
    fname = row["filename"]
    score = row["ats_score"]
    kw = kw_map.get(fname)
    sk = sk_map.get(fname)
    qu = qu_map.get(fname)
    name_map = st.session_state.get("name_map", {})
    display_name = name_map.get(fname, fname)

    st.markdown(f"<div style='text-align:center;margin-bottom:0.5rem'><span style='font-size:1.2rem;font-weight:700;color:#0e1a2b'>{html.escape(display_name)}</span></div>", unsafe_allow_html=True)
    st.markdown(f'<div class="modal-score">{_ring(score, 180)}</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="large")
    
    with c_left:
        html_left = '<div class="modal-section">'
        html_left += "<h5>⚙️ Match Breakdown</h5>"
        html_left += _progress_bar_html("Skills Validation", sk["match_count"] / max(sk["match_count"] + sk["miss_count"], 1) * 100 if sk else 0)
        html_left += _progress_bar_html("Keyword Density", kw.match_pct if kw else 0)
        html_left += _progress_bar_html("Semantic Relevance", row["global_similarity"] * 100)
        html_left += '</div>'
        st.markdown(html_left, unsafe_allow_html=True)

    with c_right:
        strengths = []
        if kw and kw.match_pct >= 60: strengths.append("Strong keyword density and alignment")
        if sk and sk.get("match_count", 0) > 0: strengths.append(f"Validated {sk['match_count']} required skills")
        if row["global_similarity"] >= 0.7: strengths.append("High semantic relevance to the role")
        if not strengths: strengths.append("Candidate passed baseline checks")

        weaknesses = []
        if kw and kw.missing_count > 0: weaknesses.append(f"Missing {kw.missing_count} core keyword(s)")
        if sk and sk.get("miss_count", 0) > 0: weaknesses.append(f"Lacks {sk['miss_count']} requested skill(s)")
        if qu and qu.confidence == "low": weaknesses.append("Low confidence in document parsing format")
        if not weaknesses: weaknesses.append("No critical gaps detected")

        html_strengths = '<div class="modal-section" style="height:auto;margin-bottom:1rem">'
        html_strengths += "<h5>🟢 Key Strengths</h5>"
        for s in strengths:
            html_strengths += f"<div style='font-size:0.95rem;margin-bottom:6px;color:#374151'>✓ {s}</div>"
        html_strengths += '</div>'
        st.markdown(html_strengths, unsafe_allow_html=True)

        html_weaknesses = '<div class="modal-section" style="height:auto;background:#FEF2F2;border-color:#FEE2E2">'
        html_weaknesses += "<h5>🔴 Improvement Areas</h5>"
        for w in weaknesses:
            html_weaknesses += f"<div style='font-size:0.95rem;margin-bottom:6px;color:#991B1B'>✕ {w}</div>"
        html_weaknesses += '</div>'
        st.markdown(html_weaknesses, unsafe_allow_html=True)

    # Detailed Report - expandable section with all 4 scoring parameters
    structured_scores = st.session_state.get("structured_score_map", {})
    ss = structured_scores.get(fname, {})
    if ss:
        with st.expander("📊 Detailed Scoring Report", expanded=False):
            params = [
                ("Skills Match", ss.get("skills_score", 0), 35, "How many required skills from the job are clearly present in the resume."),
                ("Meaning Match", ss.get("semantic_score", 0), 25, "How closely the resume content matches the intent of the job description."),
                ("Keyword Match", ss.get("keyword_score", 0), 20, "How many important job keywords are found in the resume."),
                ("Experience Fit", ss.get("experience_score", 0), 20, "How close the candidate's years of experience are to the role requirement."),
            ]
            for label, val, weight, desc in params:
                pct = round(val * 100)
                col = _sc(pct)
                st.markdown(f'<div style="background:#F9FAFB;border:1px solid #E5E7EB;border-radius:12px;padding:1rem;margin-bottom:0.75rem"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px"><span style="font-weight:700;color:#0e1a2b;font-size:0.95rem">{label} <span style="font-weight:600;color:#6B7280;font-size:0.8rem">({weight}% weight)</span></span><span style="font-weight:800;color:{col};font-size:1rem">{pct}%</span></div><div style="background:#E5E7EB;border-radius:8px;height:8px;overflow:hidden"><div style="width:{pct}%;height:100%;background:{col};border-radius:8px;transition:width 1s ease"></div></div><div style="color:#6B7280;font-size:0.82rem;margin-top:4px">{desc}</div></div>', unsafe_allow_html=True)
            # Final score summary
            penalty = ss.get("penalty_applied", 0)
            base = round(ss.get("base_score", 0) * 100)
            penalty_html = f'<div style="color:#991B1B;font-size:0.85rem;margin-top:4px">⚠️ Penalty applied: -{round(penalty*100)}% (missing critical skills)</div>' if penalty > 0 else ''
            st.markdown(f'<div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:12px;padding:1rem;margin-top:0.5rem"><div style="display:flex;justify-content:space-between"><span style="font-weight:700;color:#065F46">Base Score</span><span style="font-weight:800;color:#065F46">{base}%</span></div>{penalty_html}<div style="color:#065F46;font-size:0.85rem;margin-top:4px">Final ATS Score: <strong>{score:.0f}</strong> / 100</div></div>', unsafe_allow_html=True)


def main() -> None:
    favicon = str(_FAVICON_PATH) if _FAVICON_PATH.exists() else "♦️"
    st.set_page_config(page_title="ATS Scanner Demo", layout="wide", page_icon=favicon)
    st.markdown(_CSS, unsafe_allow_html=True)

    # Use query-param based How it Works (part of header HTML, scrolls with page)
    qp = st.query_params
    if qp.get("how_it_works") == _HOW_IT_WORKS_QUERY_VALUE:
        qp.clear()
        _show_how_it_works()

    st.markdown(_render_header_html(), unsafe_allow_html=True)
    st.markdown(_HERO_HTML, unsafe_allow_html=True)

    col_jd, col_res = st.columns(2)

    with col_jd:
        st.markdown('<span class="upload-card" style="display:none"></span>', unsafe_allow_html=True)
        st.markdown("<h4>Job Description</h4>", unsafe_allow_html=True)
        jd_mode = st.radio("Input Method", ["Upload JD (PDF/DOCX)", "Paste Content"], horizontal=True, label_visibility="collapsed")
        jd_text_input = ""
        jd_upload = None
        if jd_mode == "Paste Content":
            jd_text_input = st.text_area("Paste the full job description here", height=150)
            st.caption("Paste full job description content.")
        else:
            jd_upload = st.file_uploader("Drop JD file here", type=["pdf", "docx"])
            st.caption("Supported formats: PDF, DOCX")

    with col_res:
        st.markdown('<span class="upload-card" style="display:none"></span>', unsafe_allow_html=True)
        st.markdown("<h4>Upload Candidate</h4>", unsafe_allow_html=True)
        st.markdown("<div style='min-height: 38px;'></div>", unsafe_allow_html=True)
        resume_uploads = st.file_uploader(
            "Drop multiple resumes here", type=["pdf", "docx"], accept_multiple_files=True,
        )
        st.caption("Supported formats: PDF, DOCX")
        if resume_uploads:
            st.markdown(f"<div style='margin-top:1rem;font-weight:600;color:#0e1a2b'>📁 {len(resume_uploads)} candidates ready</div>", unsafe_allow_html=True)

    jd_ready = bool(jd_text_input.strip()) if jd_mode == "Paste Content" else jd_upload is not None
    resumes_ready = bool(resume_uploads)

    cta_left, cta_mid, cta_right = st.columns([1, 1.3, 1])
    with cta_mid:
        st.markdown('<span class="submit-btn-marker" style="display:none"></span>', unsafe_allow_html=True)
        cta_slot = st.empty()
        progress_hint_slot = st.empty()
        run_clicked = cta_slot.button(
            "Analyze Candidate",
            type="primary",
            disabled=st.session_state.get("_is_analyzing", False) or not (jd_ready and resumes_ready),
            use_container_width=True,
        )

    if not run_clicked and "results_df" not in st.session_state:
        st.write("")
        return

    if run_clicked:
        st.session_state["_is_analyzing"] = True
        st.session_state["_analysis_started_at"] = time.time()

        jd_text = jd_text_input
        if jd_mode != "Paste Content":
            if jd_upload is None:
                st.session_state["_is_analyzing"] = False
                st.error("Please upload a job description file.")
                return
            if not _is_supported_file(jd_upload.name):
                st.session_state["_is_analyzing"] = False
                st.error("Job description must be a PDF or DOCX file.")
                return
            try:
                jd_text = extract_text(jd_upload.getvalue(), jd_upload.name)
            except Exception as exc:
                st.session_state["_is_analyzing"] = False
                st.error(f"Unable to read JD: {exc}")
                return

        elapsed = time.time() - st.session_state.get("_analysis_started_at", time.time())
        st.session_state["_show_progress_hint"] = elapsed >= 2
        cta_slot.markdown(_loading_cta_html(), unsafe_allow_html=True)
        if st.session_state.get("_show_progress_hint", False):
            progress_hint_slot.markdown(_submit_progress_hint_html(), unsafe_allow_html=True)
        else:
            progress_hint_slot.empty()

        try:
            with st.spinner("Initializing models..."):
                model = load_embedding_model()
            with st.spinner("Executing intelligence pipeline..."):
                results_df = run_screening_pipeline(jd_text, resume_uploads, model)
                kw_reports, parsed_resumes, skill_comps, quality_reports = _collect_detailed_analysis(jd_text, resume_uploads, model)
        except Exception as exc:
            st.session_state["_is_analyzing"] = False
            st.error(f"Execution failed: {exc}")
            return

        structured_score_map = _build_structured_scores(
            jd_text=jd_text,
            resume_uploads=resume_uploads,
            results_df=results_df,
            keyword_reports=kw_reports,
            skill_comparisons=skill_comps,
        )
        results_df = _apply_structured_scores_to_results(results_df, structured_score_map)

        st.session_state["results_df"] = results_df
        st.session_state["kw_map"] = {r.filename: r for r in kw_reports}
        st.session_state["sk_map"] = {c["filename"]: c for c in skill_comps}
        st.session_state["qu_map"] = {q.filename: q for q in quality_reports}
        st.session_state["structured_score_map"] = structured_score_map
        st.session_state["name_map"] = {
            pr.filename: _extract_candidate_name(pr.contact_block, pr.filename)
            for pr in parsed_resumes
        }
        st.session_state["_is_analyzing"] = False
        st.session_state["_show_progress_hint"] = False
        st.rerun()

    if "results_df" not in st.session_state:
        return

    results_df = st.session_state["results_df"]
    kw_map = st.session_state["kw_map"]
    sk_map = st.session_state["sk_map"]
    qu_map = st.session_state["qu_map"]

    if results_df.empty:
        st.info("No actionable intelligence generated."); return

    # Results Table Container
    with st.container():
        st.markdown('<span class="results-container" style="display:none"></span>', unsafe_allow_html=True)
        st.markdown("<h4>Analysis Results</h4>", unsafe_allow_html=True)

        name_map = st.session_state.get("name_map", {})

        # Table Header — using st.columns for perfect alignment with data rows
        hdr_cols = st.columns([0.5, 2.5, 1.2, 2, 1])
        hdr_labels = ["Rank", "Candidate", "ATS Score", "Match Confidence", "Actions"]
        for col, lbl in zip(hdr_cols, hdr_labels):
            col.markdown(f"<div style='font-weight:800;text-transform:uppercase;color:#6B7280;font-size:0.85rem;letter-spacing:0.5px;padding-bottom:0.5rem;border-bottom:2px solid #E5E7EB'>{lbl}</div>", unsafe_allow_html=True)

        ranked = results_df.copy()
        ranked["_err"] = ranked["error"].notna()
        ranked["_sr"] = ranked["rank"].fillna(float("inf"))
        ranked = ranked.sort_values(["_err", "_sr", "filename"]).drop(columns=["_err", "_sr"]).reset_index(drop=True)

        for idx, row in ranked.iterrows():
            score = row["ats_score"]
            fname = row["filename"]
            display_name = name_map.get(fname, fname)
            kw = kw_map.get(fname)
            match_pct = kw.match_pct if kw else 0

            cols = st.columns([0.5, 2.5, 1.2, 2, 1])
            cols[0].markdown(f"<div class='res-rank'>#{int(row['rank']) if pd.notna(row['rank']) else '—'}</div>", unsafe_allow_html=True)
            cols[1].markdown(_candidate_name_html(display_name), unsafe_allow_html=True)
            cols[2].markdown(_badge(score), unsafe_allow_html=True)
            cols[3].markdown(_progress_bar_html("", match_pct), unsafe_allow_html=True)

            if cols[4].button("View", key=f"btn_{idx}", use_container_width=True):
                _show_detail(row, kw_map, sk_map, qu_map)

            st.markdown("<hr style='margin:0;border:none;border-bottom:1px solid #F3F4F6'>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
