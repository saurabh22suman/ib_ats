"""Tests for src/parser.py — multi-strategy document parser."""

from __future__ import annotations

import io

import fitz
import pytest

from src.parser import (
    FileType,
    detect_file_type,
    extract_text,
    extract_text_from_docx_bytes,
    extract_text_from_pdf_bytes,
    normalize_text,
)


def _make_pdf_bytes(text: str) -> bytes:
    """Create a simple PDF with the given text."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(text: str) -> bytes:
    """Create a simple DOCX with the given text."""
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ── normalize_text ───────────────────────────────────────────────────


def test_normalize_text_collapses_whitespace() -> None:
    raw = "  Senior   Data\tEngineer\n\nBuild   pipelines   at scale  "
    assert normalize_text(raw) == "Senior Data Engineer Build pipelines at scale"


# ── detect_file_type ─────────────────────────────────────────────────


class TestDetectFileType:
    def test_pdf(self) -> None:
        assert detect_file_type("resume.pdf") == FileType.PDF
        assert detect_file_type("Resume.PDF") == FileType.PDF

    def test_docx(self) -> None:
        assert detect_file_type("resume.docx") == FileType.DOCX
        assert detect_file_type("Resume.DOCX") == FileType.DOCX

    def test_unknown(self) -> None:
        assert detect_file_type("resume.txt") == FileType.UNKNOWN
        assert detect_file_type("resume.jpg") == FileType.UNKNOWN


# ── PDF extraction ───────────────────────────────────────────────────


class TestPdfExtraction:
    def test_extract_text_from_valid_pdf(self) -> None:
        pdf_bytes = _make_pdf_bytes(
            "Senior Data Engineer\nBuild resilient ETL pipelines"
        )
        text = extract_text_from_pdf_bytes(pdf_bytes)
        assert "Senior Data Engineer" in text
        assert "ETL pipelines" in text

    def test_empty_pdf_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            extract_text_from_pdf_bytes(b"")

    def test_corrupt_pdf_raises(self) -> None:
        with pytest.raises(ValueError):
            extract_text_from_pdf_bytes(b"not-a-valid-pdf")


# ── DOCX extraction ──────────────────────────────────────────────────


class TestDocxExtraction:
    def test_extract_text_from_valid_docx(self) -> None:
        docx_bytes = _make_docx_bytes(
            "Senior Data Engineer with 5 years of pipeline experience"
        )
        text = extract_text_from_docx_bytes(docx_bytes)
        assert "Senior Data Engineer" in text
        assert "pipeline experience" in text

    def test_empty_docx_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            extract_text_from_docx_bytes(b"")

    def test_corrupt_docx_raises(self) -> None:
        with pytest.raises(ValueError):
            extract_text_from_docx_bytes(b"not-a-valid-docx")


# ── Unified extract_text ─────────────────────────────────────────────


class TestUnifiedExtractText:
    def test_auto_detect_pdf(self) -> None:
        pdf_bytes = _make_pdf_bytes(
            "Python developer with cloud experience on AWS"
        )
        text = extract_text(pdf_bytes, "resume.pdf")
        assert "Python developer" in text

    def test_auto_detect_docx(self) -> None:
        docx_bytes = _make_docx_bytes(
            "Full-stack engineer with React and Node.js skills"
        )
        text = extract_text(docx_bytes, "resume.docx")
        assert "Full-stack engineer" in text

    def test_unsupported_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported"):
            extract_text(b"something", "resume.txt")

    def test_empty_bytes_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            extract_text(b"", "resume.pdf")
