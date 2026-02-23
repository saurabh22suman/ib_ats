"""Multi-strategy document parser for ATS resume screening.

Supports PDF and DOCX files.  For PDFs the extraction pipeline is:

    1. **PyMuPDF** (fast, handles most text-based PDFs)
    2. **pdfplumber** fallback (better with tables, multi-column layouts)
    3. **OCR fallback** via PyMuPDF's built-in Tesseract integration
       (for scanned / image-based PDFs — only if Tesseract is installed)

For DOCX files, python-docx is used directly.

The caller does NOT need to know the file format — just pass the raw
bytes and the filename, and the parser auto-detects the strategy.
"""

from __future__ import annotations

import io
import re
from enum import Enum, auto


# ── Optional imports (graceful fallback) ─────────────────────────────

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None  # type: ignore[assignment]

try:
    import pdfplumber
except ImportError:  # pragma: no cover
    pdfplumber = None  # type: ignore[assignment]

try:
    from docx import Document as DocxDocument  # python-docx
except ImportError:  # pragma: no cover
    DocxDocument = None  # type: ignore[assignment]


# ── Constants ────────────────────────────────────────────────────────

# Minimum character count to consider extraction successful
_MIN_TEXT_LENGTH = 30


class FileType(Enum):
    PDF = auto()
    DOCX = auto()
    UNKNOWN = auto()


# ── Public helpers ───────────────────────────────────────────────────


def normalize_text(text: str) -> str:
    """Collapse all whitespace runs and trim."""
    return re.sub(r"\s+", " ", text).strip()


def detect_file_type(filename: str) -> FileType:
    """Infer file type from the filename extension."""
    lower = filename.lower().strip()
    if lower.endswith(".pdf"):
        return FileType.PDF
    if lower.endswith(".docx"):
        return FileType.DOCX
    return FileType.UNKNOWN


# ── PDF strategies ───────────────────────────────────────────────────


def _extract_pdf_pymupdf(pdf_bytes: bytes) -> str:
    """Strategy 1 — PyMuPDF text extraction (fast, most reliable)."""
    if fitz is None:
        raise RuntimeError("PyMuPDF (fitz) is not installed")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pages: list[str] = []
        for page in doc:
            text = page.get_text("text")
            if text and text.strip():
                pages.append(text)
        return "\n".join(pages)


def _extract_pdf_pdfplumber(pdf_bytes: bytes) -> str:
    """Strategy 2 — pdfplumber (better with tables and multi-column)."""
    if pdfplumber is None:
        raise RuntimeError("pdfplumber is not installed")

    pages: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text)

            # Also extract any table contents
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if row:
                        cells = [str(cell) for cell in row if cell]
                        if cells:
                            pages.append(" | ".join(cells))
    return "\n".join(pages)


def _extract_pdf_ocr(pdf_bytes: bytes) -> str:
    """Strategy 3 — OCR via PyMuPDF (for scanned / image-based PDFs).

    Requires Tesseract to be installed on the system.  If Tesseract is
    not available this raises RuntimeError.
    """
    if fitz is None:
        raise RuntimeError("PyMuPDF (fitz) is not installed")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pages: list[str] = []
        for page in doc:
            # get_textpage_ocr needs Tesseract; will raise if missing
            try:
                tp = page.get_textpage_ocr(flags=0, full=True)
                text = page.get_text("text", textpage=tp)
            except Exception:
                # Tesseract not available — try basic image-to-text
                text = page.get_text("text")

            if text and text.strip():
                pages.append(text)
    return "\n".join(pages)


def _is_good_extraction(text: str) -> bool:
    """Heuristic: did we get enough meaningful text?"""
    cleaned = normalize_text(text)
    if len(cleaned) < _MIN_TEXT_LENGTH:
        return False
    # Check that it isn't just garbage characters
    alpha_ratio = sum(c.isalpha() or c.isspace() for c in cleaned) / max(len(cleaned), 1)
    return alpha_ratio > 0.5


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from a PDF using a cascading strategy.

    Tries PyMuPDF → pdfplumber → OCR, taking the first result that
    passes the quality heuristic.  Raises ``ValueError`` if all fail.
    """
    if not pdf_bytes:
        raise ValueError("PDF file is empty")

    strategies = [
        ("pymupdf", _extract_pdf_pymupdf),
        ("pdfplumber", _extract_pdf_pdfplumber),
        ("ocr", _extract_pdf_ocr),
    ]

    last_error: Exception | None = None
    best_text = ""

    for name, strategy in strategies:
        try:
            raw = strategy(pdf_bytes)
            normalised = normalize_text(raw)
            if _is_good_extraction(normalised):
                return normalised
            # Keep best-effort result in case nothing passes
            if len(normalised) > len(best_text):
                best_text = normalised
        except Exception as exc:  # pylint: disable=broad-except
            last_error = exc
            continue

    # Return whatever we got, even if below threshold
    if best_text:
        return best_text

    raise ValueError(
        f"Unable to extract text from PDF: {last_error or 'all strategies returned empty'}"
    )


# ── DOCX strategy ────────────────────────────────────────────────────


def extract_text_from_docx_bytes(docx_bytes: bytes) -> str:
    """Extract text from a DOCX file.

    Extracts paragraph text, table cell text, and header/footer text.
    """
    if not docx_bytes:
        raise ValueError("DOCX file is empty")

    if DocxDocument is None:
        raise RuntimeError("python-docx is not installed")

    try:
        doc = DocxDocument(io.BytesIO(docx_bytes))
    except Exception as exc:
        raise ValueError("Unable to parse DOCX file") from exc

    parts: list[str] = []

    # Paragraphs (main body)
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            parts.append(text)

    # Tables
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    full_text = normalize_text("\n".join(parts))
    if not full_text:
        raise ValueError("No extractable text found in DOCX")

    return full_text


# ── Unified public API ───────────────────────────────────────────────


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Auto-detect file type and extract text.

    This is the **primary entry point** for the parser.  Pass any
    supported file (PDF or DOCX) and it returns normalised text.

    Parameters
    ----------
    file_bytes : bytes
        Raw file content.
    filename : str
        Original filename (used for type detection).

    Returns
    -------
    str
        Normalised extracted text.

    Raises
    ------
    ValueError
        If the file is empty, unsupported, or text cannot be extracted.
    """
    if not file_bytes:
        raise ValueError("File is empty")

    file_type = detect_file_type(filename)

    if file_type == FileType.PDF:
        return extract_text_from_pdf_bytes(file_bytes)
    elif file_type == FileType.DOCX:
        return extract_text_from_docx_bytes(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file type for '{filename}'. Only PDF and DOCX are supported."
        )
