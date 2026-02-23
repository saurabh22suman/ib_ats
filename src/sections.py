"""Resume section parser — extracts structured sections from raw resume text.

Identifies common resume sections (Education, Experience, Skills, Projects,
Certifications, Summary) via heading heuristics.  Falls back to treating
the entire text as an "Other" section when no headings are found.

This keeps the app lightweight — no ML model required — while still
letting the UI show per-section breakdowns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ── known section headings (case-insensitive multi-pattern) ──────────

_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("summary", re.compile(
        r"^(?:professional\s+)?(?:summary|profile|objective|about\s+me)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("experience", re.compile(
        r"^(?:work\s+)?(?:experience|employment(?:\s+history)?|career(?:\s+history)?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("education", re.compile(
        r"^(?:education(?:al)?(?:\s+(?:background|qualifications?))?|academic(?:\s+background)?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("skills", re.compile(
        r"^(?:(?:technical\s+|core\s+|key\s+)?skills(?:\s+&\s+(?:tools|technologies))?|competenc(?:ies|y))\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("projects", re.compile(
        r"^(?:(?:key\s+|selected\s+|notable\s+)?projects?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("certifications", re.compile(
        r"^(?:certifications?|licen[cs]es?(?:\s+&\s+certifications?)?|credentials?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("awards", re.compile(
        r"^(?:awards?|honors?|achievements?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("publications", re.compile(
        r"^(?:publications?|research)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("languages", re.compile(
        r"^(?:languages?)\s*:?\s*$",
        re.IGNORECASE,
    )),
    ("interests", re.compile(
        r"^(?:interests?|hobbies?)\s*:?\s*$",
        re.IGNORECASE,
    )),
]


@dataclass(slots=True)
class ResumeSection:
    """One identified section from a resume."""

    name: str          # normalised section label, e.g. "experience"
    heading: str       # original heading line as it appeared
    content: str       # full text body under this heading


@dataclass(slots=True)
class ParsedResume:
    """Result of parsing a raw resume text into structured sections."""

    filename: str
    sections: list[ResumeSection] = field(default_factory=list)
    contact_block: str = ""  # text before the first recognised heading

    @property
    def section_names(self) -> list[str]:
        return [s.name for s in self.sections]

    def get_section(self, name: str) -> ResumeSection | None:
        """Return the first section matching *name* (case-insensitive)."""
        target = name.lower()
        for s in self.sections:
            if s.name == target:
                return s
        return None

    def has_section(self, name: str) -> bool:
        return self.get_section(name) is not None


# ── private helpers ──────────────────────────────────────────────────


def _classify_line(line: str) -> str | None:
    """Return the normalised section name if *line* is a heading, else None."""
    stripped = line.strip()
    if not stripped:
        return None

    for name, pattern in _SECTION_PATTERNS:
        if pattern.match(stripped):
            return name

    return None


def _is_heading_line(line: str) -> bool:
    """Quick heuristic: treat short, title-cased or ALL-CAPS lines as
    potential headings when they match known patterns."""
    return _classify_line(line) is not None


# ── public API ───────────────────────────────────────────────────────


def parse_resume_sections(text: str, filename: str = "") -> ParsedResume:
    """Split raw resume *text* into structured ``ResumeSection`` objects.

    Lines before the first recognised heading are treated as contact /
    header info.  Sections are returned in the order they appear.
    """
    lines = text.split("\n")

    sections: list[ResumeSection] = []
    contact_lines: list[str] = []

    current_name: str | None = None
    current_heading: str = ""
    current_body: list[str] = []

    for line in lines:
        classification = _classify_line(line)

        if classification is not None:
            # Flush previous section
            if current_name is not None:
                sections.append(ResumeSection(
                    name=current_name,
                    heading=current_heading,
                    content="\n".join(current_body).strip(),
                ))

            current_name = classification
            current_heading = line.strip()
            current_body = []
        elif current_name is None:
            contact_lines.append(line)
        else:
            current_body.append(line)

    # Flush last section
    if current_name is not None:
        sections.append(ResumeSection(
            name=current_name,
            heading=current_heading,
            content="\n".join(current_body).strip(),
        ))

    # If no sections were found, put everything under "other"
    if not sections:
        full_text = text.strip()
        if full_text:
            sections.append(ResumeSection(
                name="other",
                heading="",
                content=full_text,
            ))

    return ParsedResume(
        filename=filename,
        sections=sections,
        contact_block="\n".join(contact_lines).strip(),
    )
