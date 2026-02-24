"""Shared text utilities used across the ATS pipeline."""

from __future__ import annotations


def alpha_ratio(text: str) -> float:
    """Return the fraction of characters that are alphabetic or whitespace.

    Returns 0.0 for empty text.
    """
    if not text:
        return 0.0
    alpha_space = sum(1 for c in text if c.isalpha() or c.isspace())
    return alpha_space / len(text)
