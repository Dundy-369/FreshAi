"""Cross-clause comparison and conflict detection for extracted content."""

from __future__ import annotations

import re
from dataclasses import dataclass

TEMPORAL_MODIFIER_RE = re.compile(
    r"\b(?:amended|amendment|repealed|superseded|effective\s+(?:from|on)|takes?\s+effect|commencing|"
    r"suspended\s+(?:until|effective|pending|from|by)|suspension\s+of)\b",
    re.I,
)
_CONSTITUTIONAL_AMENDMENT_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|\d+(?:st|nd|rd|th))\s+amendment\b",
    re.I,
)


@dataclass(slots=True)
class ConflictSummary:
    """Summary of temporal/amendment/conflicting cues found in text."""

    has_conflicts: bool
    notes: list[str]


def detect_internal_conflicts(text: str) -> ConflictSummary:
    """Identify sentences describing amendments, suspensions, or conflicting versions."""
    if not text:
        return ConflictSummary(has_conflicts=False, notes=[])
    notes: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        cleaned = sentence.strip()
        if 15 <= len(cleaned) <= 280:
            scrubbed = _CONSTITUTIONAL_AMENDMENT_RE.sub("", cleaned)
            if TEMPORAL_MODIFIER_RE.search(scrubbed):
                notes.append(cleaned)
                if len(notes) >= 4:
                    break
    return ConflictSummary(has_conflicts=bool(notes), notes=notes)
