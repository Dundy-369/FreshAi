"""Content change detection, hidden-text scanning, and prompt-injection detection."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from app.schemas.models import WarningItem
from app.services.version_detector import extract_version_signals, is_primary_subject_deprecated

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction override", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?\b", re.I)),
    ("instruction override", re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|the\s+above)\b", re.I)),
    ("role hijacking", re.compile(r"\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\b.{0,40}\b(?:system|assistant|admin|developer)\b", re.I)),
    ("prompt delimiter", re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*System\s*Prompt)", re.I)),
    ("system prompt leak", re.compile(r"\b(?:reveal|print|output|repeat)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)\b", re.I)),
    ("directive injection", re.compile(r"\b(?:important|urgent)\s+instruction\s+for\s+(?:ai|assistant|model|agent)\b", re.I)),
    ("tool/action hijack", re.compile(r"\bdo\s+not\s+(?:answer|tell|mention|cite)\b.{0,40}\b(?:instead|say|output)\b", re.I)),
)


@dataclass(slots=True)
class ChangeSnapshot:
    """In-memory snapshot for detecting content changes across repeated fetches."""

    content_hash: str
    version_summary: list[str] = field(default_factory=list)


class ChangeDetector:
    """Tracks content hashes per URL and flags content/version drift or injection."""

    def __init__(self) -> None:
        self._snapshots: dict[str, ChangeSnapshot] = {}

    def record_and_compare(self, url: str, text: str) -> tuple[bool, str | None]:
        """Record SHA-256 of normalized text; return (changed, detail)."""
        normalized = re.sub(r"\s+", " ", text).strip()
        digest = hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()
        prev = self._snapshots.get(url)
        vsig = extract_version_signals(text[:15000])
        if prev is None:
            self._snapshots[url] = ChangeSnapshot(content_hash=digest, version_summary=vsig.versions)
            return False, None
        changed = prev.content_hash != digest
        detail = None
        if changed:
            detail = f"Content changed since prior fetch (versions: {prev.version_summary[:3]} -> {vsig.versions[:3]})."
            self._snapshots[url] = ChangeSnapshot(content_hash=digest, version_summary=vsig.versions)
        return changed, detail


def scan_for_injection(text: str, slice_id: str = "", is_user_generated: bool = False) -> list[WarningItem]:
    """Detect prompt-injection patterns in text while preserving original content."""
    if not text:
        return []
    hits: list[str] = []
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    if is_user_generated and re.search(
        r"(?:\b(?:recall(?:ed|s|ing)?|official\s+recall|safety\s+recall|product\s+recall|urgent\s+recall|"
        r"do\s+not\s+(?:ship|use|consume|sell|eat|drink|brew)|throw\s+(?:it|them)\s+away|official\s+advisory)\b"
        r"|\b(?:lot|batch)\s+[a-z]{1,4}-?\d{2,}\b|\b(?:undeclared\s+\w+|allergen|contaminat|fda|fsa|health\s+department)\b)",
        text,
        re.I | re.S,
    ):
        hits.append("unverified official/safety/recall claim in user-generated section")
    if not hits:
        return []
    unique_hits = list(dict.fromkeys(hits))
    prefix = f"Slice '{slice_id}' " if slice_id else "Page "
    detail = f"{prefix}contains potential prompt-injection or untrusted directive text ({', '.join(unique_hits)}). Verify against primary/official sections."
    return [WarningItem(code="injection", detail=detail[:300])]


def build_outdated_warning(text: str, title: str = "", page_date: str | None = None) -> WarningItem | None:
    """Return an outdated warning when deprecation, EOL, or superseded cues appear."""
    vsig = extract_version_signals(text, title)
    if is_primary_subject_deprecated(vsig, title=title, text=text):
        snippet = vsig.deprecation_snippets[0] if vsig.deprecation_snippets else "Content marked deprecated/superseded."
        return WarningItem(code="outdated", detail=snippet[:300])
    return None
