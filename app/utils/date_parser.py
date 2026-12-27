"""Multi-signal date extraction and normalization to YYYY-MM-DD."""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Iterable

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from dateutil import parser as dateutil_parser

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")
SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/((?:19|20)\d{2})\b")
TEXT_DATE_RE = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+(?:19|20)\d{2}"
    r"|"
    r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r",?\s+(?:19|20)\d{2}"
    r")\b",
    re.IGNORECASE,
)

PUBLISHED_META_NAMES = (
    "article:published_time",
    "og:published_time",
    "publish_date",
    "pubdate",
    "date",
    "dc.date",
    "dc.date.issued",
    "dcterms.created",
    "citation_publication_date",
    "sailthru.date",
)

MODIFIED_META_NAMES = (
    "article:modified_time",
    "og:updated_time",
    "last-modified",
    "lastmod",
    "dcterms.modified",
    "dc.date.modified",
    "revised",
)

CONTEXTUAL_DATE_PREFIXES = (
    r"(?:effective|as of|amended|updated|modified|published|released|filed|decided|dated)\s*(?:on|:)?\s*",
)


@dataclass(slots=True)
class ExtractedDates:
    """Structured date signals extracted from headers, metadata, and text."""

    best_date: str | None = None
    published_date: str | None = None
    modified_date: str | None = None
    header_last_modified: str | None = None
    effective_dates: list[str] | None = None
    date_source: str = "none"


_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_SEMVER_LIKE_RE = re.compile(r"^\s*v?\d+\.\d+\.\d+(?:[-+.]\w+)*\s*$", re.I)


def parse_single_date(raw: str | None) -> str | None:
    """Parse a raw date string into YYYY-MM-DD, returning None if invalid or incomplete."""
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or _SEMVER_LIKE_RE.match(cleaned):
        return None

    iso_match = ISO_DATE_RE.search(cleaned)
    if iso_match:
        y, m, d = int(iso_match.group(1)), int(iso_match.group(2)), int(iso_match.group(3))
        try:
            return date(y, m, d).isoformat()
        except ValueError:
            pass

    if not _FOUR_DIGIT_YEAR_RE.search(cleaned):
        return None

    try:
        dt_a = dateutil_parser.parse(cleaned, fuzzy=True, default=datetime(1901, 1, 1))
        dt_b = dateutil_parser.parse(cleaned, fuzzy=True, default=datetime(1902, 2, 2))
        if dt_a.date() != dt_b.date():
            return None
        if 1900 <= dt_a.year <= 2100:
            return dt_a.date().isoformat()
    except (ValueError, OverflowError, TypeError):
        return None
    return None


def parse_http_last_modified(header_value: str | None) -> str | None:
    """Parse an HTTP Last-Modified header to YYYY-MM-DD."""
    if not header_value:
        return None
    try:
        dt = parsedate_to_datetime(header_value)
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.date().isoformat()
    except (TypeError, ValueError):
        return parse_single_date(header_value)


def _iter_jsonld_dates(soup: BeautifulSoup) -> tuple[list[str], list[str]]:
    published: list[str] = []
    modified: list[str] = []
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        stack = [data]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, dict):
                for key in ("datePublished", "dateCreated", "releaseDate"):
                    if isinstance(node.get(key), str):
                        parsed = parse_single_date(node[key])
                        if parsed:
                            published.append(parsed)
                for key in ("dateModified", "uploadDate"):
                    if isinstance(node.get(key), str):
                        parsed = parse_single_date(node[key])
                        if parsed:
                            modified.append(parsed)
                for val in node.values():
                    if isinstance(val, (dict, list)):
                        stack.append(val)
    return published, modified


def extract_dates_from_text(text: str, limit: int = 20) -> list[str]:
    """Extract sorted unique YYYY-MM-DD dates found in text."""
    if not text:
        return []
    candidates: list[str] = []
    for pattern in (ISO_DATE_RE, TEXT_DATE_RE):
        for match in pattern.finditer(text[:50000]):
            parsed = parse_single_date(match.group(0))
            if parsed:
                candidates.append(parsed)
            if len(candidates) >= limit * 2:
                break
    # Deduplicate preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
        if len(unique) >= limit:
            break
    return unique


def extract_dates_from_html(
    html: str,
    http_last_modified: str | None = None,
    soup: BeautifulSoup | None = None,
) -> ExtractedDates:
    """Extract published, modified, header, and inline dates from an HTML page."""
    parsed_soup = soup or BeautifulSoup(html, "lxml")
    header_date = parse_http_last_modified(http_last_modified)

    pub_candidates: list[str] = []
    mod_candidates: list[str] = []

    for meta in parsed_soup.find_all("meta"):
        key = (meta.get("property") or meta.get("name") or meta.get("http-equiv") or "").strip().lower()
        content = meta.get("content")
        if not key or not isinstance(content, str):
            continue
        parsed = parse_single_date(content)
        if not parsed:
            continue
        if key in MODIFIED_META_NAMES:
            mod_candidates.append(parsed)
        elif key in PUBLISHED_META_NAMES:
            pub_candidates.append(parsed)

    ld_pub, ld_mod = _iter_jsonld_dates(parsed_soup)
    pub_candidates.extend(ld_pub)
    mod_candidates.extend(ld_mod)

    for time_tag in parsed_soup.find_all("time"):
        dt_val = time_tag.get("datetime") or time_tag.get_text(" ", strip=True)
        parsed = parse_single_date(dt_val if isinstance(dt_val, str) else None)
        if parsed:
            pub_candidates.append(parsed)
            break

    # Scan early body/header text for explicit dates
    header_text = ""
    for tag_name in ("header", "h1", "h2", "main", "article"):
        node = parsed_soup.find(tag_name)
        if node:
            header_text += " " + node.get_text(" ", strip=True)[:1500]
    if not header_text:
        header_text = parsed_soup.get_text(" ", strip=True)[:2500]
    inline_dates = extract_dates_from_text(header_text, limit=10)

    published_date = pub_candidates[0] if pub_candidates else (inline_dates[0] if inline_dates else None)
    modified_date = mod_candidates[0] if mod_candidates else None

    # Prefer explicit modified/published metadata over raw HTTP Last-Modified (which can reflect dynamic templates).
    if modified_date:
        best_date = modified_date
        source = "meta/jsonld:modified"
    elif published_date:
        best_date = published_date
        source = "meta/jsonld/inline:published"
    elif header_date:
        best_date = header_date
        source = "http:last-modified"
    else:
        best_date = None
        source = "none"

    return ExtractedDates(
        best_date=best_date,
        published_date=published_date,
        modified_date=modified_date,
        header_last_modified=header_date,
        effective_dates=inline_dates,
        date_source=source,
    )


def age_in_days(iso_date: str | None, reference_date: date | None = None) -> int | None:
    """Compute non-negative days elapsed since iso_date (or negative if future effective date)."""
    if not iso_date:
        return None
    parsed = parse_single_date(iso_date)
    if not parsed:
        return None
    ref = reference_date or datetime.now(timezone.utc).date()
    return (ref - date.fromisoformat(parsed)).days


def most_recent_date(dates: Iterable[str | None]) -> str | None:
    """Return newest valid YYYY-MM-DD date from an iterable."""
    valid = [d for d in (parse_single_date(x) for x in dates) if d is not None]
    return max(valid) if valid else None
