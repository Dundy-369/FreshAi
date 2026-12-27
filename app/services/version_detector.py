"""Version extraction, normalization, release-branch comparison, and amendment signals."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SEMVER_RE = re.compile(
    r"\bv?(\d{1,4})\.(\d{1,4})(?:\.(\d{1,4}))?(?:[-.]?(alpha|beta|rc|dev|a|b)\.?(\d+)?)?\b",
    re.IGNORECASE,
)
CALVER_RE = re.compile(r"\b(20\d{2})[.-](0?[1-9]|1[0-2])(?:[.-](0?[1-9]|[12]\d|3[01]))?\b")

PRERELEASE_KEYWORDS = ("alpha", "beta", "rc", "release candidate", "prerelease", "pre-release", "nightly", "dev")
LTS_KEYWORDS = ("lts", "long-term support", "long term support")
DEPRECATED_KEYWORDS = (
    "deprecated",
    "end of life",
    "end-of-life",
    "eol",
    "no longer supported",
    "superseded",
    "obsolete",
    "legacy version",
    "outdated",
    "older version",
)
AMENDMENT_KEYWORDS = (
    "amended",
    "amendment",
    "suspended",
    "suspension",
    "repealed",
    "effective from",
    "effective on",
    "commencing",
    "until further notice",
    "replaced by",
    "revised on",
    "takes effect",
)


@dataclass(frozen=True, order=True)
class ParsedVersion:
    """Comparable normalized version tuple."""

    major: int
    minor: int
    patch: int
    is_prerelease: bool = False
    pre_num: int = 0
    raw: str = ""

    def sort_key(self) -> tuple[int, int, int, int, int]:
        # Stable releases rank higher than prereleases of the same major.minor.patch
        return (self.major, self.minor, self.patch, 0 if self.is_prerelease else 1, self.pre_num)


@dataclass(slots=True)
class VersionSignals:
    """Version, lifecycle, and amendment signals detected in a page or snippet."""

    versions: list[str] = field(default_factory=list)
    highest_version: ParsedVersion | None = None
    has_lts: bool = False
    has_prerelease: bool = False
    is_deprecated: bool = False
    has_amendments: bool = False
    deprecation_snippets: list[str] = field(default_factory=list)


def parse_version_token(text: str) -> ParsedVersion | None:
    """Parse a single version token like 'v5.2.1' or '4.2rc1'."""
    m = SEMVER_RE.search(text)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2))
    patch = int(m.group(3)) if m.group(3) is not None else 0
    pre_tag = m.group(4)
    pre_num = int(m.group(5)) if m.group(5) else 0
    if major > 2100:
        return None
    return ParsedVersion(
        major=major,
        minor=minor,
        patch=patch,
        is_prerelease=bool(pre_tag),
        pre_num=pre_num,
        raw=m.group(0),
    )


def compare_versions(a: str, b: str) -> int:
    """Compare two version strings: returns 1 if a > b, -1 if a < b, 0 if equal/incomparable."""
    va = parse_version_token(a)
    vb = parse_version_token(b)
    if va is None or vb is None:
        return 0
    ka, kb = va.sort_key(), vb.sort_key()
    return 1 if ka > kb else (-1 if ka < kb else 0)


def extract_version_signals(text: str, title: str = "") -> VersionSignals:
    """Extract version numbers, LTS/prerelease markers, and deprecation/amendment notices."""
    raw_body = text[:30000]
    if "<" in raw_body and ">" in raw_body:
        raw_body = re.sub(r"<[^>]+>", " ", raw_body)
    combined = f"{title}\n{raw_body}"
    lower = combined.lower()

    parsed_versions: list[ParsedVersion] = []
    seen_raw: set[str] = set()
    for match in SEMVER_RE.finditer(combined):
        raw = match.group(0)
        # Skip obvious non-version numbers like section numbering "1.1" unless preceded by v/version/release/etc.
        start = max(0, match.start() - 25)
        ctx = combined[start : match.end() + 15].lower()
        major = int(match.group(1))
        if major == 0 and int(match.group(2)) == 0:
            continue
        if match.group(3) is None and not re.search(
            r"\b(v|ver|version|release|series|lts|python|django|node|api|react|sdk)\b", ctx
        ):
            continue
        pv = parse_version_token(raw)
        if pv and raw not in seen_raw:
            seen_raw.add(raw)
            parsed_versions.append(pv)
        if len(parsed_versions) >= 20:
            break

    highest = max(parsed_versions, key=lambda v: v.sort_key()) if parsed_versions else None
    has_lts = any(kw in lower for kw in LTS_KEYWORDS)
    has_prerelease = any(pv.is_prerelease for pv in parsed_versions) or any(
        kw in lower for kw in PRERELEASE_KEYWORDS
    )
    is_deprecated = any(kw in lower for kw in DEPRECATED_KEYWORDS)
    has_amendments = any(kw in lower for kw in AMENDMENT_KEYWORDS)

    dep_snippets: list[str] = []
    if is_deprecated or has_amendments:
        for line in combined.splitlines():
            s = line.strip()
            if not s or len(s) > 260:
                continue
            sl = s.lower()
            if any(kw in sl for kw in DEPRECATED_KEYWORDS + AMENDMENT_KEYWORDS):
                dep_snippets.append(s)
                if len(dep_snippets) >= 3:
                    break

    return VersionSignals(
        versions=[pv.raw for pv in parsed_versions[:10]],
        highest_version=highest,
        has_lts=has_lts,
        has_prerelease=has_prerelease,
        is_deprecated=is_deprecated,
        has_amendments=has_amendments,
        deprecation_snippets=dep_snippets,
    )


_NEGATED_DEPRECATION_RE = re.compile(
    r"\b(?:(?:not|never|no\s+longer)\s+(?:be\s+)?(?:deprecated|eol|end[- ]of[- ]life|obsolete|unsupported|outdated)|superseded\s+by\s+(?:nothing|none))\b",
    re.I,
)
_OLDER_SCOPE_RE = re.compile(
    r"\b(?:older|previous|prior|earlier|legacy)\s+(?:version|versions|release|releases|branch|branches)\b",
    re.I,
)
_BENIGN_DEPRECATION_CONTEXT_RE = re.compile(
    r"(?:\barchived\s+from\s+the\s+original\b|\bwayback\s+machine\b|"
    r"\bobsolete\s+(?:inventory|equipment|materials?|parts?|stock|goods)\b|"
    r"\bthis\s+document\s+obsoletes\b|\bobsoletes\s+rfcs?\b|"
    r"\b(?:importing|imports?)\b.{0,40}\bdeprecated\b|\brule\s+up0\d+\b|"
    r"\butility\s+program,\s+which\s+is\s+now\s+deprecated\b|"
    r"\baccounting\s+standards?\s+update\b|\bhas\s+been\s+superseded\s+by\s+codification\b|"
    r"\bunsupported\s+(?:browser|claim|allegation|assertion)\b)",
    re.I,
)
_EXPLICIT_DEPRECATED_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(k) for k in DEPRECATED_KEYWORDS) + r")\b",
    re.I,
)


def is_primary_subject_deprecated(
    vsig: VersionSignals, title: str = "", text: str = ""
) -> bool:
    """Return True only when deprecation/EOL cues apply to the primary/active subject."""
    if not vsig.is_deprecated:
        return False

    title_lower = title.lower()
    if any(kw in title_lower for kw in DEPRECATED_KEYWORDS) and not _NEGATED_DEPRECATION_RE.search(title):
        return True
    # Official PEPs, RFCs, and release-note index pages discuss deprecated features/modules historically without themselves being deprecated.
    if title_lower.startswith(("pep ", "rfc ")) or "release notes | django" in title_lower:
        if not any(kw in title_lower for kw in ("superseded", "withdrawn", "rejected", "obsolete")):
            return False

    lines = list(vsig.deprecation_snippets)
    if not lines and text:
        for line in text[:30000].splitlines():
            s = line.strip()
            if s and len(s) <= 260 and any(kw in s.lower() for kw in DEPRECATED_KEYWORDS):
                lines.append(s)
                if len(lines) >= 5:
                    break

    if not lines:
        return False

    for raw_line in lines:
        if _BENIGN_DEPRECATION_CONTEXT_RE.search(raw_line):
            continue
        for clause in re.split(r"(?<=[.!?;])\s+", raw_line):
            clause_clean = clause.strip()
            if not clause_clean or not _EXPLICIT_DEPRECATED_RE.search(clause_clean):
                continue
            if _BENIGN_DEPRECATION_CONTEXT_RE.search(clause_clean):
                continue
            if len(clause_clean.split()) <= 3:
                # Bare TOC/heading label like "Deprecated modules"
                continue

            if _NEGATED_DEPRECATION_RE.search(clause_clean) and not _EXPLICIT_DEPRECATED_RE.search(
                _NEGATED_DEPRECATION_RE.sub("", clause_clean)
            ):
                continue

            clause_versions = [
                pv
                for m in SEMVER_RE.finditer(clause_clean)
                if (pv := parse_version_token(m.group(0))) is not None
            ]
            if vsig.highest_version is not None and clause_versions:
                highest_key = vsig.highest_version.sort_key()
                if all(pv.sort_key() < highest_key for pv in clause_versions):
                    continue

            if vsig.has_lts and _OLDER_SCOPE_RE.search(clause_clean):
                continue

            return True

    return False
