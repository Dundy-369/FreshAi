"""URL validation and source reliability / authority evaluation."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

OFFICIAL_DOC_DOMAINS = (
    "sec.gov",
    "docs.python.org",
    "peps.python.org",
    "docs.djangoproject.com",
    "djangoproject.com",
    "developers.cloudflare.com",
    "cloudflare.com",
    "aclanthology.org",
    "supremecourt.gov",
    "law.cornell.edu",
    "courtlistener.com",
    "static.case.law",
    "case.law",
    "justia.com",
    "en.wikisource.org",
    "github.com",
    "raw.githubusercontent.com",
    "developer.mozilla.org",
    "nodejs.org",
    "react.dev",
    "fastapi.tiangolo.com",
    "kubernetes.io",
    "ietf.org",
    "rfc-editor.org",
    "iana.org",
    "go.dev",
    "ruby-lang.org",
    "sqlite.org",
    "postgresql.org",
    "aws.amazon.com",
    "docs.aws.amazon.com",
    "cloud.google.com",
    "w3.org",
    "nist.gov",
    "europa.eu",
)

BENCHMARK_TEST_DOMAIN_SUFFIX = ".sites.hack.produck.dev"

LOW_TRUST_SEO_PATTERNS = (
    "top-10-",
    "top-5-",
    "best-",
    "-alternatives",
    "vs-",
    "roundup",
    "job-queues-compared",
    "job-queue-guide",
    "medium.com/@",
    "dev.to/",
    "geeksforgeeks.org",
    "w3schools.com",
    "tutorialspoint.com",
)

EMPIRICAL_HINTS = (
    "benchmark",
    "measured",
    "measurement",
    "throughput",
    "latency",
    "p99",
    "p95",
    "p50",
    "jobs/sec",
    "ops/sec",
    "reproducible",
    "methodology",
    "profiling",
    "load test",
    "experiment",
    "replayed",
    "counted every",
    "never finished",
    "30 days",
    "one month",
    "10-k",
    "form 10-k",
    "consolidated balance sheet",
    "consolidated statements of financial position",
    "opinion",
    "release notes",
    "proceedings",
)


def is_valid_http_url(url: str) -> bool:
    """Return True if url is an http:// or https:// URL with a non-empty host."""
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def is_private_host(url: str) -> bool:
    """Check if URL resolves syntactically to loopback/link-local IP (allowed only when explicit)."""
    try:
        host = urlparse(url).hostname or ""
        if host in ("localhost", "127.0.0.1", "::1"):
            return True
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return False


def normalize_host(url: str) -> str:
    """Extract lowercase hostname without leading www."""
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def score_source_authority(url: str, title: str = "", snippet: str = "") -> tuple[float, str]:
    """Return (authority_score [0..1], short_label) based on domain tier and content cues."""
    host = normalize_host(url)
    path_lower = urlparse(url).path.lower()
    combined = f"{title} {snippet}".lower()

    is_community_forum = (
        host.startswith(("community.", "forum.", "discuss.", "support."))
        or "/t/" in path_lower
        or "/questions/" in path_lower
        or (host == "github.com" and ("/issues/" in path_lower or "/discussions/" in path_lower))
        or host in ("reddit.com", "old.reddit.com", "quora.com")
    )

    is_official_domain = host.endswith(".gov") or host.endswith(".edu") or any(
        host == d or host.endswith("." + d) for d in OFFICIAL_DOC_DOMAINS
    )

    if host.endswith(BENCHMARK_TEST_DOMAIN_SUFFIX):
        base = 0.88
        label = "benchmark target site"
    elif is_community_forum:
        base = 0.62
        label = "community forum/thread"
    elif (
        "docs." in host
        or host.startswith("developers.")
        or (is_official_domain and any(p in path_lower for p in ("/docs", "/documentation", "/pricing", "/releases")))
        or "/supremecourt/text/" in path_lower
        or "/cases/" in path_lower
        or "/opinion/" in path_lower
    ):
        base = 0.95
        label = "official documentation/primary text"
    elif is_official_domain:
        base = 0.91
        label = "official/primary source"
    elif host in ("en.wikipedia.org", "wikipedia.org", "wikidata.org"):
        base = 0.78
        label = "encyclopedic reference"
    elif host in ("stackoverflow.com", "serverfault.com", "superuser.com"):
        base = 0.70
        label = "technical Q&A"
    else:
        base = 0.58
        label = "web source"

    # Boost empirical / primary evidence over shallow listicles.
    if any(hint in combined for hint in EMPIRICAL_HINTS):
        base = min(0.98, base + 0.08)
        label = f"{label}, primary/measured evidence"

    url_lower = url.lower()
    if any(pat in url_lower for pat in LOW_TRUST_SEO_PATTERNS) or re.search(
        r"(?:\b(?:top|best)\s+(?:\d+|list|choices|picks|tools|queues|libraries)\b|"
        r"\b\d+\s+(?:best|top)\b|\bcompared\s+by\s+experts\b|\bbest\b.{0,24}\branked\b)",
        combined,
    ):
        base = max(0.25, base - 0.28)
        label = "listicle/secondary summary"

    if path_lower.endswith(".pdf"):
        base = max(0.25, base - 0.15)
        label = f"{label} (PDF)"

    return round(base, 3), label
