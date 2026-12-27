"""Tests for date parsing, version detection, and freshness/role ranking."""

from __future__ import annotations

from app.schemas.models import FreshnessFilter
from app.services.freshness import CandidateDocument, score_and_rank_candidates
from app.services.version_detector import compare_versions, extract_version_signals
from app.utils.date_parser import extract_dates_from_html, parse_http_last_modified, parse_single_date


def test_date_parser_extracts_meta_jsonld_and_headers():
    html = """
    <html>
      <head>
        <meta property="article:published_time" content="2024-04-03T10:00:00Z" />
        <meta property="article:modified_time" content="2025-12-31" />
      </head>
      <body><p>Effective on January 15, 2026.</p></body>
    </html>
    """
    extracted = extract_dates_from_html(html, http_last_modified="Wed, 01 Jan 2025 00:00:00 GMT")
    assert extracted.published_date == "2024-04-03"
    assert extracted.modified_date == "2025-12-31"
    assert extracted.header_last_modified == "2025-01-01"
    assert extracted.best_date == "2025-12-31"
    assert parse_http_last_modified("Wed, 21 Oct 2015 07:28:00 GMT") == "2015-10-21"
    assert parse_single_date("not-a-date") is None


def test_version_comparison_and_signals():
    assert compare_versions("5.2.0", "5.2.0rc1") == 1
    assert compare_versions("4.2.1", "5.2") == -1
    assert compare_versions("v3.13.5", "3.13.5") == 0

    sig = extract_version_signals(
        "Django 5.2 LTS is superseded by nothing; note 3.2 LTS is end-of-life and deprecated.",
        title="Django Release Notes 5.2",
    )
    assert sig.has_lts is True
    assert sig.is_deprecated is True
    assert any("5.2" in v for v in sig.versions)


def test_role_based_reranking_and_freshness_filter():
    candidates = [
        CandidateDocument(
            url="https://developers.cloudflare.com/workers/platform/pricing/",
            title="Cloudflare Workers Pricing & Paid Plan",
            snippet="Minimum $5/month charge, $0.30 per extra million requests.",
            date="2025-11-01",
            source_rank=1,
        ),
        CandidateDocument(
            url="https://developers.cloudflare.com/workers/platform/limits/",
            title="Cloudflare Workers Limits (CPU & Memory)",
            snippet="128 MB memory limit and CPU time limits per request.",
            date="2025-11-01",
            source_rank=2,
        ),
        CandidateDocument(
            url="https://developers.cloudflare.com/workers/reference/how-workers-works/",
            title="Security & V8 Isolates Architecture",
            snippet="Customer isolation using V8 isolates and rapid security patches.",
            date="2025-11-01",
            source_rank=3,
        ),
    ]

    fin = score_and_rank_candidates(candidates, "Cloudflare Workers paid plan", role="Finance")
    eng = score_and_rank_candidates(candidates, "Cloudflare Workers paid plan", role="Engineering")
    sec = score_and_rank_candidates(candidates, "Cloudflare Workers paid plan", role="Security")

    assert "pricing" in fin[0].url
    assert "limits" in eng[0].url
    assert "how-workers-works" in sec[0].url

    stale_and_fresh = [
        CandidateDocument(
            url="https://docs.example.com/old",
            title="Old Policy Guide",
            snippet="Policy deposit limit",
            date="2020-01-01",
        ),
        CandidateDocument(
            url="https://docs.example.com/new",
            title="Current Policy Guide",
            snippet="Policy deposit limit updated",
            date="2026-12-01",
        ),
    ]
    ranked = score_and_rank_candidates(
        stale_and_fresh,
        "Current policy deposit limit",
        freshness=FreshnessFilter(max_age_days=60),
    )
    assert ranked[0].url == "https://docs.example.com/new"


def test_active_lts_page_avoids_false_positive_outdated_warning():
    from app.services.change_detector import build_outdated_warning

    active_lts_text = (
        "Django 5.2 LTS is the current long-term support release.\n"
        "Note: Django 3.2 LTS has reached end-of-life and is deprecated."
    )
    assert (
        build_outdated_warning(
            active_lts_text,
            title="Django 5.2 LTS Release Notes",
            page_date="2026-11-01",
        )
        is None
    )

    eol_text = "Python 3.8 reached end-of-life and is no longer supported."
    warn = build_outdated_warning(eol_text, title="Python 3.8 Documentation", page_date="2024-10-01")
    assert warn is not None
    assert warn.code == "outdated"

    candidates = [
        CandidateDocument(
            url="https://docs.djangoproject.com/en/5.2/releases/5.2/",
            title="Django 5.2 LTS Release Notes",
            snippet="Django 5.2 LTS is active; older 3.2 LTS is end-of-life.",
            date="2026-10-01",
        ),
        CandidateDocument(
            url="https://docs.djangoproject.com/en/3.2/releases/3.2/",
            title="Django 3.2 Release Notes (End-of-Life)",
            snippet="Django 3.2 is deprecated and end-of-life.",
            date="2024-04-01",
        ),
    ]
    ranked = score_and_rank_candidates(candidates, "latest Django LTS release")
    assert "5.2" in ranked[0].url
    assert "deprecation signal" not in ranked[0].why


def test_parse_single_date_rejects_incomplete_or_semver():
    assert parse_single_date("2026") is None
    assert parse_single_date("December 2026") is None
    assert parse_single_date("December 15") is None
    assert parse_single_date("v5.2.1") is None
    assert parse_single_date("5.2.1") is None
    assert parse_single_date("2026-01-01") == "2026-01-01"
    assert parse_single_date("January 15, 2026") == "2026-01-15"
    assert parse_single_date("15 December 2026") == "2026-12-15"
    assert parse_single_date("12/31/2025") == "2025-12-31"
