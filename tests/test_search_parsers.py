"""Unit tests for SEC EDGAR, Wikipedia parsing, and legal trigger matching."""

from __future__ import annotations

import json

import pytest

from app.services.fetcher import FetchedPage
from app.services.search import LEGAL_TRIGGER_RE, _search_sec_edgar, _search_wikipedia


class _MockFetcher:
    def __init__(self, responses: dict[str, FetchedPage]) -> None:
        self.responses = responses

    async def fetch(self, url: str, account=None, use_cache: bool = True) -> FetchedPage:
        return self.responses[url]


@pytest.mark.asyncio
async def test_wikipedia_search_url_encoding():
    payload = {
        "query": {
            "search": [
                {
                    "title": "C# (programming language)",
                    "snippet": "<span>C#</span> is a general-purpose language.",
                    "timestamp": "2026-11-10T12:00:00Z",
                },
                {
                    "title": "AT&T",
                    "snippet": "American telecommunications company.",
                    "timestamp": "2026-10-05T08:30:00Z",
                },
            ]
        }
    }

    class _WikiFetcher:
        async def fetch(self, url: str, account=None, use_cache: bool = True) -> FetchedPage:
            return FetchedPage(
                requested_url=url,
                final_url=url,
                status_code=200,
                content_type="application/json",
                text=json.dumps(payload),
            )

    results = await _search_wikipedia(_WikiFetcher(), "C# and AT&T")
    assert len(results) == 2
    assert results[0].url == "https://en.wikipedia.org/wiki/C%23_(programming_language)"
    assert results[0].date == "2026-11-10"
    assert results[1].url == "https://en.wikipedia.org/wiki/AT%26T"
    assert results[1].date == "2026-10-05"


@pytest.mark.asyncio
async def test_sec_edgar_search_resolves_10k_filing():
    tickers = {
        "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        "1": {"cik_str": 789019, "ticker": "MSFT", "title": "MICROSOFT CORP"},
    }
    submissions = {
        "filings": {
            "recent": {
                "form": ["10-Q", "10-K", "10-K"],
                "reportDate": ["2024-06-29", "2023-09-30", "2022-09-24"],
                "filingDate": ["2024-08-02", "2023-11-03", "2022-10-28"],
                "accessionNumber": [
                    "0000320193-24-000081",
                    "0000320193-23-000106",
                    "0000320193-22-000108",
                ],
                "primaryDocument": ["aapl-20240629.htm", "aapl-20230930.htm", "aapl-20220924.htm"],
            },
            "files": [],
        }
    }
    fetcher = _MockFetcher(
        {
            "https://www.sec.gov/files/company_tickers.json": FetchedPage(
                requested_url="https://www.sec.gov/files/company_tickers.json",
                final_url="https://www.sec.gov/files/company_tickers.json",
                status_code=200,
                content_type="application/json",
                text=json.dumps(tickers),
            ),
            "https://data.sec.gov/submissions/CIK0000320193.json": FetchedPage(
                requested_url="https://data.sec.gov/submissions/CIK0000320193.json",
                final_url="https://data.sec.gov/submissions/CIK0000320193.json",
                status_code=200,
                content_type="application/json",
                text=json.dumps(submissions),
            ),
        }
    )

    results = await _search_sec_edgar(
        fetcher, "Apple consolidated balance sheet total assets 2023 10-K"
    )
    assert len(results) == 1
    assert (
        results[0].url
        == "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm"
    )
    assert results[0].date == "2023-11-03"


def test_legal_trigger_regex_precision():
    assert LEGAL_TRIGGER_RE.search("Roe v. Wade")
    assert LEGAL_TRIGGER_RE.search("410 U.S. 113")
    assert LEGAL_TRIGGER_RE.search("123 F.3d 456")
    assert LEGAL_TRIGGER_RE.search("9th Cir. en banc")
    assert LEGAL_TRIGGER_RE.search("Supreme Court dissenting opinion")

    assert not LEGAL_TRIGGER_RE.search("Python 3.12 v. 3.13")
    assert not LEGAL_TRIGGER_RE.search("my opinion on React hooks")
    assert not LEGAL_TRIGGER_RE.search("brief guide to FastAPI")
    assert not LEGAL_TRIGGER_RE.search("quarterly tax filing checklist")
