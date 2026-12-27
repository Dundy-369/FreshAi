"""End-to-end FastAPI contract tests for /find, /inspect, /open, auth, and errors."""

from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas.models import CONTRACT_VERSION, json_byte_size


def _build_mock_target_app() -> FastAPI:
    site = FastAPI()

    @site.get("/search")
    async def site_search(q: str = ""):
        return JSONResponse(
            {
                "results": [
                    {
                        "url": "/policy/brindle",
                        "title": f"Brindle County Deposit Rules ({q})",
                        "date": "2026-12-01",
                        "snippet": "Amended deposit limit is 5 weeks effective 15 December 2026.",
                    }
                ]
            }
        )

    @site.get("/policy/brindle")
    async def policy_page():
        return HTMLResponse(
            """
            <html>
              <head>
                <title>Brindle County Tenancy</title>
                <meta property="article:modified_time" content="2026-12-01" />
              </head>
              <body>
                <h1>Deposit Limit</h1>
                <p>The maximum deposit for a furnished flat is 5 weeks of rent as of 15 December 2026.</p>
                <table>
                  <tr><th>Flat Type</th><th>Max Weeks</th></tr>
                  <tr><td>Furnished</td><td>5</td></tr>
                </table>
              </body>
            </html>
            """
        )

    @site.get("/login")
    async def login_form():
        return HTMLResponse(
            '<form method="post" action="/login"><input name="username"/><input type="password" name="password"/></form>'
        )

    @site.post("/login")
    async def do_login(request: Request):
        body = (await request.body()).decode("utf-8")
        form = parse_qs(body)
        resp = HTMLResponse("Logged in")
        if form.get("username", [""])[0] == "alice" and form.get("password", [""])[0] == "secret":
            resp.set_cookie("session", "ok")
        return resp

    @site.get("/forum")
    async def forum_page(request: Request):
        if request.cookies.get("session") == "ok":
            return HTMLResponse(
                "<h1>Pump trips after 20 minutes</h1><p>Fix: replace thermal relay.</p>"
            )
        return HTMLResponse(
            "<h1>Pump trips after 20 minutes</h1><p>Please log in to view 14 replies.</p><input type='password'/>"
        )

    return site


@pytest.mark.asyncio
async def test_full_contract_flow_with_mock_site(monkeypatch):
    mock_site = _build_mock_target_app()
    transport = httpx.ASGITransport(app=mock_site)

    app = create_app()
    with TestClient(app) as client:
        # Patch PageFetcher's underlying httpx clients to route to mock_site ASGI transport
        fetcher = app.state.fetcher
        await fetcher.close()
        fetcher._client = httpx.AsyncClient(transport=transport, base_url="https://mock.sites.hack.produck.dev")

        # 1. /find with source.search_url
        r_find = client.post(
            "/find",
            json={
                "contract": CONTRACT_VERSION,
                "query": "Brindle County deposit limit",
                "role": None,
                "freshness": None,
                "source": {"search_url": "https://mock.sites.hack.produck.dev/search"},
            },
        )
        assert r_find.status_code == 200
        find_data = r_find.json()
        assert json_byte_size(find_data) <= 65536
        assert len(find_data["results"]) == 1
        target_url = find_data["results"][0]["url"]
        assert target_url == "https://mock.sites.hack.produck.dev/policy/brindle"

        # 2. /inspect
        r_insp = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": target_url,
                "query": "Brindle County deposit limit",
            },
        )
        assert r_insp.status_code == 200
        insp_data = r_insp.json()
        assert json_byte_size(insp_data) <= 65536
        assert len(insp_data["outline"]) >= 2
        table_slice = next(s for s in insp_data["outline"] if s["kind"] == "table")

        # 3. /open
        r_open = client.post(
            "/open",
            json={
                "contract": CONTRACT_VERSION,
                "url": target_url,
                "slice_id": table_slice["slice_id"],
            },
        )
        assert r_open.status_code == 200
        open_data = r_open.json()
        assert json_byte_size(open_data) <= 262144
        assert open_data["slice_id"] == table_slice["slice_id"]
        assert open_data["date"] == "2026-12-01"
        assert "Furnished" in open_data["content"]

        # 4. /open missing slice -> exact contract error shape
        r_missing = client.post(
            "/open",
            json={
                "contract": CONTRACT_VERSION,
                "url": target_url,
                "slice_id": "nonexistent-slice",
            },
        )
        assert r_missing.status_code == 404
        assert r_missing.json()["error"]["code"] == "not_found"

        # 5. Unsupported contract -> unsupported error code
        r_bad = client.post(
            "/find",
            json={
                "contract": "wrong/0",
                "query": "test",
                "role": None,
                "freshness": None,
            },
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["code"] == "unsupported"

        # 6. Soft-200 login wall without account -> login_required warning
        r_wall = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/forum",
                "query": "Pump trips after 20 minutes",
            },
        )
        assert r_wall.status_code == 200
        wall_data = r_wall.json()
        assert any(w["code"] == "login_required" for w in wall_data["warnings"])


@pytest.mark.asyncio
async def test_authenticated_form_login_and_cookie_isolation(monkeypatch):
    mock_site = _build_mock_target_app()
    transport = httpx.ASGITransport(app=mock_site)
    real_async_client = httpx.AsyncClient

    def _patched_async_client(*args, **kwargs):
        kwargs.setdefault("transport", transport)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("app.services.fetcher.httpx.AsyncClient", _patched_async_client)

    app = create_app()
    with TestClient(app) as client:
        account = {
            "username": "alice",
            "password": "secret",
            "login_url": "https://mock.sites.hack.produck.dev/login",
        }
        r_insp = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/forum",
                "query": "Pump trips fix",
                "account": account,
            },
        )
        assert r_insp.status_code == 200
        insp_data = r_insp.json()
        assert not any(w["code"] == "login_required" for w in insp_data["warnings"])
        slice_id = insp_data["outline"][0]["slice_id"]

        r_open = client.post(
            "/open",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/forum",
                "slice_id": slice_id,
                "account": account,
            },
        )
        assert r_open.status_code == 200
        assert "replace thermal relay" in r_open.json()["content"]

        # Anonymous request must not inherit authenticated session cookies
        r_anon = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/forum",
                "query": "Pump trips fix",
            },
        )
        assert r_anon.status_code == 200
        assert any(w["code"] == "login_required" for w in r_anon.json()["warnings"])


@pytest.mark.asyncio
async def test_find_clamps_oversized_title_and_truncation_warnings():
    site = FastAPI()
    long_title = "T" * 1000
    huge_paragraph = "word " * 70000  # > 258 KiB single slice
    many_sections = "\n".join(
        f"<h2>Section {i}</h2><p>Body paragraph number {i}.</p>" for i in range(210)
    )

    @site.get("/search")
    async def site_search(q: str = ""):
        return JSONResponse(
            {
                "results": [
                    {
                        "url": f"/doc/{i}",
                        "title": long_title if i == 0 else f"Result {i}",
                        "date": "2026-12-01",
                        "snippet": "Test snippet " * 20,
                    }
                    for i in range(10)
                ]
            }
        )

    @site.get("/huge-slice")
    async def huge_slice():
        return HTMLResponse(f"<html><body><h1>Huge</h1><p>{huge_paragraph}</p></body></html>")

    @site.get("/many-slices")
    async def many_slices():
        return HTMLResponse(f"<html><body>{many_sections}</body></html>")

    transport = httpx.ASGITransport(app=site)
    app = create_app()
    with TestClient(app) as client:
        fetcher = app.state.fetcher
        await fetcher.close()
        fetcher._client = httpx.AsyncClient(
            transport=transport, base_url="https://mock.sites.hack.produck.dev"
        )

        r_find = client.post(
            "/find",
            json={
                "contract": CONTRACT_VERSION,
                "query": "Result",
                "source": {"search_url": "https://mock.sites.hack.produck.dev/search"},
            },
        )
        assert r_find.status_code == 200
        find_data = r_find.json()
        assert json_byte_size(find_data) <= 65536
        assert all(len(item["title"]) <= 300 for item in find_data["results"])

        # /inspect trims >MAX_OUTLINE_SLICES and emits partial warning
        from app.services.slicer import MAX_OUTLINE_SLICES
        r_many = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/many-slices",
                "query": "Section 1",
            },
        )
        assert r_many.status_code == 200
        many_data = r_many.json()
        assert len(many_data["outline"]) == MAX_OUTLINE_SLICES
        assert any(w["code"] == "partial" for w in many_data["warnings"])

        # /open stays within 256 KiB on oversized single-line content and emits partial warning
        r_huge_insp = client.post(
            "/inspect",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/huge-slice",
                "query": "Huge",
            },
        )
        huge_sid = r_huge_insp.json()["outline"][0]["slice_id"]
        # Use open_url_slice via POST /open on an oversized single slice:
        # slicer splits >14000 chars across parts, so test a single huge >260 KiB line via slicer or open
        r_huge_open = client.post(
            "/open",
            json={
                "contract": CONTRACT_VERSION,
                "url": "https://mock.sites.hack.produck.dev/huge-slice",
                "slice_id": huge_sid,
            },
        )
        assert r_huge_open.status_code == 200
        assert json_byte_size(r_huge_open.json()) <= 262144
