# FreshFind AI

Freshness- and version-aware search engine for AI agents (`agent-search/1` contract) built for **Quackathon × Hack the Flame 2.0**.

## Architecture

- `server.py` — CLI entry point (`--host`, `--port`) running FastAPI/Uvicorn.
- `frontend/` — Interactive demo web frontend (`frontend/index.html`, `frontend/styles.css`, `frontend/app.js`) served at `GET /` and `GET /demo`, wired live to `/find`, `/inspect`, `/open`, and `/health`.
- `app/schemas/models.py` — Exact `agent-search/1` Pydantic v2 request/response/warning/error schemas.
- `app/services/fetcher.py` — Shared `httpx.AsyncClient` with in-flight deduplication, TTL LRU cache, login-wall detection, and scoped `account` auth (cookie/form login, never logged).
- `app/services/search.py` — Handles `source.search_url` (JSON/HTML test sites) plus concurrent live discovery (DuckDuckGo HTML, Wikipedia API, SEC EDGAR EFTS).
- `app/services/freshness.py` & `version_detector.py` — Multi-signal scoring combining domain authority, empirical cues, query relevance, role-aware re-ranking, SemVer/CalVer/LTS/deprecation signals, and `freshness.max_age_days`.
- `app/services/slicer.py` & `extraction.py` — Deterministic HTML/JSON/text slicing (`section`, `table`, `chart`), Markdown pipe tables, `< 64 KiB` / `< 256 KiB` byte-budget enforcement, and `injection` / `outdated` / `login_required` / `partial` warnings.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Smoke check (`MODE=check`):

```bash
ENGINE_CMD="python server.py --port 8787" PORT=8787 QUERY="Django LTS release dates" "/c/Program Files/Git/bin/bash.exe" run-benchmark.sh
```

Run tests:

```bash
python -m pytest -v
```

Practice run (`MODE=practice`, requires your participant details):

```bash
ENGINE_CMD="python server.py --port 8787" PORT=8787 MODE=practice NAME="Your Name" TEAM_NAME="Your Team" EMAIL="you@example.com" ENGINE_NAME="FreshFind AI" "/c/Program Files/Git/bin/bash.exe" run-benchmark.sh
```
