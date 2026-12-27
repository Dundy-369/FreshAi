"""POST /find endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas.models import FindRequest, FindResponse, json_byte_size
from app.services.search import discover_sources

router = APIRouter()
FIND_MAX_BYTES = 64000


@router.post("/find", response_model=FindResponse)
async def find_sources(payload: FindRequest, request: Request) -> FindResponse:
    """Discover and rank relevant, fresh, authoritative candidate sources."""
    fetcher = request.app.state.fetcher
    results = await discover_sources(fetcher, payload)
    resp = FindResponse(results=results[:10])
    while json_byte_size(resp) > FIND_MAX_BYTES and len(resp.results) > 1:
        resp.results.pop()
    return resp
