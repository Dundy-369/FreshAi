"""POST /open endpoint."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Request

from app.schemas.models import OpenRequest, OpenResponse
from app.services.extraction import open_url_slice
from app.utils.source_validator import is_valid_http_url

router = APIRouter()


@router.post("/open", response_model=OpenResponse)
async def open_slice(payload: OpenRequest, request: Request) -> OpenResponse:
    """Return content of the requested slice_id with date and warnings."""
    from app.main import EngineError

    if not is_valid_http_url(payload.url):
        raise EngineError("unsupported", "URL must use http or https scheme.", status_code=400)

    fetcher = request.app.state.fetcher
    try:
        response, target, page = await open_url_slice(fetcher, payload)
    except httpx.TimeoutException as exc:
        raise EngineError("internal", f"Timed out fetching target URL: {exc}", status_code=504) from exc
    except httpx.HTTPError as exc:
        raise EngineError("blocked", f"Failed to fetch target URL: {type(exc).__name__}", status_code=502) from exc

    if page.status_code == 404:
        raise EngineError("not_found", "Target URL returned 404 Not Found.", status_code=404)
    if target is None:
        raise EngineError("not_found", "No such slice.", status_code=404)

    return response
