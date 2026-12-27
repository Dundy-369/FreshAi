"""POST /inspect endpoint."""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Request

from app.schemas.models import InspectRequest, InspectResponse
from app.services.extraction import inspect_url
from app.utils.source_validator import is_valid_http_url

router = APIRouter()


@router.post("/inspect", response_model=InspectResponse)
async def inspect_page(payload: InspectRequest, request: Request) -> InspectResponse:
    """Inspect a webpage into addressable slices with metadata and warnings."""
    from app.main import EngineError

    if not is_valid_http_url(payload.url):
        raise EngineError("unsupported", "URL must use http or https scheme.", status_code=400)

    fetcher = request.app.state.fetcher
    change_detector = request.app.state.change_detector
    try:
        response, _page = await inspect_url(fetcher, change_detector, payload)
    except httpx.TimeoutException as exc:
        raise EngineError("internal", f"Timed out fetching target URL: {exc}", status_code=504) from exc
    except httpx.HTTPError as exc:
        raise EngineError("blocked", f"Failed to fetch target URL: {type(exc).__name__}", status_code=502) from exc

    return response
