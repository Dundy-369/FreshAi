"""FastAPI application factory, exception handling, and byte-limit enforcement."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.routes import find, inspect, open as open_route
from app.schemas.models import ErrorCode, ErrorDetail, ErrorResponse
from app.services.change_detector import ChangeDetector
from app.services.fetcher import PageFetcher


class EngineError(Exception):
    """Domain error mapped cleanly to the agent-search/1 error schema."""

    def __init__(self, code: ErrorCode, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@asynccontextmanager
async def lifespan(app: FastAPI):
    fetcher = PageFetcher()
    await fetcher.start()
    app.state.fetcher = fetcher
    app.state.change_detector = ChangeDetector()
    try:
        yield
    finally:
        await fetcher.close()


def create_app() -> FastAPI:
    """Build and configure the FreshFind AI FastAPI application."""
    app = FastAPI(
        title="FreshFind AI",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(EngineError)
    async def engine_error_handler(_request: Request, exc: EngineError) -> JSONResponse:
        payload = ErrorResponse(error=ErrorDetail(code=exc.code, message=exc.message))
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        is_contract_error = any("contract" in err.get("loc", ()) for err in errors)
        code: ErrorCode = "unsupported" if is_contract_error else "internal"
        detail = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
            for err in errors[:3]
        )
        payload = ErrorResponse(error=ErrorDetail(code=code, message=detail or "Invalid request"))
        return JSONResponse(status_code=400, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        payload = ErrorResponse(
            error=ErrorDetail(code="internal", message=f"Internal error: {type(exc).__name__}")
        )
        return JSONResponse(status_code=500, content=payload.model_dump())

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    if frontend_dir.is_dir():
        app.mount("/frontend", StaticFiles(directory=str(frontend_dir)), name="frontend")

    @app.get("/", response_class=HTMLResponse)
    @app.get("/demo", response_class=HTMLResponse)
    async def demo_ui() -> HTMLResponse:
        index_file = frontend_dir / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>FreshFind AI</h1><p>Frontend UI missing.</p>", status_code=404)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    trace_path = os.environ.get("FRESH_TRACE_PATH", "").strip()
    if trace_path:
        @app.middleware("http")
        async def trace_middleware(request: Request, call_next):
            raw_req = await request.body()
            t0 = time.monotonic()
            response = await call_next(request)
            elapsed_ms = round((time.monotonic() - t0) * 1000)
            try:
                req_obj = json.loads(raw_req.decode("utf-8", errors="replace")) if raw_req else {}
                if isinstance(req_obj, dict):
                    req_obj.pop("account", None)
            except Exception:
                req_obj = {"raw_len": len(raw_req)}

            resp_body = b""
            async for chunk in response.body_iterator:
                resp_body += chunk
            try:
                resp_obj = json.loads(resp_body.decode("utf-8", errors="replace"))
                if isinstance(resp_obj, dict):
                    if "results" in resp_obj:
                        summary = {"results": [(r.get("url"), r.get("title", "")[:60], r.get("date"), r.get("trust")) for r in resp_obj["results"][:5]]}
                    elif "outline" in resp_obj:
                        summary = {"outline_count": len(resp_obj["outline"]), "top_slices": [(s.get("slice_id"), s.get("kind"), s.get("title", "")[:60]) for s in resp_obj["outline"][:8]], "warnings": resp_obj.get("warnings")}
                    elif "content" in resp_obj:
                        summary = {"slice_id": resp_obj.get("slice_id"), "content_len": len(resp_obj.get("content", "")), "content_preview": resp_obj.get("content", "")[:220], "date": resp_obj.get("date"), "warnings": resp_obj.get("warnings")}
                    else:
                        summary = resp_obj
                else:
                    summary = {"raw": str(resp_obj)[:200]}
            except Exception:
                summary = {"raw_len": len(resp_body)}

            entry = {"path": request.url.path, "status": response.status_code, "ms": elapsed_ms, "req": req_obj, "resp": summary}
            with open(trace_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

            from starlette.responses import Response
            return Response(content=resp_body, status_code=response.status_code, headers=dict(response.headers), media_type=response.media_type)

    app.include_router(find.router)
    app.include_router(inspect.router)
    app.include_router(open_route.router)
    return app


app = create_app()
