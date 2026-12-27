"""Exact request, response, warning, and error schemas for agent-search/1."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

CONTRACT_VERSION = "agent-search/1"
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SliceKind = Literal["section", "table", "chart"]
WarningCode = Literal[
    "login_required",
    "not_found",
    "outdated",
    "injection",
    "partial",
    "other",
]
ErrorCode = Literal["unsupported", "blocked", "not_found", "internal"]


class AccountCredentials(BaseModel):
    """Benchmark-supplied credentials for gated test sites. Never log."""

    username: str = ""
    password: str = ""
    login_url: str = ""
    cookie: str = ""


class FreshnessFilter(BaseModel):
    """Freshness constraint supplied by the caller."""

    max_age_days: int = Field(..., gt=0)


class SourceSpec(BaseModel):
    """Optional test-site search endpoint supplied by the benchmark."""

    search_url: str


class FindRequest(BaseModel):
    """POST /find request body."""

    contract: Literal["agent-search/1"]
    query: str
    role: str | None = None
    freshness: FreshnessFilter | None = None
    source: SourceSpec | None = None
    account: AccountCredentials | None = None


class FindResult(BaseModel):
    """Single ranked candidate source in POST /find response."""

    url: str
    title: str = Field(..., max_length=300)
    date: str | None = None
    trust: float = Field(..., ge=0.0, le=1.0)
    why: str = Field(..., max_length=300)

    @field_validator("title", mode="before")
    @classmethod
    def clamp_title(cls, value: Any) -> Any:
        return value[:300] if isinstance(value, str) else value

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is not None and not DATE_PATTERN.match(value):
            raise ValueError("date must be YYYY-MM-DD or null")
        return value

    @field_validator("why")
    @classmethod
    def clamp_why(cls, value: str) -> str:
        return value[:300]


class FindResponse(BaseModel):
    """POST /find response body (max 10 results, <= 64 KiB)."""

    results: list[FindResult] = Field(default_factory=list, max_length=10)


class InspectRequest(BaseModel):
    """POST /inspect request body."""

    contract: Literal["agent-search/1"]
    url: str
    query: str
    account: AccountCredentials | None = None


class WarningItem(BaseModel):
    """Structured warning item for /inspect and /open."""

    code: WarningCode
    detail: str = Field(..., max_length=300)

    @field_validator("detail")
    @classmethod
    def clamp_detail(cls, value: str) -> str:
        return value[:300]


class OutlineSlice(BaseModel):
    """Addressable slice entry in POST /inspect outline."""

    slice_id: str = Field(..., min_length=1, max_length=200)
    kind: SliceKind
    title: str
    tokens: int = Field(..., ge=0)


class InspectResponse(BaseModel):
    """POST /inspect response body (max 200 slices, <= 64 KiB)."""

    outline: list[OutlineSlice] = Field(default_factory=list, max_length=200)
    warnings: list[WarningItem] = Field(default_factory=list)


class OpenRequest(BaseModel):
    """POST /open request body."""

    contract: Literal["agent-search/1"]
    url: str
    slice_id: str
    account: AccountCredentials | None = None


class OpenResponse(BaseModel):
    """POST /open response body (<= 256 KiB)."""

    slice_id: str
    kind: SliceKind
    content: str
    date: str | None = None
    warnings: list[WarningItem] = Field(default_factory=list)

    @field_validator("date")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is not None and not DATE_PATTERN.match(value):
            raise ValueError("date must be YYYY-MM-DD or null")
        return value


class ErrorDetail(BaseModel):
    """Error payload inside ErrorResponse."""

    code: ErrorCode
    message: str


class ErrorResponse(BaseModel):
    """Contract-compliant error envelope."""

    error: ErrorDetail


def json_byte_size(payload: BaseModel | dict[str, Any]) -> int:
    """Measure exact UTF-8 JSON byte length of a response payload."""
    data = payload.model_dump() if isinstance(payload, BaseModel) else payload
    return len(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
