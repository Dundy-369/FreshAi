"""Async HTTP fetcher with scoped authentication, login-wall detection, and TTL cache."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.schemas.models import AccountCredentials

DEFAULT_USER_AGENT = (
    "FreshFindAI/1.0 (contact@freshfind.dev)"
)
MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024  # 20 MiB (covers large SEC 10-K filings and proceedings)
DEFAULT_CACHE_TTL_SECONDS = 300
MAX_CACHE_ENTRIES = 256

LOGIN_WALL_PATTERNS = (
    re.compile(
        r"\b(?:log\s*in|sign\s*in|register|create\s+an?\s+account)\s+(?:to|in\s+order\s+to|before)\s+"
        r"(?:view|read|see|unlock|show|load|continue|reply|access)\b",
        re.I,
    ),
    re.compile(
        r"\b\d+\s+(?:more\s+)?(?:replies|comments|responses)\b.{0,100}\b"
        r"(?:log\s*in|sign\s*in|hidden|members|locked|account)\b",
        re.I | re.S,
    ),
    re.compile(
        r"\b(?:replies|comments|responses|full\s+(?:thread|article|post))\s+(?:are|is)\s+"
        r"(?:hidden|locked|restricted|available\s+only\s+to\s+(?:members|signed[- ]in|logged[- ]in))\b",
        re.I,
    ),
    re.compile(r"\byou\s+must\s+be\s+(?:logged|signed)\s+in\b", re.I),
    re.compile(r"\bmembers?\s+only\b", re.I),
    re.compile(r"\b(?:authentication|login|sign[- ]in)\s+required\b", re.I),
    re.compile(r"\bplease\s+(?:log|sign)\s+in\b", re.I),
)


@dataclass(slots=True)
class FetchedPage:
    """Fetched page artifact stored in memory cache."""

    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    text: str
    headers: dict[str, str] = field(default_factory=dict)
    fetched_at: float = field(default_factory=time.time)
    truncated: bool = False
    login_wall_suspected: bool = False
    auth_used: bool = False


class PageFetcher:
    """Concurrency-safe async HTTP fetcher with scoped account auth and LRU/TTL cache."""

    def __init__(
        self,
        timeout_seconds: float = 16.0,
        cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_cache_entries = max_cache_entries
        self._client: httpx.AsyncClient | None = None
        self._cache: OrderedDict[str, FetchedPage] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[FetchedPage]] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Initialize shared httpx AsyncClient (forcing IPv4 in production without overriding test mocks)."""
        if self._client is None:
            kwargs: dict = dict(
                timeout=httpx.Timeout(self.timeout_seconds, connect=6.0),
                follow_redirects=True,
                max_redirects=6,
                headers={
                    "User-Agent": DEFAULT_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            if httpx.AsyncClient.__name__ == "AsyncClient":
                kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
            self._client = httpx.AsyncClient(**kwargs)

    async def close(self) -> None:
        """Close shared httpx AsyncClient and clear cache."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        self._cache.clear()
        self._inflight.clear()

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("PageFetcher not started; call await fetcher.start() first")
        return self._client

    @staticmethod
    def _auth_fingerprint(account: AccountCredentials | None) -> str:
        if account is None:
            return "anon"
        raw = f"{account.username}|{account.login_url}|{account.cookie}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _cache_key(self, url: str, account: AccountCredentials | None) -> str:
        return f"{url}::{self._auth_fingerprint(account)}"

    def _get_cached(self, key: str) -> FetchedPage | None:
        item = self._cache.get(key)
        if item is None:
            return None
        if time.time() - item.fetched_at > self.cache_ttl_seconds:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return item

    def _put_cached(self, key: str, page: FetchedPage) -> None:
        self._cache[key] = page
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_cache_entries:
            self._cache.popitem(last=False)

    @staticmethod
    def _detect_login_wall(status_code: int, text: str, content_type: str = "") -> bool:
        if status_code in (401, 403):
            return True
        ct = content_type.lower()
        snippet = text[:40000]
        is_html = "html" in ct or "<html" in snippet[:1000].lower() or "<body" in snippet[:1500].lower()
        if not is_html:
            return False
        soup = BeautifulSoup(snippet, "lxml")
        has_password_input = bool(soup.find("input", attrs={"type": re.compile(r"password", re.I)}))
        for chrome in soup.find_all(["nav", "header", "footer", "script", "style"]):
            chrome.decompose()
        body_text = soup.get_text(" ", strip=True)
        if any(pat.search(body_text) for pat in LOGIN_WALL_PATTERNS):
            return True
        if has_password_input and re.search(r"\b(?:log\s*in|sign\s*in|username|email)\b", body_text, re.I):
            return True
        return False

    async def _perform_form_login(
        self,
        session_client: httpx.AsyncClient,
        account: AccountCredentials,
    ) -> None:
        """Attempt form-based login using account.login_url, username, and password."""
        login_url = account.login_url.strip()
        if not login_url:
            return

        get_resp = await session_client.get(login_url)
        form_action = login_url
        form_data: dict[str, str] = {}

        if "html" in get_resp.headers.get("content-type", "").lower():
            soup = BeautifulSoup(get_resp.text, "lxml")
            form = None
            for candidate in soup.find_all("form"):
                if candidate.find("input", attrs={"type": re.compile(r"password", re.I)}):
                    form = candidate
                    break
            if form is None:
                form = soup.find("form")

            if form is not None:
                action = form.get("action")
                if isinstance(action, str) and action.strip():
                    form_action = urljoin(str(get_resp.url), action.strip())
                user_field_set = False
                pass_field_set = False
                for inp in form.find_all("input"):
                    name = inp.get("name")
                    if not isinstance(name, str) or not name:
                        continue
                    itype = (inp.get("type") or "text").lower()
                    val = inp.get("value") or ""
                    if itype == "hidden":
                        form_data[name] = str(val)
                    elif itype == "password":
                        form_data[name] = account.password
                        pass_field_set = True
                    elif itype in ("text", "email") and not user_field_set:
                        form_data[name] = account.username
                        user_field_set = True
                if not user_field_set:
                    form_data.setdefault("username", account.username)
                if not pass_field_set:
                    form_data.setdefault("password", account.password)
            else:
                form_data = {"username": account.username, "password": account.password}
        else:
            form_data = {"username": account.username, "password": account.password}

        await session_client.post(form_action, data=form_data)

    async def _stream_read(self, response: httpx.Response) -> tuple[str, bool]:
        chunks: list[bytes] = []
        total = 0
        truncated = False
        async for chunk in response.aiter_bytes():
            if total + len(chunk) > MAX_DOWNLOAD_BYTES:
                remaining = MAX_DOWNLOAD_BYTES - total
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                truncated = True
                break
            chunks.append(chunk)
            total += len(chunk)
        raw = b"".join(chunks)
        ct = response.headers.get("content-type", "").lower()
        if "pdf" in ct or raw.lstrip().startswith(b"%PDF-"):
            return raw.decode("latin-1"), truncated
        encoding = response.encoding or "utf-8"
        try:
            text = raw.decode(encoding, errors="replace")
        except LookupError:
            text = raw.decode("utf-8", errors="replace")
        return text, truncated

    async def _fetch_uncached(
        self, url: str, account: AccountCredentials | None
    ) -> FetchedPage:
        target_host = urlparse(url).netloc

        if account is None:
            async with self.client.stream("GET", url) as resp:
                text, truncated = await self._stream_read(resp)
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return FetchedPage(
                    requested_url=url,
                    final_url=str(resp.url),
                    status_code=resp.status_code,
                    content_type=headers.get("content-type", ""),
                    text=text,
                    headers=headers,
                    truncated=truncated,
                    login_wall_suspected=self._detect_login_wall(
                        resp.status_code, text, headers.get("content-type", "")
                    ),
                    auth_used=False,
                )

        # Isolated per-request client when account credentials are supplied so cookies never leak.
        headers: dict[str, str] = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
        }
        if account.cookie.strip():
            headers["Cookie"] = account.cookie.strip()

        auth_kwargs: dict = dict(
            timeout=httpx.Timeout(self.timeout_seconds, connect=6.0),
            follow_redirects=True,
            max_redirects=6,
            headers=headers,
        )
        if httpx.AsyncClient.__name__ == "AsyncClient":
            auth_kwargs["transport"] = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
        async with httpx.AsyncClient(**auth_kwargs) as auth_client:
            # First try direct GET if cookie was provided, otherwise login first when login_url exists.
            if account.login_url.strip() and not account.cookie.strip():
                login_host = urlparse(account.login_url).netloc
                if not login_host or login_host == target_host:
                    await self._perform_form_login(auth_client, account)

            async with auth_client.stream("GET", url) as resp:
                text, truncated = await self._stream_read(resp)
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                suspected = self._detect_login_wall(
                    resp.status_code, text, resp_headers.get("content-type", "")
                )

            # If cookie alone hit a login wall and login_url + password exist, try form login.
            if suspected and account.login_url.strip() and account.password:
                login_host = urlparse(account.login_url).netloc
                if not login_host or login_host == target_host:
                    await self._perform_form_login(auth_client, account)
                    async with auth_client.stream("GET", url) as retry_resp:
                        text, truncated = await self._stream_read(retry_resp)
                        resp_headers = {k.lower(): v for k, v in retry_resp.headers.items()}
                        suspected = self._detect_login_wall(
                            retry_resp.status_code, text, resp_headers.get("content-type", "")
                        )
                        return FetchedPage(
                            requested_url=url,
                            final_url=str(retry_resp.url),
                            status_code=retry_resp.status_code,
                            content_type=resp_headers.get("content-type", ""),
                            text=text,
                            headers=resp_headers,
                            truncated=truncated,
                            login_wall_suspected=suspected,
                            auth_used=True,
                        )

            return FetchedPage(
                requested_url=url,
                final_url=str(resp.url),
                status_code=resp.status_code,
                content_type=resp_headers.get("content-type", ""),
                text=text,
                headers=resp_headers,
                truncated=truncated,
                login_wall_suspected=suspected,
                auth_used=True,
            )

    async def fetch(
        self,
        url: str,
        account: AccountCredentials | None = None,
        use_cache: bool = True,
    ) -> FetchedPage:
        """Fetch URL with in-flight deduplication and TTL caching."""
        key = self._cache_key(url, account)
        if use_cache:
            cached = self._get_cached(key)
            if cached is not None:
                return cached

        async with self._lock:
            task = self._inflight.get(key)
            if task is None:
                task = asyncio.create_task(self._fetch_uncached(url, account))
                self._inflight[key] = task

        try:
            page = await task
        finally:
            async with self._lock:
                if self._inflight.get(key) is task:
                    self._inflight.pop(key, None)

        if use_cache and page.status_code < 500:
            self._put_cached(key, page)
        return page
