"""Reusable hardened HTTP/1.1 keep-alive transport and circuit breaker.

Pure Python 3.11+ standard library implementation with zero external dependencies.
Shared by OpenAI-compatible (:class:`thinking_to.translator.Translator`),
DeepL (:class:`thinking_to.deepl_translator.DeepLTranslator`), and Google Gemini
(:class:`thinking_to.gemini_translator.GeminiTranslator`) translation clients.

Key reliability features:
- Thread-local HTTP/1.1 keep-alive connection pool keyed by ``(scheme, host, port)``
  tracked via ``weakref.WeakSet`` with ``__del__`` cleanup and thread-safe
  ``close()`` across all threads.
- Transparent 1-time reconnect+retry on stale keep-alive socket errors
  (:data:`STALE_KEEPALIVE_EXC`).
- HTTP/HTTPS proxy support via ``urllib.request.getproxies()`` (with
  ``HTTPSConnection.set_tunnel`` for HTTPS targets and ``proxy_bypass_environment``
  for ``no_proxy``).
- Safe HTTP 307/308 redirect handling (up to 2 hops by default, stripping
  ``Authorization``, ``Proxy-Authorization``, ``X-Goog-Api-Key``, and ``Host``
  on cross-origin hops).
- Single wall-clock deadline enforced across retries and redirects, with bounded
  response reads (``max_response_bytes``) for both ``Content-Length`` and chunked
  responses.
- Thread-safe :class:`CircuitBreaker` with failure threshold, cooldown window,
  single concurrent half-open probe, and ``trip_immediately()`` for hard quota
  or payment exhaustion (e.g. HTTP 402 Payment Required, DeepL HTTP 456).
"""

from __future__ import annotations

import base64
import http.client
import socket
import ssl
import threading
import time
import urllib.request
import weakref
from dataclasses import dataclass
from typing import Any, Mapping, Optional
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
DEFAULT_CIRCUIT_BREAKER_THRESHOLD = 3
DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S = 30.0
DEFAULT_PAYMENT_COOLDOWN_S = 120.0
DEFAULT_MAX_REDIRECT_HOPS = 2

_DEFAULT_TIMEOUT_S = 6.0
_ERROR_INSPECT_MAX_BYTES = 4096
_READ_CHUNK_BYTES = 65536

STALE_KEEPALIVE_EXC: tuple[type[BaseException], ...] = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    ssl.SSLEOFError,
    ssl.SSLZeroReturnError,
)

_ConnKey = tuple[str, str, int]  # (scheme, host, port)


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Structured HTTP response returned by :meth:`KeepAliveHttpClient.post`."""

    status: int
    reason: str
    headers: dict[str, str]
    body: bytes
    final_url: str


def decode_error_body(
    raw_bytes: bytes,
    *,
    max_bytes: int = _ERROR_INSPECT_MAX_BYTES,
) -> str:
    """Decode up to ``max_bytes`` of an HTTP error body for inspection."""
    if not raw_bytes:
        return ""
    if max_bytes > 0:
        raw_bytes = raw_bytes[:max_bytes]
    return raw_bytes.decode("utf-8", errors="replace").strip()


def format_error_detail(raw_bytes: bytes, *, max_chars: int = 200) -> str:
    """Best-effort short snippet of an HTTP error body for display/logging."""
    if not raw_bytes:
        return ""
    inspect_bytes = (
        max(_ERROR_INSPECT_MAX_BYTES, max_chars * 4)
        if max_chars > 0
        else _ERROR_INSPECT_MAX_BYTES
    )
    text = decode_error_body(raw_bytes, max_bytes=inspect_bytes)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text


def is_circuit_breaker_status(status: int) -> bool:
    """Return True for HTTP statuses that should count toward circuit-breaker trips."""
    return status in (401, 402, 403, 429) or (500 <= status < 600)


class CircuitBreaker:
    """Thread-safe circuit breaker with threshold, cooldown, and single half-open probe."""

    def __init__(
        self,
        threshold: int = DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
        cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    ) -> None:
        self.threshold = int(threshold)
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._lock = threading.Lock()
        self._failures: int = 0
        self._open_until: float = 0.0
        self._last_error: str = ""
        self._probe_in_flight: bool = False

    @property
    def is_open(self) -> bool:
        """Return True while the breaker is open within its cooldown window."""
        with self._lock:
            if self._open_until <= 0.0:
                return False
            return time.monotonic() < self._open_until

    def check_allowed(self) -> tuple[bool, bool, str]:
        """Check whether a request may proceed.

        Returns ``(allowed, is_probe, open_error)`` where ``is_probe`` is True
        for the single half-open probe allowed after cooldown expiry.
        """
        with self._lock:
            if self._open_until <= 0.0:
                return True, False, ""
            now = time.monotonic()
            if now < self._open_until:
                remaining = max(0.0, self._open_until - now)
                detail = self._last_error or "upstream unavailable"
                return (
                    False,
                    False,
                    f"Circuit breaker open: {detail} (retry in {remaining:.1f}s)",
                )
            if self._probe_in_flight:
                detail = self._last_error or "upstream unavailable"
                return (
                    False,
                    False,
                    f"Circuit breaker open: probe in progress ({detail})",
                )
            self._probe_in_flight = True
            return True, True, ""

    def record_success(self) -> None:
        """Reset failure count, close the circuit, and clear any active probe."""
        with self._lock:
            self._failures = 0
            self._open_until = 0.0
            self._last_error = ""
            self._probe_in_flight = False

    def record_failure(
        self,
        reason: str,
        *,
        is_probe: Optional[bool] = None,
    ) -> None:
        """Record an upstream/transport failure and open the circuit if threshold is met.

        When ``is_probe`` is True (or omitted while a half-open probe is in flight),
        the breaker immediately re-opens for ``cooldown_s`` and releases the probe slot.
        """
        with self._lock:
            effective_probe = self._probe_in_flight if is_probe is None else is_probe
            if self.threshold <= 0:
                if effective_probe:
                    self._probe_in_flight = False
                return
            self._last_error = reason
            if effective_probe:
                self._probe_in_flight = False
                self._open_until = time.monotonic() + self.cooldown_s
                return
            self._failures += 1
            if self._failures >= self.threshold:
                self._open_until = time.monotonic() + self.cooldown_s

    def trip_immediately(
        self,
        reason: str,
        cooldown_s: Optional[float] = None,
    ) -> None:
        """Immediately open the circuit regardless of failure threshold.

        Intended for hard terminal conditions such as quota exhaustion (e.g. DeepL
        HTTP 456) where retrying further requests during the cooldown is futile.
        """
        cd = self.cooldown_s if cooldown_s is None else max(0.0, float(cooldown_s))
        with self._lock:
            self._last_error = reason
            if self.threshold > 0:
                self._failures = max(self._failures + 1, self.threshold)
            else:
                self._failures += 1
            self._probe_in_flight = False
            self._open_until = time.monotonic() + cd

    def release_probe(self) -> None:
        """Release the half-open probe slot without recording success or failure."""
        with self._lock:
            self._probe_in_flight = False


def _safe_close(conn: Optional[http.client.HTTPConnection]) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:
        pass


def _url_origin(url: str) -> _ConnKey:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _proxy_auth_headers(proxy_parts: Any) -> dict[str, str]:
    if proxy_parts.username is None:
        return {}
    user = unquote(proxy_parts.username)
    pwd = unquote(proxy_parts.password or "")
    token = base64.b64encode(f"{user}:{pwd}".encode("utf-8")).decode("ascii")
    return {"Proxy-Authorization": f"Basic {token}"}


def _resolve_proxy(scheme: str, host: str) -> str:
    """Resolve HTTP(S) proxy URL for ``(scheme, host)`` via ``urllib.request.getproxies()``."""
    proxies = urllib.request.getproxies()
    if not proxies:
        return ""
    if urllib.request.proxy_bypass_environment(host, proxies):
        return ""
    candidate = (proxies.get(scheme) or proxies.get("all") or "").strip()
    if not candidate:
        return ""
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    return candidate


def _make_conn(
    scheme: str,
    host: str,
    port: int,
    timeout_s: float,
    proxy_url: str = "",
) -> http.client.HTTPConnection:
    if proxy_url:
        proxy_parts = urlsplit(proxy_url)
        proxy_scheme = proxy_parts.scheme.lower()
        proxy_host = proxy_parts.hostname
        if proxy_scheme not in ("http", "https") or not proxy_host:
            raise ValueError(f"Invalid proxy URL: {proxy_url!r}")
        proxy_port = proxy_parts.port or (443 if proxy_scheme == "https" else 80)
        if scheme == "https":
            conn = http.client.HTTPSConnection(proxy_host, proxy_port, timeout=timeout_s)
            tunnel_headers = _proxy_auth_headers(proxy_parts)
            conn.set_tunnel(host, port, headers=tunnel_headers or None)
            return conn
        if proxy_scheme == "https":
            return http.client.HTTPSConnection(proxy_host, proxy_port, timeout=timeout_s)
        return http.client.HTTPConnection(proxy_host, proxy_port, timeout=timeout_s)

    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout_s)
    return http.client.HTTPConnection(host, port, timeout=timeout_s)


def _remaining_timeout(deadline: float, total_timeout_s: float) -> float:
    remaining = deadline - time.perf_counter()
    if remaining <= 0.0:
        raise TimeoutError(f"Request timed out after {total_timeout_s}s")
    return remaining


def _read_bounded_body(
    response: http.client.HTTPResponse,
    max_bytes: int,
    deadline: float,
    total_timeout_s: float,
) -> bytes:
    """Read an HTTP response body bounded by ``max_bytes`` and ``deadline``."""
    cl_header = response.getheader("Content-Length")
    if cl_header is not None and max_bytes > 0:
        try:
            declared = int(cl_header.strip())
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ValueError(
                f"Response Content-Length ({declared}) exceeds max_response_bytes ({max_bytes})"
            )

    if max_bytes <= 0:
        return response.read()

    chunks: list[bytes] = []
    total = 0
    while True:
        rem = _remaining_timeout(deadline, total_timeout_s)
        fp = getattr(response, "fp", None)
        if fp is not None:
            raw_io = getattr(fp, "raw", None)
            sock = getattr(raw_io, "_sock", None)
            if sock is not None:
                try:
                    sock.settimeout(rem)
                except OSError:
                    pass
        to_read = min(_READ_CHUNK_BYTES, (max_bytes - total) + 1)
        chunk = response.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(
                f"Response body exceeds max_response_bytes ({max_bytes})"
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_response_headers(response: http.client.HTTPResponse) -> dict[str, str]:
    """Extract lowercase header map from ``response.getheaders()`` safely."""
    headers: dict[str, str] = {}
    getheaders = getattr(response, "getheaders", None)
    if not callable(getheaders):
        return headers
    raw_headers = getheaders()
    if not raw_headers:
        return headers
    for item in raw_headers:
        if isinstance(item, tuple) and len(item) == 2:
            hk, hv = item
            hk_l = str(hk).lower()
            hv_s = str(hv)
            if hk_l in headers:
                headers[hk_l] = f"{headers[hk_l]}, {hv_s}"
            else:
                headers[hk_l] = hv_s
    return headers


class _ThreadConnBucket:
    """Per-thread map of idle keep-alive connections keyed by ``(scheme, host, port)``."""

    def __init__(self) -> None:
        self.conns: dict[_ConnKey, tuple[http.client.HTTPConnection, str]] = {}

    def __del__(self) -> None:
        entries = list(self.conns.values())
        self.conns.clear()
        for conn, _ in entries:
            _safe_close(conn)


class _ConnectionPool:
    """Thread-local HTTP/1.1 keep-alive connection pool with thread-safe ``close_all()``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self._buckets: weakref.WeakSet[_ThreadConnBucket] = weakref.WeakSet()
        self._in_use: set[http.client.HTTPConnection] = set()
        self._gen: int = 0

    def _get_bucket(self) -> _ThreadConnBucket:
        bucket: Optional[_ThreadConnBucket] = getattr(self._local, "bucket", None)
        if bucket is None:
            bucket = _ThreadConnBucket()
            self._local.bucket = bucket
            with self._lock:
                self._buckets.add(bucket)
        return bucket

    def acquire(
        self,
        key: _ConnKey,
        timeout_s: float,
        proxy_url: str = "",
    ) -> tuple[http.client.HTTPConnection, bool, int]:
        """Acquire a thread-local connection for ``key`` (reused or fresh)."""
        scheme, host, port = key
        bucket = self._get_bucket()
        stale_to_close: Optional[http.client.HTTPConnection] = None

        with self._lock:
            gen = self._gen
            entry = bucket.conns.pop(key, None)
            reused_conn: Optional[http.client.HTTPConnection] = None
            if entry is not None:
                conn, cached_proxy = entry
                if cached_proxy != proxy_url or conn.sock is None:
                    stale_to_close = conn
                else:
                    reused_conn = conn
                    self._in_use.add(conn)

        if reused_conn is not None:
            reused_conn.timeout = timeout_s
            try:
                if reused_conn.sock is None:
                    raise OSError("Socket already closed")
                reused_conn.sock.settimeout(timeout_s)
            except OSError:
                with self._lock:
                    self._in_use.discard(reused_conn)
                stale_to_close = reused_conn
            else:
                return reused_conn, True, gen

        if stale_to_close is not None:
            _safe_close(stale_to_close)

        fresh = _make_conn(scheme, host, port, timeout_s, proxy_url=proxy_url)
        with self._lock:
            gen = self._gen
            self._in_use.add(fresh)
        return fresh, False, gen

    def release(
        self,
        key: _ConnKey,
        conn: http.client.HTTPConnection,
        proxy_url: str,
        gen: int,
        *,
        keep: bool,
    ) -> None:
        """Return ``conn`` to the current thread's pool when ``keep`` is True, else close it."""
        bucket = self._get_bucket()
        to_close: Optional[http.client.HTTPConnection] = None

        with self._lock:
            self._in_use.discard(conn)
            if keep and gen == self._gen and conn.sock is not None:
                prev = bucket.conns.get(key)
                bucket.conns[key] = (conn, proxy_url)
                if prev is not None and prev[0] is not conn:
                    to_close = prev[0]
            else:
                to_close = conn

        if to_close is not None:
            _safe_close(to_close)

    def close_all(self) -> None:
        """Close every idle and in-flight connection tracked across all threads."""
        conns_to_close: list[http.client.HTTPConnection] = []
        with self._lock:
            self._gen += 1
            for bucket in list(self._buckets):
                for conn, _ in bucket.conns.values():
                    conns_to_close.append(conn)
                bucket.conns.clear()
            conns_to_close.extend(self._in_use)
            self._in_use.clear()

        for conn in conns_to_close:
            _safe_close(conn)

    def idle_count(self) -> int:
        """Return total number of currently pooled idle connections across threads."""
        with self._lock:
            return sum(len(bucket.conns) for bucket in list(self._buckets))


class KeepAliveHttpClient:
    """Thread-local HTTP/1.1 keep-alive POST client with proxy, redirect, and cap support."""

    def __init__(
        self,
        *,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        max_redirect_hops: int = DEFAULT_MAX_REDIRECT_HOPS,
        default_timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._pool = _ConnectionPool()
        self._max_response_bytes = int(max_response_bytes)
        self._max_redirect_hops = max(0, int(max_redirect_hops))
        self._default_timeout_s = float(default_timeout_s)

    def idle_count(self) -> int:
        """Return total number of currently pooled idle connections across threads."""
        return self._pool.idle_count()

    def close(self) -> None:
        """Close all tracked HTTP(S) keep-alive connections across all threads."""
        self._pool.close_all()

    def __enter__(self) -> KeepAliveHttpClient:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def __del__(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            try:
                pool.close_all()
            except Exception:
                pass

    def _send_single_request(
        self,
        url: str,
        body: bytes,
        headers: Mapping[str, str],
        deadline: float,
        total_timeout_s: float,
        max_response_bytes: int,
    ) -> tuple[int, str, dict[str, str], bytes, Optional[str]]:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        host = parts.hostname
        if scheme not in ("http", "https") or not host:
            raise ValueError(f"Invalid HTTP(S) URL: {url!r}")
        port = parts.port or (443 if scheme == "https" else 80)
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"

        proxy_url = _resolve_proxy(scheme, host)
        key: _ConnKey = (scheme, host, port)

        req_headers = dict(headers)
        if proxy_url and scheme == "http":
            req_target = urlunsplit(
                (parts.scheme, parts.netloc, parts.path or "/", parts.query, "")
            )
            if not any(k.lower() == "host" for k in req_headers):
                req_headers["Host"] = parts.netloc
            proxy_parts = urlsplit(proxy_url)
            for pk, pv in _proxy_auth_headers(proxy_parts).items():
                if not any(k.lower() == pk.lower() for k in req_headers):
                    req_headers[pk] = pv
        else:
            req_target = target

        client_requests_close = any(
            k.lower() == "connection" and "close" in v.lower()
            for k, v in req_headers.items()
        )

        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            rem = _remaining_timeout(deadline, total_timeout_s)
            conn, reused, gen = self._pool.acquire(key, rem, proxy_url=proxy_url)
            keep_conn = False
            try:
                conn.request("POST", req_target, body=body, headers=req_headers)
                rem = _remaining_timeout(deadline, total_timeout_s)
                if conn.sock is not None:
                    try:
                        conn.sock.settimeout(rem)
                    except OSError:
                        pass
                response = conn.getresponse()
                try:
                    status = response.status
                    reason = response.reason or ""
                    location = response.getheader("Location")
                    conn_hdr = (response.getheader("Connection") or "").lower()
                    will_close = bool(getattr(response, "will_close", False))
                    resp_headers = _extract_response_headers(response)
                    if location is not None and "location" not in resp_headers:
                        resp_headers["location"] = str(location)
                    raw_bytes = _read_bounded_body(
                        response,
                        max_response_bytes,
                        deadline,
                        total_timeout_s,
                    )
                finally:
                    response.close()

                if (
                    not client_requests_close
                    and not will_close
                    and "close" not in conn_hdr
                    and 100 <= status < 600
                    and conn.sock is not None
                ):
                    keep_conn = True
                return status, reason, resp_headers, raw_bytes, location
            except (TimeoutError, socket.timeout):
                raise
            except STALE_KEEPALIVE_EXC as exc:
                last_exc = exc
                if reused and attempt == 0:
                    continue
                raise
            finally:
                self._pool.release(key, conn, proxy_url, gen, keep=keep_conn)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("HTTP POST failed without response")

    def post(
        self,
        url: str,
        body: bytes,
        headers: Mapping[str, str],
        *,
        deadline: Optional[float] = None,
        timeout_s: Optional[float] = None,
        max_response_bytes: Optional[int] = None,
    ) -> HttpResponse:
        """Send an HTTP POST request with safe 307/308 redirect handling.

        Enforces a single wall-clock ``deadline`` across stale-socket retries
        and redirect hops. Cross-origin 307/308 redirects strip ``Authorization``,
        ``Proxy-Authorization``, ``X-Goog-Api-Key``, and ``Host`` headers.
        """
        if timeout_s is not None:
            eff_timeout_s = float(timeout_s)
            if eff_timeout_s <= 0:
                raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        else:
            eff_timeout_s = self._default_timeout_s

        eff_deadline = (
            float(deadline)
            if deadline is not None
            else time.perf_counter() + eff_timeout_s
        )
        eff_max_bytes = (
            self._max_response_bytes
            if max_response_bytes is None
            else int(max_response_bytes)
        )

        current_url = url
        current_headers = dict(headers)

        for hop in range(self._max_redirect_hops + 1):
            status, reason, resp_headers, raw_bytes, location = self._send_single_request(
                current_url,
                body,
                current_headers,
                eff_deadline,
                eff_timeout_s,
                eff_max_bytes,
            )
            if status in (307, 308) and location and hop < self._max_redirect_hops:
                next_url = urljoin(current_url, location.strip())
                next_parts = urlsplit(next_url)
                if (
                    next_parts.scheme.lower() not in ("http", "https")
                    or not next_parts.hostname
                ):
                    raise ValueError(f"Invalid redirect target URL: {next_url!r}")
                if _url_origin(next_url) != _url_origin(current_url):
                    current_headers = {
                        k: v
                        for k, v in current_headers.items()
                        if k.lower()
                        not in (
                            "authorization",
                            "proxy-authorization",
                            "x-goog-api-key",
                            "host",
                        )
                    }
                current_url = next_url
                continue
            return HttpResponse(
                status=status,
                reason=reason,
                headers=resp_headers,
                body=raw_bytes,
                final_url=current_url,
            )

        raise RuntimeError("HTTP redirect loop exceeded limit")


__all__ = [
    "CircuitBreaker",
    "DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S",
    "DEFAULT_CIRCUIT_BREAKER_THRESHOLD",
    "DEFAULT_MAX_REDIRECT_HOPS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_PAYMENT_COOLDOWN_S",
    "HttpResponse",
    "KeepAliveHttpClient",
    "STALE_KEEPALIVE_EXC",
    "decode_error_body",
    "format_error_detail",
    "is_circuit_breaker_status",
]
