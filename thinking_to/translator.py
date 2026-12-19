"""Direct OpenAI-compatible HTTP translation client for reasoning fragments.

Pure Python 3.11+ standard library implementation with zero external dependencies
so it works identically under both ``in_process`` and ``host`` plugin isolation.
Calls the translator LLM directly over HTTP keep-alive (per-thread
``http.client`` pool) without ``AIAgent`` or ``reasoning_callback`` and disables
reasoning on the translator request to avoid recursion.
"""

from __future__ import annotations

import http.client
import json
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

DEFAULT_TARGET_LANGUAGE = "ru"
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_TEMPERATURE = 0.1
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_REASONING_DISABLED_MODE = "auto"
DEFAULT_AUXILIARY_TASK = "thinking_to"

_VERSIONED_PATH_RE = re.compile(
    r"(?:/v\d+(?:(?:alpha|beta)/openai)?|/api/paas/v\d+)$"
)
_REASONING_WORD_RE = re.compile(r"(?<![a-z_])reasoning(?![a-z_])")

_RETRYABLE_STALE_EXC = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
    EOFError,
)

_GENERIC_UNKNOWN_PARAM_HINTS = (
    "unknown parameter",
    "unrecognized request argument",
    "unrecognized parameter",
    "extra inputs are not permitted",
    "extra fields not permitted",
    "additional properties",
)

_PoolKey = tuple[int, str, str, int]  # (thread_id, scheme, host, port)


class TranslatorError(RuntimeError):
    """Raised when translation fails and ``preserve_original_on_error`` is False."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.cause = cause


@dataclass(slots=True)
class TranslatorConfig:
    """Configuration for :class:`Translator`.

    All credentials and endpoints must be resolved by the caller (e.g. via
    Hermes ``secret_scope`` and settings) and passed in explicitly; this module
    never reads environment variables directly.
    """

    translator_url: str = ""
    model: str = ""
    api_key: str = field(default="", repr=False)
    target_language: str = DEFAULT_TARGET_LANGUAGE
    timeout_s: float = DEFAULT_TIMEOUT_S
    temperature: float = DEFAULT_TEMPERATURE
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT
    extra_body: Optional[dict[str, Any]] = None
    reasoning_disabled_mode: str = DEFAULT_REASONING_DISABLED_MODE
    preserve_original_on_error: bool = True
    system_prompt: Optional[str] = None
    extra_headers: Optional[dict[str, str]] = None
    extra_params: Optional[dict[str, Any]] = None
    llm_client: Optional[Any] = None
    auxiliary_task: str = DEFAULT_AUXILIARY_TASK


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """Structured outcome of a reasoning fragment translation request."""

    text: str
    original_text: str
    fallback: bool = False
    latency_ms: float = 0.0
    error: Optional[str] = None
    model: str = ""
    target_language: str = DEFAULT_TARGET_LANGUAGE
    skipped: bool = False


def _safe_close(conn: Optional[http.client.HTTPConnection]) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:
        pass


class _ConnectionPool:
    """Thread-isolated HTTP/HTTPS keep-alive connection pool with global ``close_all``."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: dict[_PoolKey, http.client.HTTPConnection] = {}

    @staticmethod
    def _make_conn(
        scheme: str,
        host: str,
        port: int,
        timeout_s: float,
    ) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout_s)
        return http.client.HTTPConnection(host, port, timeout=timeout_s)

    def acquire(
        self,
        scheme: str,
        host: str,
        port: int,
        timeout_s: float,
    ) -> tuple[_PoolKey, http.client.HTTPConnection, bool]:
        key: _PoolKey = (threading.get_ident(), scheme, host, port)
        with self._lock:
            conn = self._conns.pop(key, None)
        if conn is not None:
            conn.timeout = timeout_s
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(timeout_s)
                except OSError:
                    _safe_close(conn)
                    return key, self._make_conn(scheme, host, port, timeout_s), False
            return key, conn, True
        return key, self._make_conn(scheme, host, port, timeout_s), False

    def release(self, key: _PoolKey, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            old = self._conns.get(key)
            self._conns[key] = conn
        if old is not None and old is not conn:
            _safe_close(old)

    def close_all(self) -> None:
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
        for conn in conns:
            _safe_close(conn)

    def size(self) -> int:
        with self._lock:
            return len(self._conns)


def normalize_chat_completions_url(translator_url: str) -> str:
    """Normalize an OpenAI-compatible ``translator_url`` to ``.../chat/completions``.

    Rules:
    - Empty or invalid HTTP(S) URLs raise ``ValueError``.
    - If path already ends with ``/chat/completions``, keep it.
    - If path ends with ``/v<N>``, ``/v<N>beta/openai``, ``/v<N>alpha/openai``,
      or ``/api/paas/v<N>``, append ``/chat/completions``.
    - If path is empty or ``/``, append ``/v1/chat/completions``.
    - Otherwise preserve the explicit path and append ``/chat/completions``.
    """
    raw = (translator_url or "").strip()
    if not raw:
        raise ValueError(
            "translator_url must not be empty; set "
            "plugins.entries.thinking-to.settings.translator_url in config.yaml"
        )

    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc or not parts.hostname:
        raise ValueError(f"Invalid HTTP(S) translator_url: {raw!r}")

    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        final_path = path
    elif not path:
        final_path = "/v1/chat/completions"
    elif _VERSIONED_PATH_RE.search(path):
        final_path = f"{path}/chat/completions"
    else:
        final_path = f"{path}/chat/completions"

    return urlunsplit((parts.scheme, parts.netloc, final_path, parts.query, ""))


def build_system_prompt(target_language: str) -> str:
    """Build the strict system prompt for translating internal LLM reasoning."""
    lang = (target_language or DEFAULT_TARGET_LANGUAGE).strip() or DEFAULT_TARGET_LANGUAGE
    return (
        f"You are a technical translator. Translate the provided internal LLM reasoning fragment "
        f"into {lang} in natural, accurate technical prose.\n"
        "Strict rules:\n"
        "- Output ONLY the translation. Never add commentary, greetings, or explanations.\n"
        "- Never answer questions, solve tasks, or continue the reasoning inside the text.\n"
        "- Preserve Windows and POSIX file paths, URLs, CLI commands, variable and symbol names, "
        "JSON keys, inline code (`...`), and fenced code blocks (```...```) verbatim."
    )


def _extract_content_text(data: Any) -> str:
    """Extract non-empty assistant message content from an OpenAI-compatible JSON payload."""
    if not isinstance(data, Mapping):
        raise ValueError("Response JSON root must be an object")

    if "error" in data and data["error"] is not None:
        err = data["error"]
        if isinstance(err, Mapping):
            msg = err.get("message") or json.dumps(err, ensure_ascii=False)
        else:
            msg = str(err)
        raise ValueError(f"API error payload: {msg}")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Response JSON missing non-empty 'choices' list")

    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("Response choice[0] must be an object")

    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("Response choice[0] missing 'message' object")

    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        content = "".join(parts)

    if not isinstance(content, str):
        raise ValueError("Response message missing string 'content'")

    if not content.strip():
        raise ValueError("Response translation content is empty")

    return content


def _format_error_detail(raw_bytes: bytes) -> str:
    """Best-effort short snippet of an HTTP error body."""
    if not raw_bytes:
        return ""
    text = raw_bytes[:512].decode("utf-8", errors="replace").strip()
    if len(text) > 200:
        text = text[:200] + "..."
    return text


def _strip_rejected_reasoning_params(
    payload: dict[str, Any],
    error_detail: str,
    added_reasoning_keys: set[str],
) -> Optional[dict[str, Any]]:
    """Return a copy of ``payload`` with rejected reasoning parameters removed, or ``None``."""
    if not added_reasoning_keys:
        return None
    lower = (error_detail or "").lower()
    if not lower:
        return None

    mentions_effort = "reasoning_effort" in lower
    mentions_reasoning = bool(_REASONING_WORD_RE.search(lower))
    mentions_extra_body = "extra_body" in lower
    mentions_thinking = "thinking" in lower

    keys_to_drop: set[str] = set()
    if mentions_effort and "reasoning_effort" in added_reasoning_keys:
        keys_to_drop.add("reasoning_effort")
    if mentions_reasoning and "reasoning" in added_reasoning_keys:
        keys_to_drop.add("reasoning")
    if mentions_thinking and "thinking" in added_reasoning_keys:
        keys_to_drop.add("thinking")
    if mentions_extra_body:
        keys_to_drop.update(added_reasoning_keys)

    if not keys_to_drop:
        if any(hint in lower for hint in _GENERIC_UNKNOWN_PARAM_HINTS):
            keys_to_drop.update(added_reasoning_keys)
        else:
            return None

    retried = {k: v for k, v in payload.items() if k not in keys_to_drop}
    if len(retried) == len(payload):
        return None
    return retried


def _extract_llm_client_result(result: Any, default_model: str) -> tuple[str, str]:
    """Extract ``(translated_text, model)`` from a ``ctx.llm.complete`` response."""
    if isinstance(result, str):
        text = result
        used_model = default_model
    elif isinstance(result, Mapping):
        raw_text = result.get("text")
        if not isinstance(raw_text, str):
            raise ValueError("Plugin LLM mapping response missing string 'text'")
        text = raw_text
        used_model = str(result.get("model") or default_model)
    elif hasattr(result, "text"):
        raw_text = getattr(result, "text")
        if not isinstance(raw_text, str):
            raise ValueError("Plugin LLM response missing string 'text'")
        text = raw_text
        used_model = str(getattr(result, "model", None) or default_model)
    else:
        raise ValueError(f"Unsupported plugin LLM response type: {type(result).__name__}")

    if not text.strip():
        raise ValueError("Response translation content is empty")
    return text, used_model


class Translator:
    """Direct HTTP keep-alive (or optional ``ctx.llm``) client for reasoning chunks."""

    def __init__(
        self,
        config: Optional[TranslatorConfig] = None,
        *,
        translator_url: str = "",
        model: str = "",
        api_key: str = "",
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        temperature: float = DEFAULT_TEMPERATURE,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        extra_body: Optional[dict[str, Any]] = None,
        reasoning_disabled_mode: str = DEFAULT_REASONING_DISABLED_MODE,
        preserve_original_on_error: bool = True,
        system_prompt: Optional[str] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_params: Optional[dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        auxiliary_task: str = DEFAULT_AUXILIARY_TASK,
    ) -> None:
        if config is None:
            config = TranslatorConfig(
                translator_url=translator_url,
                model=model,
                api_key=api_key,
                target_language=target_language,
                timeout_s=timeout_s,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                extra_body=extra_body,
                reasoning_disabled_mode=reasoning_disabled_mode,
                preserve_original_on_error=preserve_original_on_error,
                system_prompt=system_prompt,
                extra_headers=extra_headers,
                extra_params=extra_params,
                llm_client=llm_client,
                auxiliary_task=auxiliary_task,
            )
        self.config = config
        self._pool = _ConnectionPool()
        self._rejected_lock = threading.Lock()
        self._rejected_reasoning_keys: dict[tuple[str, str], set[str]] = {}

    def close(self) -> None:
        """Close all pooled HTTP(S) keep-alive connections across all threads."""
        self._pool.close_all()

    def __enter__(self) -> Translator:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def _build_messages(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> list[dict[str, str]]:
        lang = (target_language or self.config.target_language or DEFAULT_TARGET_LANGUAGE).strip()
        prompt = self.config.system_prompt or build_system_prompt(lang)
        return [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ]

    def _build_payload_with_meta(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> tuple[dict[str, Any], set[str]]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(text, target_language=target_language),
            "temperature": self.config.temperature,
            "stream": False,
        }
        added_reasoning_keys: set[str] = set()

        mode = (
            self.config.reasoning_disabled_mode or DEFAULT_REASONING_DISABLED_MODE
        ).strip().lower()
        effort = (
            self.config.reasoning_effort.strip()
            if isinstance(self.config.reasoning_effort, str) and self.config.reasoning_effort.strip()
            else ""
        )

        include_effort = False
        include_default_reasoning_body = False
        if mode == "off":
            pass
        elif mode == "effort":
            include_effort = bool(effort)
        elif mode == "extra_body":
            include_default_reasoning_body = True
        elif mode == "both":
            include_effort = bool(effort)
            include_default_reasoning_body = True
        else:  # "auto"
            if effort:
                include_effort = True
                if effort.lower() in ("none", "disabled"):
                    include_default_reasoning_body = True

        if include_effort and effort:
            payload["reasoning_effort"] = effort
            added_reasoning_keys.add("reasoning_effort")

        if include_default_reasoning_body:
            payload["reasoning"] = {"enabled": False}
            added_reasoning_keys.add("reasoning")

        if self.config.extra_body:
            for key, value in self.config.extra_body.items():
                if key not in ("messages", "stream"):
                    payload[key] = value
                    if key in ("reasoning", "reasoning_effort", "thinking"):
                        added_reasoning_keys.add(key)

        if self.config.extra_params:
            for key, value in self.config.extra_params.items():
                if key not in ("messages", "stream"):
                    payload[key] = value

        return payload, added_reasoning_keys

    def build_payload(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> dict[str, Any]:
        """Build the OpenAI-compatible chat completions request body."""
        payload, _ = self._build_payload_with_meta(text, target_language=target_language)
        return payload

    def translate(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> TranslationResult:
        """Translate a reasoning fragment synchronously via HTTP keep-alive or ``ctx.llm``.

        When ``translator_url`` is configured, sends a direct OpenAI-compatible
        HTTP request with keep-alive pooling. When ``translator_url`` is empty
        and an explicit ``llm_client`` provides ``.complete(...)``, routes
        through it. Otherwise fails with a clear error asking to set
        ``translator_url``.

        On error, returns a fail-open :class:`TranslationResult` with
        ``fallback=True`` and ``text == original_text`` when
        ``preserve_original_on_error`` is True; otherwise raises
        :class:`TranslatorError`.
        """
        lang = (
            target_language or self.config.target_language or DEFAULT_TARGET_LANGUAGE
        ).strip() or DEFAULT_TARGET_LANGUAGE

        if not text or not text.strip():
            return TranslationResult(
                text=text,
                original_text=text,
                fallback=False,
                latency_ms=0.0,
                error=None,
                model=self.config.model,
                target_language=lang,
                skipped=True,
            )

        started = time.perf_counter()
        if (self.config.translator_url or "").strip():
            return self._translate_via_http(text, lang, started)

        if self.config.llm_client is not None and hasattr(self.config.llm_client, "complete"):
            return self._translate_via_llm_client(text, lang, started)

        return self._translate_via_http(text, lang, started)

    def _translate_via_llm_client(
        self,
        text: str,
        lang: str,
        started: float,
    ) -> TranslationResult:
        try:
            if self.config.timeout_s <= 0:
                raise ValueError(f"timeout_s must be positive, got {self.config.timeout_s}")

            messages = self._build_messages(text, target_language=lang)
            task = (self.config.auxiliary_task or DEFAULT_AUXILIARY_TASK).strip() or DEFAULT_AUXILIARY_TASK
            raw_result = self.config.llm_client.complete(
                messages,
                task=task,
                temperature=self.config.temperature,
                timeout=self.config.timeout_s,
            )
            translated, used_model = _extract_llm_client_result(raw_result, self.config.model)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return TranslationResult(
                text=translated,
                original_text=text,
                fallback=False,
                latency_ms=latency_ms,
                error=None,
                model=used_model,
                target_language=lang,
                skipped=False,
            )
        except TranslatorError as exc:
            return self._handle_error(
                text,
                lang,
                started,
                str(exc),
                status_code=exc.status_code,
                cause=exc.cause or exc,
            )
        except Exception as exc:
            return self._handle_error(
                text,
                lang,
                started,
                f"Plugin LLM error: {exc}",
                cause=exc,
            )

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        api_key = (self.config.api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        if self.config.extra_headers:
            for hk, hv in self.config.extra_headers.items():
                if hk.lower() != "authorization" or not api_key:
                    headers[hk] = hv
        return headers

    def _send_http_post(
        self,
        endpoint: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, str, bytes]:
        parts = urlsplit(endpoint)
        scheme = parts.scheme.lower()
        host = parts.hostname
        if not host:
            raise ValueError(f"Invalid HTTP(S) translator_url: {endpoint!r}")
        port = parts.port or (443 if scheme == "https" else 80)
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"

        last_exc: Optional[BaseException] = None
        for attempt in range(2):
            key, conn, reused = self._pool.acquire(scheme, host, port, timeout_s)
            keep_conn = False
            try:
                conn.request("POST", target, body=body, headers=headers)
                response = conn.getresponse()
                try:
                    status = response.status
                    reason = response.reason or ""
                    raw_bytes = response.read()
                    conn_hdr = (response.getheader("Connection") or "").lower()
                    will_close = bool(getattr(response, "will_close", False))
                finally:
                    response.close()

                if not will_close and "close" not in conn_hdr and 100 <= status < 600:
                    keep_conn = True
                return status, reason, raw_bytes
            except (TimeoutError, socket.timeout):
                raise
            except _RETRYABLE_STALE_EXC as exc:
                last_exc = exc
                if reused and attempt == 0:
                    continue
                raise
            except (http.client.HTTPException, OSError) as exc:
                last_exc = exc
                if reused and attempt == 0:
                    continue
                raise
            finally:
                if keep_conn:
                    self._pool.release(key, conn)
                else:
                    _safe_close(conn)

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("HTTP POST failed without response")

    def _translate_via_http(
        self,
        text: str,
        lang: str,
        started: float,
    ) -> TranslationResult:
        try:
            endpoint = normalize_chat_completions_url(self.config.translator_url)
            if not (self.config.model or "").strip():
                raise ValueError("model must not be empty")
            if self.config.timeout_s <= 0:
                raise ValueError(f"timeout_s must be positive, got {self.config.timeout_s}")

            payload, added_reasoning_keys = self._build_payload_with_meta(
                text, target_language=lang
            )
            cache_key = (endpoint, self.config.model)
            with self._rejected_lock:
                cached_rejected = set(self._rejected_reasoning_keys.get(cache_key, ()))
            if cached_rejected:
                for key in cached_rejected:
                    payload.pop(key, None)
                added_reasoning_keys -= cached_rejected

            headers = self._build_headers()
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            status, reason, raw_bytes = self._send_http_post(
                endpoint, body, headers, self.config.timeout_s
            )

            # Retry sequentially while HTTP 400 rejects reasoning parameters (e.g. Groq
            # rejects `reasoning` first, then `reasoning_effort: "none"`).
            # Always terminates because each retry strictly removes >= 1 key.
            while status == 400 and added_reasoning_keys:
                detail = _format_error_detail(raw_bytes)
                retry_payload = _strip_rejected_reasoning_params(
                    payload, detail, added_reasoning_keys
                )
                if retry_payload is None:
                    break
                dropped = added_reasoning_keys - set(retry_payload.keys())
                if not dropped:
                    break
                with self._rejected_lock:
                    self._rejected_reasoning_keys.setdefault(cache_key, set()).update(dropped)
                payload = retry_payload
                added_reasoning_keys -= dropped
                retry_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                status, reason, raw_bytes = self._send_http_post(
                    endpoint, retry_body, headers, self.config.timeout_s
                )

            if status < 200 or status >= 300:
                detail = _format_error_detail(raw_bytes)
                msg = f"HTTP {status} {reason}".strip()
                if detail:
                    msg = f"{msg}: {detail}"
                raise TranslatorError(msg, status_code=status)

            decoded = raw_bytes.decode("utf-8")
            parsed = json.loads(decoded)
            translated = _extract_content_text(parsed)

            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return TranslationResult(
                text=translated,
                original_text=text,
                fallback=False,
                latency_ms=latency_ms,
                error=None,
                model=self.config.model,
                target_language=lang,
                skipped=False,
            )

        except (TimeoutError, socket.timeout) as exc:
            msg = f"Request timed out after {self.config.timeout_s}s"
            return self._handle_error(text, lang, started, msg, cause=exc)

        except (http.client.HTTPException, OSError) as exc:
            msg = f"HTTP transport error: {exc}"
            return self._handle_error(text, lang, started, msg, cause=exc)

        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            msg = f"Invalid translation response or config: {exc}"
            return self._handle_error(text, lang, started, msg, cause=exc)

        except TranslatorError as exc:
            return self._handle_error(
                text,
                lang,
                started,
                str(exc),
                status_code=exc.status_code,
                cause=exc.cause or exc,
            )

    def _handle_error(
        self,
        original_text: str,
        target_language: str,
        started: float,
        message: str,
        *,
        status_code: Optional[int] = None,
        cause: Optional[BaseException] = None,
    ) -> TranslationResult:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if not self.config.preserve_original_on_error:
            raise TranslatorError(message, status_code=status_code, cause=cause) from cause

        return TranslationResult(
            text=original_text,
            original_text=original_text,
            fallback=True,
            latency_ms=latency_ms,
            error=message,
            model=self.config.model,
            target_language=target_language,
            skipped=False,
        )


__all__ = [
    "DEFAULT_AUXILIARY_TASK",
    "DEFAULT_REASONING_DISABLED_MODE",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_TARGET_LANGUAGE",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TIMEOUT_S",
    "TranslationResult",
    "Translator",
    "TranslatorConfig",
    "TranslatorError",
    "build_system_prompt",
    "normalize_chat_completions_url",
]
