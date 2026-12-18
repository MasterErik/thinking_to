"""Direct OpenAI-compatible HTTP translation client for reasoning fragments.

Pure Python 3.11+ standard library implementation with zero external dependencies
so it works identically under both ``in_process`` and ``host`` plugin isolation.
Calls the translator LLM directly over HTTP without ``AIAgent`` or
``reasoning_callback`` and disables reasoning on the translator request to avoid
recursion.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

DEFAULT_TARGET_LANGUAGE = "ru"
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_TEMPERATURE = 0.1
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_AUXILIARY_TASK = "thinking_to"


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

    base_url: str = ""
    model: str = ""
    api_key: str = ""
    target_language: str = DEFAULT_TARGET_LANGUAGE
    timeout_s: float = DEFAULT_TIMEOUT_S
    temperature: float = DEFAULT_TEMPERATURE
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT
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


def normalize_chat_completions_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible ``base_url`` to ``.../chat/completions``.

    Handles trailing slashes and whether ``/v1`` (or ``/chat/completions``) is
    already present in the base URL path.
    """
    raw = (base_url or "").strip()
    if not raw:
        raise ValueError("base_url must not be empty")

    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError(f"Invalid HTTP(S) base_url: {raw!r}")

    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        final_path = path
    elif path.endswith("/v1") or path.endswith("/v1beta/openai"):
        final_path = f"{path}/chat/completions"
    else:
        final_path = f"{path}/v1/chat/completions" if path else "/v1/chat/completions"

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


def _read_http_error_detail(exc: urllib.error.HTTPError) -> str:
    """Best-effort short snippet of an HTTP error body without failing."""
    try:
        raw = exc.read(512)
        if not raw:
            return ""
        text = raw.decode("utf-8", errors="replace").strip()
        if len(text) > 200:
            text = text[:200] + "..."
        return text
    except Exception:
        return ""
    finally:
        try:
            exc.close()
        except Exception:
            pass


def _format_url_error(exc: urllib.error.URLError) -> str:
    """Format a URLError clearly, highlighting timeouts."""
    reason = exc.reason
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return f"Request timed out: {reason}"
    reason_text = str(reason)
    if "timed out" in reason_text.lower():
        return f"Request timed out: {reason_text}"
    return f"Network error: {reason_text}"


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
    """Direct HTTP or Hermes ``ctx.llm`` client for translating reasoning chunks."""

    def __init__(
        self,
        config: Optional[TranslatorConfig] = None,
        *,
        base_url: str = "",
        model: str = "",
        api_key: str = "",
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        temperature: float = DEFAULT_TEMPERATURE,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        preserve_original_on_error: bool = True,
        system_prompt: Optional[str] = None,
        extra_headers: Optional[dict[str, str]] = None,
        extra_params: Optional[dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        auxiliary_task: str = DEFAULT_AUXILIARY_TASK,
    ) -> None:
        if config is None:
            config = TranslatorConfig(
                base_url=base_url,
                model=model,
                api_key=api_key,
                target_language=target_language,
                timeout_s=timeout_s,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                preserve_original_on_error=preserve_original_on_error,
                system_prompt=system_prompt,
                extra_headers=extra_headers,
                extra_params=extra_params,
                llm_client=llm_client,
                auxiliary_task=auxiliary_task,
            )
        self.config = config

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

    def build_payload(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> dict[str, Any]:
        """Build the OpenAI-compatible chat completions request body."""
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._build_messages(text, target_language=target_language),
            "temperature": self.config.temperature,
            "stream": False,
        }
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort

        if self.config.extra_params:
            for key, value in self.config.extra_params.items():
                if key not in ("messages", "stream"):
                    payload[key] = value

        return payload

    def translate(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
    ) -> TranslationResult:
        """Translate a reasoning fragment synchronously via HTTP POST or ``ctx.llm``.

        When ``base_url`` is configured, sends a direct OpenAI-compatible HTTP
        request. When ``base_url`` is empty and ``llm_client`` provides
        ``.complete(...)``, routes through the plugin's registered auxiliary task
        so no ``allow_*_override`` flags are needed.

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
        if (self.config.base_url or "").strip():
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

    def _translate_via_http(
        self,
        text: str,
        lang: str,
        started: float,
    ) -> TranslationResult:
        try:
            endpoint = normalize_chat_completions_url(self.config.base_url)
            if not (self.config.model or "").strip():
                raise ValueError("model must not be empty")
            if self.config.timeout_s <= 0:
                raise ValueError(f"timeout_s must be positive, got {self.config.timeout_s}")

            payload = self.build_payload(text, target_language=lang)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            headers: dict[str, str] = {
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
            api_key = (self.config.api_key or "").strip()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            if self.config.extra_headers:
                for hk, hv in self.config.extra_headers.items():
                    if hk.lower() != "authorization" or not api_key:
                        headers[hk] = hv

            request = urllib.request.Request(
                url=endpoint,
                data=body,
                headers=headers,
                method="POST",
            )

            with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                status = getattr(response, "status", 200)
                if status < 200 or status >= 300:
                    raise TranslatorError(
                        f"Unexpected HTTP status {status}",
                        status_code=status,
                    )
                raw_bytes = response.read()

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

        except urllib.error.HTTPError as exc:
            detail = _read_http_error_detail(exc)
            msg = f"HTTP {exc.code} {exc.reason}".strip()
            if detail:
                msg = f"{msg}: {detail}"
            return self._handle_error(text, lang, started, msg, status_code=exc.code, cause=exc)

        except urllib.error.URLError as exc:
            msg = _format_url_error(exc)
            return self._handle_error(text, lang, started, msg, cause=exc)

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
