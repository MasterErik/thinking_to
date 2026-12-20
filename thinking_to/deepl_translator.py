"""Direct DeepL API v2 (Free & Pro) HTTP translation client for reasoning fragments.

Pure Python 3.11+ standard library implementation with zero external dependencies.
Uses :class:`thinking_to.http_transport.KeepAliveHttpClient` and
:class:`thinking_to.http_transport.CircuitBreaker` for hardened HTTP/1.1
keep-alive transport, proxy/redirect support, bounded responses, and quota
circuit breaking, together with :mod:`thinking_to.code_mask` to preserve code
blocks, inline code, URLs, and file paths verbatim via DeepL ``tag_handling="xml"``.
"""

from __future__ import annotations

import http.client
import json
import logging
import re
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

from thinking_to import __version__
from thinking_to.code_mask import (
    KEEP_TAG,
    has_translatable_prose,
    protect_for_xml,
    restore_from_xml,
)
from thinking_to.http_transport import (
    DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_PAYMENT_COOLDOWN_S,
    CircuitBreaker,
    KeepAliveHttpClient,
    format_error_detail,
    is_circuit_breaker_status,
)
from thinking_to.settings import (
    DEFAULT_DEEPL_FREE_URL,
    DEFAULT_DEEPL_PRO_URL,
    DEFAULT_TIMEOUT_S,
    resolve_deepl_default_url,
)
from thinking_to.translator import TranslationResult, TranslatorError

logger = logging.getLogger("thinking_to")

DEFAULT_DEEPL_QUOTA_COOLDOWN_S = 120.0

_VERSION_ONLY_PATH_RE = re.compile(r"/v\d+$")
_KEEP_TAG_STRIP_RE = re.compile(rf"</?{KEEP_TAG}\b[^>]*>", re.IGNORECASE)

_EXACT_TARGET_LANG_MAP: dict[str, str] = {
    "en": "EN-US",
    "en-us": "EN-US",
    "en-gb": "EN-GB",
    "pt": "PT-PT",
    "pt-pt": "PT-PT",
    "pt-br": "PT-BR",
    "zh": "ZH-HANS",
    "zh-cn": "ZH-HANS",
    "zh-sg": "ZH-HANS",
    "zh-hans": "ZH-HANS",
    "zh-tw": "ZH-HANT",
    "zh-hk": "ZH-HANT",
    "zh-mo": "ZH-HANT",
    "zh-hant": "ZH-HANT",
    "no": "NB",
    "nb": "NB",
}


def is_deepl_free_key(api_key: str) -> bool:
    """Return True when ``api_key`` carries DeepL Free's ``:fx`` suffix."""
    return (api_key or "").strip().endswith(":fx")


def normalize_deepl_url(translator_url: str, *, api_key: str = "") -> str:
    """Normalize a DeepL endpoint URL to ``.../translate``.

    Rules:
    - Empty URL resolves via :func:`resolve_deepl_default_url` (Free vs Pro).
    - Non-HTTP(S) URLs or URLs without a host raise ``ValueError``.
    - Paths already ending with ``/v2/translate`` or ``/translate`` are kept.
    - Paths ending with ``/v2`` (or ``/v<N>``) get ``/translate`` appended.
    - Empty or ``/`` paths get ``/v2/translate`` appended.
    - Any other explicit path gets ``/translate`` appended.
    """
    raw = (translator_url or "").strip()
    if not raw:
        return resolve_deepl_default_url(api_key)

    parts = urlsplit(raw)
    if (
        parts.scheme.lower() not in ("http", "https")
        or not parts.netloc
        or not parts.hostname
    ):
        raise ValueError(f"Invalid HTTP(S) DeepL translator_url: {raw!r}")

    path = parts.path.rstrip("/")
    if path.endswith("/v2/translate") or path.endswith("/translate"):
        final_path = path
    elif not path:
        final_path = "/v2/translate"
    elif _VERSION_ONLY_PATH_RE.search(path):
        final_path = f"{path}/translate"
    else:
        final_path = f"{path}/translate"

    return urlunsplit((parts.scheme, parts.netloc, final_path, parts.query, ""))


def normalize_deepl_target_lang(code: str) -> str:
    """Map a BCP-47/ISO language code to DeepL's ``target_lang`` format."""
    norm = (code or "").strip().lower().replace("_", "-")
    if not norm:
        raise ValueError("target_language must not be empty for DeepL translation")

    exact = _EXACT_TARGET_LANG_MAP.get(norm)
    if exact is not None:
        return exact

    if norm.startswith("zh-hant"):
        return "ZH-HANT"
    if norm.startswith("zh-hans"):
        return "ZH-HANS"

    primary = norm.split("-", 1)[0]
    if primary == "en":
        return "EN-US"
    if primary == "pt":
        return "PT-PT"
    if primary == "zh":
        return "ZH-HANS"
    if primary in ("no", "nb"):
        return "NB"

    return primary.upper()


@dataclass(slots=True)
class DeepLConfig:
    """Configuration for :class:`DeepLTranslator`.

    Credentials must be resolved by the caller (e.g. via Hermes ``secret_scope``)
    and passed explicitly; this module never reads environment variables directly.
    """

    translator_url: str = ""
    api_key: str = field(default="", repr=False)
    target_language: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    preserve_original_on_error: bool = True
    extra_headers: Optional[dict[str, str]] = None
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    circuit_breaker_threshold: int = DEFAULT_CIRCUIT_BREAKER_THRESHOLD
    circuit_breaker_cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S
    quota_cooldown_s: float = DEFAULT_DEEPL_QUOTA_COOLDOWN_S


def _extract_deepl_text(data: Any) -> str:
    """Extract the translated XML text from a DeepL ``/v2/translate`` JSON response."""
    if not isinstance(data, Mapping):
        raise ValueError("DeepL response JSON root must be an object")
    translations = data.get("translations")
    if not isinstance(translations, list) or not translations:
        raise ValueError("DeepL response JSON missing non-empty 'translations' list")
    first = translations[0]
    if not isinstance(first, Mapping):
        raise ValueError("DeepL response translations[0] must be an object")
    text = first.get("text")
    if not isinstance(text, str):
        raise ValueError("DeepL response translations[0] missing string 'text'")
    return text


def _sanitize_context(context: Optional[str]) -> Optional[str]:
    """Strip any ``<keep>`` tags from read-only context before forwarding to DeepL."""
    if not isinstance(context, str) or not context.strip():
        return None
    cleaned = _KEEP_TAG_STRIP_RE.sub("", context).strip()
    return cleaned if cleaned else None


def _scrub_secret(message: str, api_key: str) -> str:
    """Ensure ``api_key`` never leaks into error messages or logs."""
    key = (api_key or "").strip()
    if key and key in message:
        return message.replace(key, "***")
    return message


class DeepLTranslator:
    """Direct HTTP/1.1 keep-alive DeepL API v2 client with XML code preservation."""

    def __init__(
        self,
        config: Optional[DeepLConfig] = None,
        *,
        translator_url: str = "",
        api_key: str = "",
        target_language: str = "",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        preserve_original_on_error: bool = True,
        extra_headers: Optional[dict[str, str]] = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        circuit_breaker_threshold: int = DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
        circuit_breaker_cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
        quota_cooldown_s: float = DEFAULT_DEEPL_QUOTA_COOLDOWN_S,
    ) -> None:
        if config is None:
            config = DeepLConfig(
                translator_url=translator_url,
                api_key=api_key,
                target_language=target_language,
                timeout_s=timeout_s,
                preserve_original_on_error=preserve_original_on_error,
                extra_headers=extra_headers,
                max_response_bytes=max_response_bytes,
                circuit_breaker_threshold=circuit_breaker_threshold,
                circuit_breaker_cooldown_s=circuit_breaker_cooldown_s,
                quota_cooldown_s=quota_cooldown_s,
            )
        self.config = config
        self._http = KeepAliveHttpClient(
            max_response_bytes=self.config.max_response_bytes,
            default_timeout_s=self.config.timeout_s,
        )
        self._pool = self._http._pool
        self._circuit_breaker = CircuitBreaker(
            threshold=self.config.circuit_breaker_threshold,
            cooldown_s=self.config.circuit_breaker_cooldown_s,
        )

    @property
    def circuit_open(self) -> bool:
        """Return True while the circuit breaker is open within its cooldown window."""
        return self._circuit_breaker.is_open

    @property
    def _cb_open_until(self) -> float:
        with self._circuit_breaker._lock:
            return self._circuit_breaker._open_until

    @_cb_open_until.setter
    def _cb_open_until(self, value: float) -> None:
        with self._circuit_breaker._lock:
            self._circuit_breaker._open_until = float(value)

    def close(self) -> None:
        """Close all tracked HTTP(S) keep-alive connections across all threads."""
        self._http.close()

    def __enter__(self) -> DeepLTranslator:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def _model_label(self, endpoint: str = "") -> str:
        api_key = (self.config.api_key or "").strip()
        url_check = (endpoint or self.config.translator_url or "").strip().lower()
        if is_deepl_free_key(api_key) or "api-free.deepl.com" in url_check:
            return "deepl-free"
        if not url_check and not api_key:
            return "deepl-free"
        return "deepl"

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers: dict[str, str] = {
            "Authorization": f"DeepL-Auth-Key {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
            "User-Agent": f"thinking-to/{__version__}",
        }
        if self.config.extra_headers:
            existing_lower = {k.lower(): k for k in headers}
            for hk, hv in self.config.extra_headers.items():
                hk_l = hk.lower()
                if hk_l == "authorization" and api_key:
                    continue
                if hk_l in existing_lower:
                    del headers[existing_lower[hk_l]]
                headers[hk] = hv
                existing_lower[hk_l] = hk
        return headers

    def translate(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
        context: Optional[str] = None,
        in_code_fence: bool = False,
    ) -> TranslationResult:
        """Translate a reasoning fragment via DeepL API v2 with XML code masking.

        Blank input and code/URL/path-only input (no translatable prose) return
        immediately with ``skipped=True`` in 0 ms without any HTTP request.
        """
        lang = (target_language or self.config.target_language or "").strip()
        model_label = self._model_label()

        if not text or not text.strip():
            return TranslationResult(
                text=text,
                original_text=text,
                fallback=False,
                latency_ms=0.0,
                error=None,
                model=model_label,
                target_language=lang,
                skipped=True,
            )

        masked_xml, placeholders = protect_for_xml(
            text,
            starts_in_code_fence=in_code_fence,
        )
        if not has_translatable_prose(masked_xml, placeholders):
            return TranslationResult(
                text=text,
                original_text=text,
                fallback=False,
                latency_ms=0.0,
                error=None,
                model=model_label,
                target_language=lang,
                skipped=True,
            )

        started = time.perf_counter()
        return self._translate_via_http(
            text,
            masked_xml,
            placeholders,
            lang,
            started,
            context=context,
        )

    def _translate_via_http(
        self,
        text: str,
        masked_xml: str,
        placeholders: list[str],
        lang: str,
        started: float,
        *,
        context: Optional[str] = None,
    ) -> TranslationResult:
        api_key = (self.config.api_key or "").strip()
        model_label = self._model_label()
        is_probe = False
        probe_settled = False

        try:
            allowed, is_probe, open_error = self._circuit_breaker.check_allowed()
            if not allowed:
                return self._handle_error(
                    text, lang, started, open_error, model=model_label
                )

            if not api_key:
                raise TranslatorError(
                    "DeepL api_key is missing; set api_key_env (e.g. DEEPL_API_KEY) via secret_scope"
                )

            endpoint = normalize_deepl_url(self.config.translator_url, api_key=api_key)
            model_label = self._model_label(endpoint)

            if self.config.timeout_s <= 0:
                raise ValueError(
                    f"timeout_s must be positive, got {self.config.timeout_s}"
                )

            deepl_lang = normalize_deepl_target_lang(lang)
            deadline = started + self.config.timeout_s

            payload: dict[str, Any] = {
                "text": [masked_xml],
                "target_lang": deepl_lang,
                "tag_handling": "xml",
                "ignore_tags": [KEEP_TAG],
                "preserve_formatting": True,
            }
            ctx_clean = _sanitize_context(context)
            if ctx_clean:
                payload["context"] = ctx_clean

            headers = self._build_headers(api_key)
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

            resp = self._http.post(
                endpoint,
                body,
                headers,
                deadline=deadline,
                timeout_s=self.config.timeout_s,
                max_response_bytes=self.config.max_response_bytes,
            )

            if resp.status == 456:
                detail = format_error_detail(resp.body, max_chars=200)
                msg = "DeepL quota exceeded (HTTP 456): monthly character limit reached"
                if detail:
                    msg = f"{msg} ({detail})"
                msg = _scrub_secret(msg, api_key)
                self._circuit_breaker.trip_immediately(
                    msg,
                    cooldown_s=self.config.quota_cooldown_s,
                )
                probe_settled = True
                raise TranslatorError(msg, status_code=456)

            if resp.status == 403:
                detail = format_error_detail(resp.body, max_chars=200)
                msg = f"HTTP 403 {resp.reason}".strip()
                if detail:
                    msg = f"{msg}: {detail}"
                free_key = is_deepl_free_key(api_key)
                is_free_endpoint = "api-free." in endpoint.lower()
                if free_key and not is_free_endpoint:
                    msg += (
                        "; Free API key (':fx') requires api-free.deepl.com "
                        "(check translator_url or leave it empty for automatic Free routing)"
                    )
                elif not free_key and is_free_endpoint:
                    msg += (
                        "; Pro API key (without ':fx') requires api.deepl.com "
                        "(check translator_url or leave it empty for automatic Pro routing)"
                    )
                msg = _scrub_secret(msg, api_key)
                self._circuit_breaker.record_failure(msg, is_probe=is_probe)
                probe_settled = True
                raise TranslatorError(msg, status_code=403)

            if resp.status == 400:
                detail = format_error_detail(resp.body, max_chars=200)
                msg = f"HTTP 400 {resp.reason}".strip()
                if detail:
                    msg = f"{msg}: {detail}"
                msg = _scrub_secret(msg, api_key)
                raise TranslatorError(msg, status_code=400)

            if resp.status < 200 or resp.status >= 300:
                detail = format_error_detail(resp.body, max_chars=200)
                msg = f"HTTP {resp.status} {resp.reason}".strip()
                if detail:
                    msg = f"{msg}: {detail}"
                msg = _scrub_secret(msg, api_key)
                if resp.status == 402:
                    self._circuit_breaker.trip_immediately(
                        msg, cooldown_s=DEFAULT_PAYMENT_COOLDOWN_S
                    )
                    probe_settled = True
                elif is_circuit_breaker_status(resp.status):
                    self._circuit_breaker.record_failure(msg, is_probe=is_probe)
                    probe_settled = True
                raise TranslatorError(msg, status_code=resp.status)

            decoded = resp.body.decode("utf-8")
            parsed = json.loads(decoded)
            translated_xml = _extract_deepl_text(parsed)

            try:
                restored = restore_from_xml(translated_xml, placeholders)
            except ValueError as exc:
                logger.warning(
                    "thinking-to DeepL XML placeholder restoration failed: %s",
                    exc,
                )
                raise

            if not restored.strip():
                raise ValueError("DeepL returned empty translation text")

            self._circuit_breaker.record_success()
            probe_settled = True

            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return TranslationResult(
                text=restored,
                original_text=text,
                fallback=False,
                latency_ms=latency_ms,
                error=None,
                model=model_label,
                target_language=lang,
                skipped=False,
            )

        except (TimeoutError, socket.timeout) as exc:
            msg = f"Request timed out after {self.config.timeout_s}s"
            self._circuit_breaker.record_failure(msg, is_probe=is_probe)
            probe_settled = True
            return self._handle_error(
                text, lang, started, msg, model=model_label, cause=exc
            )

        except (http.client.HTTPException, OSError) as exc:
            msg = _scrub_secret(f"HTTP transport error: {exc}", api_key)
            self._circuit_breaker.record_failure(msg, is_probe=is_probe)
            probe_settled = True
            return self._handle_error(
                text, lang, started, msg, model=model_label, cause=exc
            )

        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            msg = _scrub_secret(f"Invalid DeepL response or config: {exc}", api_key)
            return self._handle_error(
                text, lang, started, msg, model=model_label, cause=exc
            )

        except TranslatorError as exc:
            return self._handle_error(
                text,
                lang,
                started,
                _scrub_secret(str(exc), api_key),
                model=model_label,
                status_code=exc.status_code,
                cause=exc.cause or exc,
            )

        finally:
            if is_probe and not probe_settled:
                self._circuit_breaker.release_probe()

    def _handle_error(
        self,
        original_text: str,
        target_language: str,
        started: float,
        message: str,
        *,
        model: str,
        status_code: Optional[int] = None,
        cause: Optional[BaseException] = None,
    ) -> TranslationResult:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if not self.config.preserve_original_on_error:
            raise TranslatorError(
                message, status_code=status_code, cause=cause
            ) from cause

        return TranslationResult(
            text=original_text,
            original_text=original_text,
            fallback=True,
            latency_ms=latency_ms,
            error=message,
            model=model,
            target_language=target_language,
            skipped=False,
        )


__all__ = [
    "DEFAULT_DEEPL_FREE_URL",
    "DEFAULT_DEEPL_PRO_URL",
    "DEFAULT_DEEPL_QUOTA_COOLDOWN_S",
    "DeepLConfig",
    "DeepLTranslator",
    "is_deepl_free_key",
    "normalize_deepl_target_lang",
    "normalize_deepl_url",
]
