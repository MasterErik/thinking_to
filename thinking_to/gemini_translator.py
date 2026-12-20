"""Direct Google Gemini REST API HTTP translation client for reasoning fragments.

Pure Python 3.11+ standard library implementation with zero external dependencies.
Uses :class:`thinking_to.http_transport.KeepAliveHttpClient` and
:class:`thinking_to.http_transport.CircuitBreaker` for hardened HTTP/1.1
keep-alive transport, proxy/redirect support, bounded responses, and circuit
breaking, together with prompt/tag helpers from :mod:`thinking_to.translator`.

Key reliability features:
- Authenticates strictly via the ``x-goog-api-key`` HTTP header (never ``?key=``
  query parameters) and scrubs secrets from error strings and ``repr``.
- Native ``generateContent`` JSON payload with ``systemInstruction``,
  collision-free source/context tags, and generation-aware ``thinkingConfig``:
  - Gemini 3.x/4.x models (``gemini-3*``, ``gemini-4*``) and ``-latest`` aliases
    (e.g. ``gemini-flash-lite-latest``): ``{"thinkingLevel": "MINIMAL"}`` by default.
  - Gemini 2.5 models (``gemini-2.5-*``): ``{"thinkingBudget": 0}`` by default
    (never combined with ``thinkingLevel``).
  - Older non-thinking models (``gemini-2.0-*``, ``gemini-1.5-*``): omits
    ``thinkingConfig``.
- Automatic HTTP 400 retry-strip of rejected ``thinkingConfig`` cached per
  ``(endpoint, model)``.
- Skips ``part.get("thought") is True`` response parts, retries once within the
  overall wall-clock deadline when ``MAX_TOKENS`` or thinking tokens starve output,
  and fails open cleanly without tripping the circuit breaker on safety blocks or
  HTTP 400 errors.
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
from urllib.parse import quote, urlsplit, urlunsplit

from thinking_to import __version__
from thinking_to.http_transport import (
    DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_PAYMENT_COOLDOWN_S,
    CircuitBreaker,
    KeepAliveHttpClient,
    decode_error_body,
    format_error_detail,
    is_circuit_breaker_status,
)
from thinking_to.settings import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_TIMEOUT_S,
)
from thinking_to.translator import (
    DEFAULT_TEMPERATURE,
    TranslationResult,
    TranslatorError,
    _choose_unique_tag,
    _strip_outer_text_tag,
    _wrap_source_text,
    build_system_prompt,
)

_ERROR_INSPECT_MAX_BYTES = 4096

_GEMINI_25_RE = re.compile(r"^gemini-2\.5(?:[.-]|$)")
_GEMINI_3PLUS_RE = re.compile(r"^gemini-(?:[3-9]|\d{2,})(?:[.-]|$)")
_GEMINI_LATEST_ALIAS_RE = re.compile(r"^gemini-(?:[a-z0-9-]+-)?latest$")
_GEMINI_NON_THINKING_RE = re.compile(r"^gemini-(?:1(?:\.\d+)?|2\.0)(?:[.-]|$)")

_SAFETY_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "LANGUAGE",
    }
)

_GEMINI_25_EFFORT_BUDGETS: dict[str, int] = {
    "none": 0,
    "disabled": 0,
    "minimal": 512,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
    "dynamic": -1,
    "auto": -1,
}

_GEMINI_3PLUS_EFFORT_LEVELS: dict[str, str] = {
    "none": "MINIMAL",
    "disabled": "MINIMAL",
    "minimal": "MINIMAL",
    "low": "LOW",
    "medium": "MEDIUM",
    "high": "HIGH",
}


def _clean_model_name(model: str) -> str:
    raw = (model or "").strip()
    if raw.lower().startswith("models/"):
        raw = raw[len("models/") :].strip()
    if not raw:
        raise ValueError("model must not be empty for Gemini translation")
    return raw


def normalize_gemini_url(translator_url: str, model: str) -> str:
    """Normalize a Gemini endpoint URL to ``.../models/{model}:generateContent``.

    Rules:
    - Strips leading ``models/`` from ``model``; raises ``ValueError`` if empty.
    - Empty ``translator_url`` defaults to :data:`DEFAULT_GEMINI_URL`.
    - Non-HTTP(S) URLs or URLs without a host raise ``ValueError``.
    - Full URLs ending with ``:generateContent`` are kept as-is.
    - Bare host URLs (empty or ``/`` path) get ``/v1beta/models/{model}:generateContent``.
    - Paths ending with ``/models`` get ``/{model}:generateContent``.
    - Versioned bases (``.../v1beta``, ``.../v1``) or custom proxy bases get
      ``/models/{model}:generateContent`` appended.
    """
    clean_model = _clean_model_name(model)
    encoded_model = quote(clean_model, safe="-._~")

    raw = (translator_url or "").strip()
    if not raw:
        raw = DEFAULT_GEMINI_URL

    parts = urlsplit(raw)
    if (
        parts.scheme.lower() not in ("http", "https")
        or not parts.netloc
        or not parts.hostname
    ):
        raise ValueError(f"Invalid HTTP(S) Gemini translator_url: {raw!r}")

    path = parts.path.rstrip("/")
    if path.endswith(":generateContent"):
        final_path = path
    elif not path:
        final_path = f"/v1beta/models/{encoded_model}:generateContent"
    elif path.endswith("/models"):
        final_path = f"{path}/{encoded_model}:generateContent"
    else:
        final_path = f"{path}/models/{encoded_model}:generateContent"

    return urlunsplit((parts.scheme, parts.netloc, final_path, parts.query, ""))


def _is_thinking_model(model: str) -> bool:
    norm = (model or "").strip().lower()
    if norm.startswith("models/"):
        norm = norm[len("models/") :]
    if _GEMINI_NON_THINKING_RE.match(norm):
        return False
    return bool(
        _GEMINI_25_RE.match(norm)
        or _GEMINI_3PLUS_RE.match(norm)
        or _GEMINI_LATEST_ALIAS_RE.match(norm)
    )


def _build_thinking_config(
    model: str,
    reasoning_effort: Optional[str],
) -> Optional[dict[str, Any]]:
    """Build mutually exclusive ``thinkingConfig`` for ``model`` and ``reasoning_effort``.

    - Gemini 2.5 (``gemini-2.5-*``): uses ``thinkingBudget`` (``0`` for ``none``/``disabled``/empty).
    - Gemini 3.x/4.x+ (``gemini-3*``, ``gemini-4*``) and ``-latest`` aliases
      (e.g. ``gemini-flash-lite-latest``): uses ``thinkingLevel`` (``"MINIMAL"`` for ``none``/``disabled``/``minimal``/empty).
    - Older non-thinking models (``gemini-2.0-*``, ``gemini-1.5-*``): returns ``None``.
    """
    norm_model = (model or "").strip().lower()
    if norm_model.startswith("models/"):
        norm_model = norm_model[len("models/") :]

    effort = (reasoning_effort or "").strip().lower()

    if _GEMINI_NON_THINKING_RE.match(norm_model):
        return None

    if _GEMINI_25_RE.match(norm_model):
        if not effort:
            return {"thinkingBudget": 0}
        if effort in _GEMINI_25_EFFORT_BUDGETS:
            return {"thinkingBudget": _GEMINI_25_EFFORT_BUDGETS[effort]}
        try:
            budget = int(effort)
            return {"thinkingBudget": budget}
        except ValueError:
            return {"thinkingBudget": 0}

    if _GEMINI_3PLUS_RE.match(norm_model) or _GEMINI_LATEST_ALIAS_RE.match(norm_model):
        level = _GEMINI_3PLUS_EFFORT_LEVELS.get(effort, "MINIMAL")
        return {"thinkingLevel": level}

    return None


def _is_thinking_disabled(
    model: str,
    thinking_config: Optional[Mapping[str, Any]],
    *,
    thinking_config_stripped: bool = False,
) -> bool:
    """Return True when thinking is guaranteed disabled for auto ``maxOutputTokens`` sizing."""
    if thinking_config_stripped and _is_thinking_model(model):
        return False
    if isinstance(thinking_config, Mapping):
        if "thinkingBudget" in thinking_config:
            return thinking_config["thinkingBudget"] == 0
        if "thinkingLevel" in thinking_config:
            return False
    return not _is_thinking_model(model)


def _compute_auto_max_output_tokens(text: str, *, thinking_disabled: bool) -> int:
    if thinking_disabled:
        return max(256, min(4096, len(text) * 3))
    return max(2048, min(4096, len(text) * 6))


def _is_thinking_config_400(error_body: str) -> bool:
    """Return True when an HTTP 400 error indicates ``thinkingConfig`` rejection."""
    lower = (error_body or "").lower()
    if not lower:
        return False
    if "thinking" in lower:
        return True
    if (
        ("unknown name" in lower or "cannot find field" in lower)
        and "generationconfig" in lower
    ):
        return True
    return False


def _scrub_secret(message: str, api_key: str) -> str:
    """Ensure ``api_key`` never leaks into error messages or logs."""
    key = (api_key or "").strip()
    if key and key in message:
        return message.replace(key, "***")
    return message


@dataclass(slots=True)
class GeminiConfig:
    """Configuration for :class:`GeminiTranslator`.

    All credentials must be resolved by the caller (e.g. via Hermes
    ``secret_scope``) and passed in explicitly; this module never reads
    environment variables directly.
    """

    translator_url: str = ""
    model: str = DEFAULT_GEMINI_MODEL
    api_key: str = field(default="", repr=False)
    target_language: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    temperature: float = DEFAULT_TEMPERATURE
    reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT
    preserve_original_on_error: bool = True
    system_prompt: Optional[str] = None
    extra_headers: Optional[dict[str, str]] = None
    max_tokens: Optional[int] = None
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    circuit_breaker_threshold: int = DEFAULT_CIRCUIT_BREAKER_THRESHOLD
    circuit_breaker_cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S


@dataclass(frozen=True, slots=True)
class _ParsedGeminiResponse:
    text: str
    finish_reason: Optional[str]
    thoughts_token_count: int
    block_reason: Optional[str]


def _parse_gemini_response(data: Any) -> _ParsedGeminiResponse:
    """Parse a Gemini ``generateContent`` JSON response, skipping ``thought: true`` parts."""
    if not isinstance(data, Mapping):
        raise ValueError("Gemini response JSON root must be an object")

    if "error" in data and data["error"] is not None:
        err = data["error"]
        if isinstance(err, Mapping):
            msg = err.get("message") or json.dumps(err, ensure_ascii=False)
        else:
            msg = str(err)
        raise ValueError(f"Gemini API error payload: {msg}")

    thoughts_token_count = 0
    usage = data.get("usageMetadata")
    if isinstance(usage, Mapping):
        raw_thoughts = usage.get("thoughtsTokenCount")
        if isinstance(raw_thoughts, int) and not isinstance(raw_thoughts, bool) and raw_thoughts > 0:
            thoughts_token_count = raw_thoughts

    block_reason: Optional[str] = None
    prompt_feedback = data.get("promptFeedback")
    if isinstance(prompt_feedback, Mapping):
        raw_block = prompt_feedback.get("blockReason")
        if isinstance(raw_block, str) and raw_block.strip():
            block_reason = raw_block.strip()

    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        if block_reason:
            return _ParsedGeminiResponse(
                text="",
                finish_reason=None,
                thoughts_token_count=thoughts_token_count,
                block_reason=block_reason,
            )
        raise ValueError("Gemini response JSON missing non-empty 'candidates' list")

    first = candidates[0]
    if not isinstance(first, Mapping):
        raise ValueError("Gemini response candidates[0] must be an object")

    finish_reason_raw = first.get("finishReason")
    finish_reason = (
        finish_reason_raw.strip()
        if isinstance(finish_reason_raw, str) and finish_reason_raw.strip()
        else None
    )

    text_parts: list[str] = []
    content = first.get("content")
    if isinstance(content, Mapping):
        parts = content.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, Mapping):
                    continue
                if part.get("thought") is True:
                    continue
                part_text = part.get("text")
                if isinstance(part_text, str):
                    text_parts.append(part_text)

    return _ParsedGeminiResponse(
        text="".join(text_parts),
        finish_reason=finish_reason,
        thoughts_token_count=thoughts_token_count,
        block_reason=block_reason,
    )


def _should_retry_starved_response(parsed: _ParsedGeminiResponse) -> bool:
    """Return True when empty non-thought text resulted from ``MAX_TOKENS`` or thinking tokens."""
    if parsed.text.strip():
        return False
    if parsed.block_reason:
        return False
    if parsed.finish_reason and parsed.finish_reason.upper() in _SAFETY_FINISH_REASONS:
        return False
    if parsed.finish_reason and parsed.finish_reason.upper() == "MAX_TOKENS":
        return True
    return parsed.thoughts_token_count > 0


def _build_starved_retry_payload(
    payload: Mapping[str, Any],
    configured_max_tokens: Optional[int],
) -> Optional[dict[str, Any]]:
    """Build a single retry payload with ``maxOutputTokens`` removed or expanded."""
    gen_cfg = payload.get("generationConfig")
    if not isinstance(gen_cfg, Mapping) or "maxOutputTokens" not in gen_cfg:
        return None

    new_gen = dict(gen_cfg)
    if configured_max_tokens is None:
        new_gen.pop("maxOutputTokens", None)
    else:
        current = new_gen.get("maxOutputTokens")
        if isinstance(current, int) and current > 0:
            new_gen["maxOutputTokens"] = max(4096, current * 2)
        else:
            return None

    retried = dict(payload)
    retried["generationConfig"] = new_gen
    return retried


class GeminiTranslator:
    """Direct HTTP/1.1 keep-alive Google Gemini REST API translation client."""

    def __init__(
        self,
        config: Optional[GeminiConfig] = None,
        *,
        translator_url: str = "",
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: str = "",
        target_language: str = "",
        timeout_s: float = DEFAULT_TIMEOUT_S,
        temperature: float = DEFAULT_TEMPERATURE,
        reasoning_effort: Optional[str] = DEFAULT_REASONING_EFFORT,
        preserve_original_on_error: bool = True,
        system_prompt: Optional[str] = None,
        extra_headers: Optional[dict[str, str]] = None,
        max_tokens: Optional[int] = None,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        circuit_breaker_threshold: int = DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
        circuit_breaker_cooldown_s: float = DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    ) -> None:
        if config is None:
            config = GeminiConfig(
                translator_url=translator_url,
                model=model,
                api_key=api_key,
                target_language=target_language,
                timeout_s=timeout_s,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                preserve_original_on_error=preserve_original_on_error,
                system_prompt=system_prompt,
                extra_headers=extra_headers,
                max_tokens=max_tokens,
                max_response_bytes=max_response_bytes,
                circuit_breaker_threshold=circuit_breaker_threshold,
                circuit_breaker_cooldown_s=circuit_breaker_cooldown_s,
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
        self._rejected_lock = threading.Lock()
        self._stripped_thinking_config: set[tuple[str, str]] = set()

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

    def __enter__(self) -> GeminiTranslator:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def _build_prompt_and_user_content(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
        context: Optional[str] = None,
        in_code_fence: bool = False,
    ) -> tuple[str, str, str]:
        lang = (target_language or self.config.target_language or "").strip()
        clean_context = (
            context.strip() if isinstance(context, str) and context.strip() else None
        )

        source_tag = _choose_unique_tag("text", "source_text", text, clean_context or "")
        context_tag: Optional[str] = None
        if clean_context is not None:
            context_tag = _choose_unique_tag(
                "context",
                "context",
                clean_context,
                text,
                forbidden={source_tag},
            )

        if self.config.system_prompt:
            prompt = self.config.system_prompt
            if source_tag != "text":
                prompt = re.sub(r"<text>", f"<{source_tag}>", prompt, flags=re.IGNORECASE)
                prompt = re.sub(r"</text>", f"</{source_tag}>", prompt, flags=re.IGNORECASE)
            if context_tag:
                prompt += (
                    f"\n- A read-only <{context_tag}>...</{context_tag}> block precedes "
                    f"<{source_tag}>...</{source_tag}> solely for continuity; use it only "
                    f"for context and translate ONLY the <{source_tag}>...</{source_tag}> block."
                )
            if in_code_fence:
                prompt += (
                    f"\n- The fragment inside <{source_tag}>...</{source_tag}> starts inside "
                    "an open fenced code block; preserve all code lines and indentation verbatim."
                )
        else:
            prompt = build_system_prompt(
                lang,
                source_tag=source_tag,
                context_tag=context_tag,
                in_code_fence=in_code_fence,
            )

        user_content = _wrap_source_text(
            text,
            source_tag=source_tag,
            context=clean_context,
            context_tag=context_tag,
        )
        return prompt, user_content, source_tag

    def _build_payload_with_meta(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
        context: Optional[str] = None,
        in_code_fence: bool = False,
        strip_thinking_config: bool = False,
    ) -> tuple[dict[str, Any], str]:
        system_prompt, user_content, source_tag = self._build_prompt_and_user_content(
            text,
            target_language=target_language,
            context=context,
            in_code_fence=in_code_fence,
        )

        model_name = (self.config.model or DEFAULT_GEMINI_MODEL).strip()
        thinking_cfg: Optional[dict[str, Any]] = None
        if not strip_thinking_config:
            thinking_cfg = _build_thinking_config(
                model_name, self.config.reasoning_effort
            )

        generation_config: dict[str, Any] = {
            "temperature": self.config.temperature,
        }
        if thinking_cfg is not None:
            generation_config["thinkingConfig"] = thinking_cfg

        if self.config.max_tokens is None:
            thinking_disabled = _is_thinking_disabled(
                model_name,
                thinking_cfg,
                thinking_config_stripped=strip_thinking_config,
            )
            generation_config["maxOutputTokens"] = _compute_auto_max_output_tokens(
                text, thinking_disabled=thinking_disabled
            )
        elif self.config.max_tokens > 0:
            generation_config["maxOutputTokens"] = int(self.config.max_tokens)

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_content}]}],
            "generationConfig": generation_config,
        }
        return payload, source_tag

    def build_payload(
        self,
        text: str,
        *,
        target_language: Optional[str] = None,
        context: Optional[str] = None,
        in_code_fence: bool = False,
    ) -> dict[str, Any]:
        """Build the native Gemini ``generateContent`` JSON request payload."""
        payload, _ = self._build_payload_with_meta(
            text,
            target_language=target_language,
            context=context,
            in_code_fence=in_code_fence,
        )
        return payload

    def _build_headers(self, api_key: str) -> dict[str, str]:
        headers: dict[str, str] = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
            "User-Agent": f"thinking-to/{__version__}",
        }
        if self.config.extra_headers:
            existing_lower = {k.lower(): k for k in headers}
            for hk, hv in self.config.extra_headers.items():
                hk_l = hk.lower()
                if hk_l == "x-goog-api-key" and api_key:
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
        """Translate a reasoning fragment synchronously via Gemini REST ``generateContent``.

        Blank input is returned immediately with ``skipped=True`` without any HTTP call.
        On error (or when the circuit breaker is open), returns a fail-open
        :class:`TranslationResult` with ``fallback=True`` when
        ``preserve_original_on_error`` is True; otherwise raises :class:`TranslatorError`.
        """
        lang = (target_language or self.config.target_language or "").strip()
        raw_model = (self.config.model or "").strip()
        model_label = (
            raw_model[len("models/") :].strip()
            if raw_model.lower().startswith("models/")
            else raw_model
        )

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

        started = time.perf_counter()
        return self._translate_via_http(
            text,
            lang,
            started,
            context=context,
            in_code_fence=in_code_fence,
        )

    def _translate_via_http(
        self,
        text: str,
        lang: str,
        started: float,
        *,
        context: Optional[str] = None,
        in_code_fence: bool = False,
    ) -> TranslationResult:
        api_key = (self.config.api_key or "").strip()
        raw_model = (self.config.model or "").strip()
        model_label = (
            raw_model[len("models/") :].strip()
            if raw_model.lower().startswith("models/")
            else raw_model
        )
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
                    "Gemini api_key is missing; set api_key_env (e.g. GEMINI_API_KEY) via secret_scope"
                )

            clean_model = _clean_model_name(self.config.model)
            model_label = clean_model
            endpoint = normalize_gemini_url(self.config.translator_url, clean_model)

            if self.config.timeout_s <= 0:
                raise ValueError(
                    f"timeout_s must be positive, got {self.config.timeout_s}"
                )

            deadline = started + self.config.timeout_s
            cache_key = (endpoint, clean_model)
            with self._rejected_lock:
                cached_strip = cache_key in self._stripped_thinking_config

            payload, source_tag = self._build_payload_with_meta(
                text,
                target_language=lang,
                context=context,
                in_code_fence=in_code_fence,
                strip_thinking_config=cached_strip,
            )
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

            # Retry once without thinkingConfig if HTTP 400 rejects it, and cache per (endpoint, model).
            gen_cfg = payload.get("generationConfig")
            if (
                resp.status == 400
                and isinstance(gen_cfg, Mapping)
                and "thinkingConfig" in gen_cfg
                and (deadline - time.perf_counter()) > 0.0
            ):
                inspect_body = decode_error_body(
                    resp.body, max_bytes=_ERROR_INSPECT_MAX_BYTES
                )
                if _is_thinking_config_400(inspect_body):
                    with self._rejected_lock:
                        self._stripped_thinking_config.add(cache_key)
                    new_gen = {
                        k: v for k, v in gen_cfg.items() if k != "thinkingConfig"
                    }
                    if self.config.max_tokens is None:
                        thinking_disabled = _is_thinking_disabled(
                            clean_model,
                            None,
                            thinking_config_stripped=True,
                        )
                        new_gen["maxOutputTokens"] = _compute_auto_max_output_tokens(
                            text, thinking_disabled=thinking_disabled
                        )
                    payload = dict(payload)
                    payload["generationConfig"] = new_gen
                    retry_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    resp = self._http.post(
                        endpoint,
                        retry_body,
                        headers,
                        deadline=deadline,
                        timeout_s=self.config.timeout_s,
                        max_response_bytes=self.config.max_response_bytes,
                    )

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

            parsed_json = json.loads(resp.body.decode("utf-8"))
            parsed = _parse_gemini_response(parsed_json)

            if (
                _should_retry_starved_response(parsed)
                and (deadline - time.perf_counter()) > 0.0
            ):
                retry_payload = _build_starved_retry_payload(
                    payload, self.config.max_tokens
                )
                if retry_payload is not None:
                    retry_body = json.dumps(retry_payload, ensure_ascii=False).encode(
                        "utf-8"
                    )
                    resp = self._http.post(
                        endpoint,
                        retry_body,
                        headers,
                        deadline=deadline,
                        timeout_s=self.config.timeout_s,
                        max_response_bytes=self.config.max_response_bytes,
                    )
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
                            self._circuit_breaker.record_failure(
                                msg, is_probe=is_probe
                            )
                            probe_settled = True
                        raise TranslatorError(msg, status_code=resp.status)
                    parsed_json = json.loads(resp.body.decode("utf-8"))
                    parsed = _parse_gemini_response(parsed_json)

            if not parsed.text.strip():
                if parsed.block_reason:
                    raise ValueError(
                        f"Gemini prompt blocked (blockReason={parsed.block_reason})"
                    )
                details: list[str] = []
                if parsed.finish_reason:
                    details.append(f"finishReason={parsed.finish_reason}")
                if parsed.thoughts_token_count > 0:
                    details.append(
                        f"thoughtsTokenCount={parsed.thoughts_token_count}"
                    )
                if details:
                    raise ValueError(
                        f"Gemini response translation content is empty ({', '.join(details)})"
                    )
                raise ValueError("Gemini response translation content is empty")

            translated = _strip_outer_text_tag(parsed.text, tag=source_tag)

            self._circuit_breaker.record_success()
            probe_settled = True

            latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return TranslationResult(
                text=translated,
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
            msg = _scrub_secret(f"Invalid Gemini response or config: {exc}", api_key)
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
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GEMINI_URL",
    "GeminiConfig",
    "GeminiTranslator",
    "normalize_gemini_url",
]
