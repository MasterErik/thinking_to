"""Configuration loading and secret resolution for the ``thinking-to`` plugin.

Uses only the Hermes Public Plugin API (``agent.secret_scope``,
``hermes_constants``) with clean fallbacks so the module remains testable and
importable without Hermes installed and compatible with both ``in_process`` and
``host`` plugin isolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit

DEFAULT_ENABLED = True
DEFAULT_TARGET_LANGUAGE = "ru"
DEFAULT_MODE = "observer"
DEFAULT_TRANSLATOR_MODEL = "openai/gpt-oss-120b"
DEFAULT_BUFFER_MIN_CHARS = 120
DEFAULT_BUFFER_MAX_CHARS = 450
DEFAULT_FLUSH_IDLE_MS = 700
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_PRESERVE_ORIGINAL_ON_ERROR = True
DEFAULT_KEEP_HISTORY_COUNT = 50
DEFAULT_WRITE_LIVE_LOG = False
DEFAULT_REASONING_EFFORT = "none"

VALID_MODES = frozenset({"observer"})
_LANGUAGE_CODE_RE = re.compile(r"^[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})*$")


def validate_translator_url(url: str) -> Optional[str]:
    """Validate ``translator_url``; return an error message or ``None`` if valid."""
    raw = (url or "").strip()
    if not raw:
        return (
            "translator_url is required; set "
            "plugins.entries.thinking-to.settings.translator_url in config.yaml."
        )
    parts = urlsplit(raw)
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc or not parts.hostname:
        return f"translator_url must be a valid http(s) URL, got {raw!r}."
    return None


def validate_language_code(lang: str) -> Optional[str]:
    """Validate a BCP-47/ISO language code; return an error message or ``None`` if valid."""
    raw = (lang or "").strip()
    if not raw:
        return "target_language must not be empty."
    if not _LANGUAGE_CODE_RE.match(raw):
        return f"target_language must be a valid language code (e.g. ru, en, uk, de, pt-BR), got {raw!r}."
    return None


@dataclass(slots=True)
class PluginSettings:
    """Resolved runtime settings for ``thinking-to``."""

    enabled: bool = DEFAULT_ENABLED
    target_language: str = DEFAULT_TARGET_LANGUAGE
    mode: str = DEFAULT_MODE
    translator_url: str = ""
    translator_model: str = DEFAULT_TRANSLATOR_MODEL
    api_key_env: str = ""
    buffer_min_chars: int = DEFAULT_BUFFER_MIN_CHARS
    buffer_max_chars: int = DEFAULT_BUFFER_MAX_CHARS
    flush_idle_ms: int = DEFAULT_FLUSH_IDLE_MS
    timeout_s: float = DEFAULT_TIMEOUT_S
    preserve_original_on_error: bool = DEFAULT_PRESERVE_ORIGINAL_ON_ERROR
    keep_history_count: int = DEFAULT_KEEP_HISTORY_COUNT
    write_live_log: bool = DEFAULT_WRITE_LIVE_LOG
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    api_key: str = field(default="", repr=False)

    @property
    def is_configured(self) -> bool:
        """Return True when ``translator_url`` is present and valid."""
        return validate_translator_url(self.translator_url) is None

    def missing_required_settings(self) -> tuple[str, ...]:
        """Return names of required settings that are currently missing/empty."""
        missing: list[str] = []
        if not (self.translator_url or "").strip():
            missing.append("translator_url")
        return tuple(missing)

    def validation_errors(self) -> tuple[str, ...]:
        """Return human-readable validation errors for URL and language settings."""
        errors: list[str] = []
        url_err = validate_translator_url(self.translator_url)
        if url_err:
            errors.append(url_err)
        lang_err = validate_language_code(self.target_language)
        if lang_err:
            errors.append(lang_err)
        return tuple(errors)

    def missing_config_message(self) -> str:
        """Return a user-facing prompt explaining missing or invalid config, or ``""``."""
        return format_missing_config_message(self)


def format_missing_config_message(settings: PluginSettings) -> str:
    """Build a user-facing prompt asking to fill in required ``thinking-to`` settings."""
    if "translator_url" in settings.missing_required_settings():
        return (
            "thinking-to is not configured: please set "
            "plugins.entries.thinking-to.settings.translator_url "
            "(OpenAI-compatible endpoint URL) in config.yaml."
        )
    errors = settings.validation_errors()
    if errors:
        return f"thinking-to configuration error: {'; '.join(errors)}"
    return ""


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("1", "true", "yes", "on"):
            return True
        if norm in ("0", "false", "no", "off"):
            return False
    return default


def _as_int(value: Any, default: int, *, minimum: Optional[int] = None) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _as_float(value: Any, default: float, *, minimum: Optional[float] = None) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        return minimum
    return parsed


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def get_hermes_home_key() -> str:
    """Return the active Hermes profile key via Public API, or ``'default'``."""
    try:
        from hermes_constants import hermes_home_key

        key = hermes_home_key()
        return str(key) if key else "default"
    except Exception:
        return "default"


def _default_get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    if not name:
        return default
    try:
        from agent.secret_scope import get_secret

        return get_secret(name, default)
    except Exception:
        return default


def load_settings(
    ctx: Any = None,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
    hermes_config: Optional[Mapping[str, Any]] = None,
    secret_getter: Optional[Callable[[str, Optional[str]], Optional[str]]] = None,
) -> PluginSettings:
    """Load :class:`PluginSettings` strictly from ``ctx.get_config`` (and ``overrides``).

    Does NOT fall back to unrelated ``auxiliary.*`` config blocks and NEVER reads
    plaintext ``api_key`` from ``config.yaml``. Secrets are resolved strictly
    through ``secret_getter`` (defaulting to ``agent.secret_scope.get_secret``),
    never via ``os.environ``.

    ``hermes_config`` is accepted solely for call-site compatibility and ignored.
    """
    del hermes_config  # Intentionally unused: no cross-block auxiliary fallback.

    def _raw_get(key: str) -> Any:
        if overrides is not None and key in overrides:
            return overrides[key]
        if ctx is not None and hasattr(ctx, "get_config"):
            return ctx.get_config(key, None)
        return None

    get_secret_fn = secret_getter or _default_get_secret

    raw_mode = _as_str(_raw_get("mode"), DEFAULT_MODE).lower()
    mode = raw_mode if raw_mode in VALID_MODES else DEFAULT_MODE

    raw_lang = _as_str(_raw_get("target_language"), DEFAULT_TARGET_LANGUAGE)
    translator_url = _as_str(_raw_get("translator_url"))
    translator_model = _as_str(_raw_get("translator_model"), DEFAULT_TRANSLATOR_MODEL)
    api_key_env = _as_str(_raw_get("api_key_env"))

    raw_timeout = _raw_get("timeout_s")
    if raw_timeout is not None and str(raw_timeout).strip() != "":
        timeout_s = _as_float(raw_timeout, DEFAULT_TIMEOUT_S, minimum=0.1)
    else:
        timeout_s = DEFAULT_TIMEOUT_S

    raw_reasoning = _raw_get("reasoning_effort")
    if raw_reasoning is not None and str(raw_reasoning).strip() != "":
        reasoning_effort = _as_str(raw_reasoning, DEFAULT_REASONING_EFFORT)
    else:
        reasoning_effort = DEFAULT_REASONING_EFFORT

    # Resolve API key strictly via secret_scope (never os.environ or config.yaml)
    resolved_api_key = ""
    if api_key_env:
        secret_val = get_secret_fn(api_key_env, None)
        if secret_val:
            resolved_api_key = str(secret_val).strip()

    buffer_min = _as_int(
        _raw_get("buffer_min_chars"), DEFAULT_BUFFER_MIN_CHARS, minimum=1
    )
    buffer_max = _as_int(
        _raw_get("buffer_max_chars"), DEFAULT_BUFFER_MAX_CHARS, minimum=buffer_min
    )

    return PluginSettings(
        enabled=_as_bool(_raw_get("enabled"), DEFAULT_ENABLED),
        target_language=raw_lang,
        mode=mode,
        translator_url=translator_url,
        translator_model=translator_model,
        api_key_env=api_key_env,
        buffer_min_chars=buffer_min,
        buffer_max_chars=buffer_max,
        flush_idle_ms=_as_int(_raw_get("flush_idle_ms"), DEFAULT_FLUSH_IDLE_MS, minimum=0),
        timeout_s=timeout_s,
        preserve_original_on_error=_as_bool(
            _raw_get("preserve_original_on_error"), DEFAULT_PRESERVE_ORIGINAL_ON_ERROR
        ),
        keep_history_count=_as_int(
            _raw_get("keep_history_count"), DEFAULT_KEEP_HISTORY_COUNT, minimum=0
        ),
        write_live_log=_as_bool(_raw_get("write_live_log"), DEFAULT_WRITE_LIVE_LOG),
        reasoning_effort=reasoning_effort,
        api_key=resolved_api_key,
    )


__all__ = [
    "DEFAULT_BUFFER_MAX_CHARS",
    "DEFAULT_BUFFER_MIN_CHARS",
    "DEFAULT_ENABLED",
    "DEFAULT_FLUSH_IDLE_MS",
    "DEFAULT_KEEP_HISTORY_COUNT",
    "DEFAULT_MODE",
    "DEFAULT_PRESERVE_ORIGINAL_ON_ERROR",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_TARGET_LANGUAGE",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_TRANSLATOR_MODEL",
    "DEFAULT_WRITE_LIVE_LOG",
    "PluginSettings",
    "VALID_MODES",
    "format_missing_config_message",
    "get_hermes_home_key",
    "load_settings",
    "validate_language_code",
    "validate_translator_url",
]
