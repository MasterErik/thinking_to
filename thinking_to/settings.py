"""Configuration loading and secret resolution for the ``thinking-to`` plugin.

Uses only the Hermes Public Plugin API (``agent.secret_scope``,
``hermes_constants``) with clean fallbacks so the module remains testable and
importable without Hermes installed. At runtime ``in_process`` plugin isolation
is required so ``ctx.post_message`` can route notices to the bound CLI session.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit

DEFAULT_ENABLED = True
DEFAULT_TRANSLATOR_BACKEND = "openai"
SUPPORTED_TRANSLATOR_BACKENDS = ("openai", "deepl", "gemini")
DEFAULT_DEEPL_FREE_URL = "https://api-free.deepl.com/v2/translate"
DEFAULT_DEEPL_PRO_URL = "https://api.deepl.com/v2/translate"
DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-lite"
DEFAULT_TRANSLATOR_MODEL = "openai/gpt-oss-120b"
DEFAULT_BUFFER_MIN_CHARS = 120
DEFAULT_BUFFER_MAX_CHARS = 600
DEFAULT_ADAPTIVE_CHUNKING = True
DEFAULT_FLUSH_IDLE_MS = 700
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_PRESERVE_ORIGINAL_ON_ERROR = True
DEFAULT_KEEP_HISTORY_COUNT = 50
DEFAULT_WRITE_LIVE_LOG = False
DEFAULT_REASONING_EFFORT = "none"
DEFAULT_AUTO_DETECT_LANGUAGE = True
DEFAULT_MAX_CONCURRENCY = 2
MIN_MAX_CONCURRENCY = 1
MAX_MAX_CONCURRENCY = 4
DEFAULT_DRAIN_ON_STREAM_END_MS = 0
MIN_DRAIN_ON_STREAM_END_MS = 0
MAX_DRAIN_ON_STREAM_END_MS = 10000

_LANGUAGE_CODE_RE = re.compile(r"^[A-Za-z]{2,3}(?:[-_][A-Za-z0-9]{2,8})*$")


def validate_translator_backend(backend: str) -> Optional[str]:
    """Validate ``translator_backend``; return an error message or ``None`` if valid."""
    raw = (backend or "").strip().lower()
    if raw in SUPPORTED_TRANSLATOR_BACKENDS:
        return None
    supported = ", ".join(repr(item) for item in SUPPORTED_TRANSLATOR_BACKENDS)
    return f"translator_backend must be one of {supported}, got {(backend or '').strip()!r}."


def resolve_deepl_default_url(api_key: str) -> str:
    """Return the default DeepL v2 translate endpoint for Free (``:fx``/unset) or Pro keys."""
    key = (api_key or "").strip()
    if not key or key.endswith(":fx"):
        return DEFAULT_DEEPL_FREE_URL
    return DEFAULT_DEEPL_PRO_URL


def default_translator_model_for_backend(backend: str) -> str:
    """Return the default ``translator_model`` for the given ``translator_backend``."""
    if (backend or "").strip().lower() == "gemini":
        return DEFAULT_GEMINI_MODEL
    return DEFAULT_TRANSLATOR_MODEL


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
        return (
            "target_language is required; set "
            "plugins.entries.thinking-to.settings.target_language in config.yaml."
        )
    if not _LANGUAGE_CODE_RE.match(raw):
        return f"target_language must be a valid language code (e.g. ru, en, uk, de, pt-BR), got {raw!r}."
    return None


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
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
    return None


def _load_hermes_config_readonly() -> Optional[Mapping[str, Any]]:
    try:
        from hermes_cli import config as config_mod

        cfg = config_mod.load_config_readonly()
        return cfg if isinstance(cfg, Mapping) else None
    except Exception:
        return None


def resolve_cli_show_reasoning(
    hermes_config: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Resolve effective ``hermes-cli`` ``show_reasoning`` flag.

    Matches Hermes CLI precedence:
    ``display.platforms.cli.show_reasoning`` -> ``display.show_reasoning`` -> ``True``.
    """
    cfg = hermes_config if hermes_config is not None else _load_hermes_config_readonly()
    if not isinstance(cfg, Mapping):
        return True
    display = cfg.get("display")
    if not isinstance(display, Mapping):
        return True
    platforms = display.get("platforms")
    if isinstance(platforms, Mapping):
        cli_cfg = platforms.get("cli")
        if isinstance(cli_cfg, Mapping) and "show_reasoning" in cli_cfg:
            cli_val = _coerce_optional_bool(cli_cfg.get("show_reasoning"))
            if cli_val is not None:
                return cli_val
    if "show_reasoning" in display:
        global_val = _coerce_optional_bool(display.get("show_reasoning"))
        if global_val is not None:
            return global_val
    return True


def resolve_stream_reasoning_deltas(
    hermes_config: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Return effective ``plugins.stream_reasoning_deltas`` flag (default False)."""
    cfg = hermes_config if hermes_config is not None else _load_hermes_config_readonly()
    if not isinstance(cfg, Mapping):
        return False
    plugins_cfg = cfg.get("plugins")
    if not isinstance(plugins_cfg, Mapping):
        return False
    val = _coerce_optional_bool(plugins_cfg.get("stream_reasoning_deltas"))
    return bool(val) if val is not None else False


def format_show_reasoning_required_message() -> str:
    """Return user-facing error explaining that CLI ``show_reasoning`` must be off."""
    return (
        "thinking-to refused to activate: CLI show_reasoning must be off. "
        "Run `hermes config set display.platforms.cli.show_reasoning false` "
        "(or `/reasoning off` in hermes-cli) and restart."
    )


@dataclass(slots=True)
class PluginSettings:
    """Resolved runtime settings for ``thinking-to``."""

    enabled: bool = DEFAULT_ENABLED
    target_language: str = ""
    translator_backend: str = DEFAULT_TRANSLATOR_BACKEND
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
    auto_detect_language: bool = DEFAULT_AUTO_DETECT_LANGUAGE
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    drain_on_stream_end_ms: int = DEFAULT_DRAIN_ON_STREAM_END_MS
    adaptive_chunking: bool = DEFAULT_ADAPTIVE_CHUNKING
    api_key: str = field(default="", repr=False)

    @property
    def _normalized_backend(self) -> str:
        return (self.translator_backend or "").strip().lower()

    @property
    def effective_translator_url(self) -> str:
        """Return the active translator endpoint URL for the configured backend."""
        raw_url = (self.translator_url or "").strip()
        if raw_url:
            return raw_url
        if self._normalized_backend == "deepl":
            return resolve_deepl_default_url(self.api_key)
        if self._normalized_backend == "gemini":
            return DEFAULT_GEMINI_URL
        return ""

    @property
    def is_configured(self) -> bool:
        """Return True when the active backend and required settings are valid."""
        return not self.validation_errors()

    def missing_required_settings(self) -> tuple[str, ...]:
        """Return names of required settings that are currently missing/empty."""
        missing: list[str] = []
        backend = self._normalized_backend
        if backend == "openai":
            if not (self.translator_url or "").strip():
                missing.append("translator_url")
            if not (self.target_language or "").strip():
                missing.append("target_language")
        elif backend in ("deepl", "gemini"):
            if not (self.target_language or "").strip():
                missing.append("target_language")
            if not (self.api_key_env or "").strip() and not (self.api_key or "").strip():
                missing.append("api_key_env")
        else:
            if not (self.target_language or "").strip():
                missing.append("target_language")
        return tuple(missing)

    def validation_errors(self) -> tuple[str, ...]:
        """Return human-readable validation errors for backend, URL, key, and language settings."""
        errors: list[str] = []
        backend_err = validate_translator_backend(self.translator_backend)
        if backend_err:
            errors.append(backend_err)

        backend = self._normalized_backend
        if backend == "openai":
            url_err = validate_translator_url(self.translator_url)
            if url_err:
                errors.append(url_err)
        elif backend == "deepl":
            if (self.translator_url or "").strip():
                url_err = validate_translator_url(self.translator_url)
                if url_err:
                    errors.append(url_err)
            if not (self.api_key_env or "").strip() and not (self.api_key or "").strip():
                errors.append(
                    "api_key_env is required for translator_backend='deepl'; set "
                    "plugins.entries.thinking-to.settings.api_key_env in config.yaml "
                    "(e.g. DEEPL_API_KEY)."
                )
        elif backend == "gemini":
            if (self.translator_url or "").strip():
                url_err = validate_translator_url(self.translator_url)
                if url_err:
                    errors.append(url_err)
            if not (self.api_key_env or "").strip() and not (self.api_key or "").strip():
                errors.append(
                    "api_key_env is required for translator_backend='gemini'; set "
                    "plugins.entries.thinking-to.settings.api_key_env in config.yaml "
                    "(e.g. GEMINI_API_KEY)."
                )
        else:
            if (self.translator_url or "").strip():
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

    def api_key_missing_warning(self) -> str:
        """Return a warning when ``api_key_env`` is set but resolved empty, or ``""``."""
        env_name = (self.api_key_env or "").strip()
        if env_name and not (self.api_key or "").strip():
            if self._normalized_backend == "deepl":
                return (
                    f"api_key_env is set to {env_name!r}, but no DeepL API key secret was resolved; "
                    f"DeepL API requests require an Authorization header and will fail without it."
                )
            if self._normalized_backend == "gemini":
                return (
                    f"api_key_env is set to {env_name!r}, but no Gemini API key secret was resolved; "
                    f"Gemini API requests require an x-goog-api-key header (e.g. GEMINI_API_KEY) "
                    f"and will fail without it."
                )
            return (
                f"api_key_env is set to {env_name!r}, but no secret was resolved; "
                f"translator requests will be sent without an Authorization header."
            )
        return ""


def format_missing_config_message(settings: PluginSettings) -> str:
    """Build a user-facing prompt asking to fill in required ``thinking-to`` settings."""
    missing = settings.missing_required_settings()
    if missing:
        keys = ", ".join(f"plugins.entries.thinking-to.settings.{k}" for k in missing)
        return f"thinking-to is not configured: please set {keys} in config.yaml."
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


def _as_int(
    value: Any,
    default: int,
    *,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and parsed < minimum:
        parsed = minimum
    if maximum is not None and parsed > maximum:
        parsed = maximum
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

    raw_lang = _as_str(_raw_get("target_language"))
    translator_backend = _as_str(
        _raw_get("translator_backend"), DEFAULT_TRANSLATOR_BACKEND
    ).lower()
    translator_url = _as_str(_raw_get("translator_url"))
    default_model = default_translator_model_for_backend(translator_backend)
    translator_model = _as_str(_raw_get("translator_model"), default_model)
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
        translator_backend=translator_backend,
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
        auto_detect_language=_as_bool(
            _raw_get("auto_detect_language"), DEFAULT_AUTO_DETECT_LANGUAGE
        ),
        max_concurrency=_as_int(
            _raw_get("max_concurrency"),
            DEFAULT_MAX_CONCURRENCY,
            minimum=MIN_MAX_CONCURRENCY,
            maximum=MAX_MAX_CONCURRENCY,
        ),
        drain_on_stream_end_ms=_as_int(
            _raw_get("drain_on_stream_end_ms"),
            DEFAULT_DRAIN_ON_STREAM_END_MS,
            minimum=MIN_DRAIN_ON_STREAM_END_MS,
            maximum=MAX_DRAIN_ON_STREAM_END_MS,
        ),
        adaptive_chunking=_as_bool(
            _raw_get("adaptive_chunking"), DEFAULT_ADAPTIVE_CHUNKING
        ),
        api_key=resolved_api_key,
    )


__all__ = [
    "DEFAULT_ADAPTIVE_CHUNKING",
    "DEFAULT_AUTO_DETECT_LANGUAGE",
    "DEFAULT_BUFFER_MAX_CHARS",
    "DEFAULT_BUFFER_MIN_CHARS",
    "DEFAULT_DEEPL_FREE_URL",
    "DEFAULT_DEEPL_PRO_URL",
    "DEFAULT_DRAIN_ON_STREAM_END_MS",
    "DEFAULT_ENABLED",
    "DEFAULT_FLUSH_IDLE_MS",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GEMINI_URL",
    "DEFAULT_KEEP_HISTORY_COUNT",
    "DEFAULT_MAX_CONCURRENCY",
    "DEFAULT_PRESERVE_ORIGINAL_ON_ERROR",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_TRANSLATOR_BACKEND",
    "DEFAULT_TRANSLATOR_MODEL",
    "DEFAULT_WRITE_LIVE_LOG",
    "MAX_DRAIN_ON_STREAM_END_MS",
    "MAX_MAX_CONCURRENCY",
    "MIN_DRAIN_ON_STREAM_END_MS",
    "MIN_MAX_CONCURRENCY",
    "PluginSettings",
    "SUPPORTED_TRANSLATOR_BACKENDS",
    "default_translator_model_for_backend",
    "format_missing_config_message",
    "format_show_reasoning_required_message",
    "get_hermes_home_key",
    "load_settings",
    "resolve_cli_show_reasoning",
    "resolve_deepl_default_url",
    "resolve_stream_reasoning_deltas",
    "validate_language_code",
    "validate_translator_backend",
    "validate_translator_url",
]
