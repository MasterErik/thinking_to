"""Configuration loading and secret resolution for the ``thinking-to`` plugin.

Uses only the Hermes Public Plugin API (``hermes_cli.config``,
``agent.secret_scope``, ``hermes_constants``) with clean fallbacks so the module
remains testable and importable without Hermes installed and compatible with both
``in_process`` and ``host`` plugin isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

DEFAULT_ENABLED = True
DEFAULT_TARGET_LANGUAGE = "ru"
DEFAULT_MODE = "observer"
DEFAULT_TRANSLATOR_MODEL = "openai/gpt-oss-120b"
DEFAULT_SKIP_RATIO = 0.35
DEFAULT_BUFFER_MIN_CHARS = 120
DEFAULT_BUFFER_MAX_CHARS = 450
DEFAULT_FLUSH_IDLE_MS = 700
DEFAULT_TIMEOUT_S = 6.0
DEFAULT_PRESERVE_ORIGINAL_ON_ERROR = True
DEFAULT_KEEP_HISTORY_COUNT = 50
DEFAULT_WRITE_LIVE_LOG = False
DEFAULT_REASONING_EFFORT = "none"

VALID_MODES = frozenset({"observer"})
_AUXILIARY_TASK_ORDER = (
    "thinking_to",
    "translation",
    "approval",
    "title_generation",
    "compression",
    "memory_query_rewrite",
)


@dataclass(slots=True)
class PluginSettings:
    """Resolved runtime settings for ``thinking-to``."""

    enabled: bool = DEFAULT_ENABLED
    target_language: str = DEFAULT_TARGET_LANGUAGE
    mode: str = DEFAULT_MODE
    provider_base_url: str = ""
    translator_model: str = DEFAULT_TRANSLATOR_MODEL
    api_key_env: str = ""
    skip_if_target_script_ratio: float = DEFAULT_SKIP_RATIO
    buffer_min_chars: int = DEFAULT_BUFFER_MIN_CHARS
    buffer_max_chars: int = DEFAULT_BUFFER_MAX_CHARS
    flush_idle_ms: int = DEFAULT_FLUSH_IDLE_MS
    timeout_s: float = DEFAULT_TIMEOUT_S
    preserve_original_on_error: bool = DEFAULT_PRESERVE_ORIGINAL_ON_ERROR
    keep_history_count: int = DEFAULT_KEEP_HISTORY_COUNT
    write_live_log: bool = DEFAULT_WRITE_LIVE_LOG
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    api_key: str = field(default="", repr=False)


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


def _default_load_hermes_config() -> Mapping[str, Any]:
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        return cfg if isinstance(cfg, Mapping) else {}
    except Exception:
        return {}


def _default_get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    if not name:
        return default
    try:
        from agent.secret_scope import get_secret

        return get_secret(name, default)
    except Exception:
        return default


def _iter_auxiliary_blocks(aux: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Collect candidate auxiliary config blocks in priority order."""
    blocks: list[Mapping[str, Any]] = []
    seen_ids: set[int] = set()

    # Dedicated or common fast task blocks first
    for key in _AUXILIARY_TASK_ORDER:
        candidate = aux.get(key)
        if isinstance(candidate, Mapping):
            blocks.append(candidate)
            seen_ids.add(id(candidate))

    # Flat keys directly on auxiliary (if present)
    if any(
        k in aux for k in ("base_url", "model", "api_key", "api_key_env", "timeout", "reasoning_effort")
    ):
        blocks.append(aux)
        seen_ids.add(id(aux))

    # Any remaining task dicts inside auxiliary
    for value in aux.values():
        if isinstance(value, Mapping) and id(value) not in seen_ids:
            blocks.append(value)
            seen_ids.add(id(value))

    return blocks


def _extract_auxiliary_fallback(hermes_config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract fallback connection/model fields from ``auxiliary`` config."""
    aux = hermes_config.get("auxiliary")
    if not isinstance(aux, Mapping):
        return {}

    blocks = _iter_auxiliary_blocks(aux)
    resolved: dict[str, Any] = {}

    # Pick the first configured block (non-empty base_url, model, or api_key) so
    # unconfigured Hermes defaults like approval(timeout=30, model="") don't
    # override plugin defaults.
    active_block: Optional[Mapping[str, Any]] = None
    for block in blocks:
        if (
            _as_str(block.get("base_url"))
            or _as_str(block.get("model"))
            or _as_str(block.get("api_key"))
            or _as_str(block.get("api_key_env"))
        ):
            active_block = block
            break

    if active_block is not None:
        if base_url := _as_str(active_block.get("base_url")):
            resolved["provider_base_url"] = base_url
        if model := _as_str(active_block.get("model")):
            resolved["translator_model"] = model
        if api_key_env := _as_str(active_block.get("api_key_env")):
            resolved["api_key_env"] = api_key_env
        if api_key := _as_str(active_block.get("api_key")):
            resolved["api_key"] = api_key
        if active_block.get("timeout") is not None:
            timeout_val = _as_float(active_block.get("timeout"), 0.0)
            if timeout_val > 0:
                resolved["timeout_s"] = timeout_val
        if re_effort := _as_str(active_block.get("reasoning_effort")):
            resolved["reasoning_effort"] = re_effort

    # Fill any still-missing fields across all blocks / top-level auxiliary
    if "provider_base_url" not in resolved:
        for block in blocks:
            if base_url := _as_str(block.get("base_url")):
                resolved["provider_base_url"] = base_url
                break

    if "translator_model" not in resolved:
        for block in blocks:
            if model := _as_str(block.get("model")):
                resolved["translator_model"] = model
                break
        if "translator_model" not in resolved:
            if or_model := _as_str(aux.get("openrouter_model")):
                resolved["translator_model"] = or_model

    if "api_key_env" not in resolved:
        for block in blocks:
            if api_key_env := _as_str(block.get("api_key_env")):
                resolved["api_key_env"] = api_key_env
                break

    if "api_key" not in resolved:
        for block in blocks:
            if api_key := _as_str(block.get("api_key")):
                resolved["api_key"] = api_key
                break

    return resolved


def load_settings(
    ctx: Any = None,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
    hermes_config: Optional[Mapping[str, Any]] = None,
    secret_getter: Optional[Callable[[str, Optional[str]], Optional[str]]] = None,
) -> PluginSettings:
    """Load :class:`PluginSettings` from ``ctx.get_config`` with ``auxiliary`` fallback.

    Secrets are resolved strictly through ``secret_getter`` (defaulting to
    ``agent.secret_scope.get_secret``), never via ``os.environ``.
    """

    def _raw_get(key: str) -> Any:
        if overrides is not None and key in overrides:
            return overrides[key]
        if ctx is not None and hasattr(ctx, "get_config"):
            return ctx.get_config(key, None)
        return None

    cfg_map = hermes_config if hermes_config is not None else _default_load_hermes_config()
    aux_fallback = _extract_auxiliary_fallback(cfg_map)
    get_secret_fn = secret_getter or _default_get_secret

    raw_mode = _as_str(_raw_get("mode"), DEFAULT_MODE).lower()
    mode = raw_mode if raw_mode in VALID_MODES else DEFAULT_MODE

    raw_lang = _as_str(_raw_get("target_language"), DEFAULT_TARGET_LANGUAGE)

    raw_base_url = _as_str(_raw_get("provider_base_url"))
    provider_base_url = raw_base_url or _as_str(aux_fallback.get("provider_base_url"))

    raw_model = _as_str(_raw_get("translator_model"))
    translator_model = (
        raw_model
        or _as_str(aux_fallback.get("translator_model"))
        or DEFAULT_TRANSLATOR_MODEL
    )

    raw_api_key_env = _as_str(_raw_get("api_key_env"))
    api_key_env = raw_api_key_env or _as_str(aux_fallback.get("api_key_env"))

    raw_timeout = _raw_get("timeout_s")
    if raw_timeout is not None and str(raw_timeout).strip() != "":
        timeout_s = _as_float(raw_timeout, DEFAULT_TIMEOUT_S, minimum=0.1)
    elif "timeout_s" in aux_fallback:
        timeout_s = _as_float(aux_fallback["timeout_s"], DEFAULT_TIMEOUT_S, minimum=0.1)
    else:
        timeout_s = DEFAULT_TIMEOUT_S

    raw_reasoning = _raw_get("reasoning_effort")
    if raw_reasoning is not None and str(raw_reasoning).strip() != "":
        reasoning_effort = _as_str(raw_reasoning, DEFAULT_REASONING_EFFORT)
    elif "reasoning_effort" in aux_fallback:
        reasoning_effort = _as_str(aux_fallback["reasoning_effort"], DEFAULT_REASONING_EFFORT)
    else:
        reasoning_effort = DEFAULT_REASONING_EFFORT

    # Resolve API key strictly via secret_scope (never os.environ)
    resolved_api_key = ""
    if api_key_env:
        secret_val = get_secret_fn(api_key_env, None)
        if secret_val:
            resolved_api_key = str(secret_val).strip()
    if not resolved_api_key and aux_fallback.get("api_key"):
        resolved_api_key = _as_str(aux_fallback.get("api_key"))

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
        provider_base_url=provider_base_url,
        translator_model=translator_model,
        api_key_env=api_key_env,
        skip_if_target_script_ratio=_as_float(
            _raw_get("skip_if_target_script_ratio"), DEFAULT_SKIP_RATIO, minimum=0.0
        ),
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
    "DEFAULT_SKIP_RATIO",
    "DEFAULT_TARGET_LANGUAGE",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_TRANSLATOR_MODEL",
    "DEFAULT_WRITE_LIVE_LOG",
    "PluginSettings",
    "VALID_MODES",
    "get_hermes_home_key",
    "load_settings",
]
