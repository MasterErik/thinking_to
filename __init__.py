"""Hermes Agent plugin entry point for ``thinking-to``.

Translates LLM internal reasoning streams into a configured target language
using only the Hermes Public Plugin API (compatible with both ``in_process``
and ``host`` plugin isolation).
"""

from __future__ import annotations

import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# Ensure the plugin directory itself is importable when Hermes loads __init__.py
# via importlib.util.spec_from_file_location without adding the folder to sys.path.
_PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

from thinking_to.pipeline import ReasoningPipeline, StreamKey
from thinking_to.settings import get_hermes_home_key, load_settings

try:
    from plugins.plugin_utils import SingletonSlot
except ImportError:  # pragma: no cover - fallback for standalone unit tests

    class SingletonSlot:  # type: ignore[no-redef]
        """Minimal thread-safe lazy singleton fallback when Hermes SDK is absent."""

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._value: Any = None
            self._set = False

        def get(self, factory: Any) -> Any:
            if self._set:
                return self._value
            with self._lock:
                if self._set:
                    return self._value
                val = factory()
                self._value = val
                self._set = True
                return val

        def peek(self) -> Any:
            return self._value if self._set else None

        def reset(self) -> None:
            with self._lock:
                self._value = None
                self._set = False


class _PluginRuntime:
    """Holds the active pipeline and tracks streams claimed by display transform."""

    def __init__(self, pipeline: ReasoningPipeline) -> None:
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._claimed_display_streams: set[StreamKey] = set()

    def claim_display_stream(self, key: StreamKey) -> None:
        with self._lock:
            self._claimed_display_streams.add(key)

    def is_display_claimed(self, key: StreamKey) -> bool:
        with self._lock:
            return key in self._claimed_display_streams

    def pop_display_claimed(self, key: StreamKey) -> bool:
        with self._lock:
            if key in self._claimed_display_streams:
                self._claimed_display_streams.remove(key)
                return True
            return False

    def clear_session_claims(self, home_key: str, session_id: str) -> None:
        with self._lock:
            stale = [
                k
                for k in self._claimed_display_streams
                if k[0] == home_key and k[1] == session_id
            ]
            for k in stale:
                self._claimed_display_streams.discard(k)


_RUNTIME_SLOT: SingletonSlot[_PluginRuntime] = SingletonSlot()


def _extract_stream_coords(kwargs: dict[str, Any]) -> StreamKey:
    home_key = str(kwargs.get("hermes_home_key") or get_hermes_home_key() or "default")
    session_id = str(kwargs.get("session_id") or "default")
    if kwargs.get("stream_id"):
        stream_id = str(kwargs["stream_id"])
    elif kwargs.get("turn_id"):
        turn_id = str(kwargs["turn_id"])
        if "iteration" in kwargs and kwargs["iteration"] is not None:
            stream_id = f"{turn_id}:{kwargs['iteration']}"
        else:
            stream_id = turn_id
    else:
        stream_id = "default"
    return (home_key, session_id, stream_id)


def _format_status(runtime: _PluginRuntime) -> str:
    s = runtime.pipeline.settings
    stats = runtime.pipeline.get_stats()
    state_label = "on" if s.enabled else "off"
    return (
        f"thinking-to: {state_label} | mode={s.mode} | target_language={s.target_language} "
        f"| model={s.model}\n"
        f"stats: translated={stats['translated_chunks']} skipped={stats['skipped_chunks']} "
        f"fallback={stats['fallback_chunks']} errors={stats['error_count']} "
        f"avg_latency_ms={stats['avg_latency_ms']} active_streams={stats['active_streams']}"
    )


def _format_last(runtime: _PluginRuntime, limit: int) -> str:
    records = runtime.pipeline.store.get_last(limit=limit)
    if not records:
        return "thinking-to: no translated reasoning entries recorded yet."

    lines = [f"thinking-to: last {len(records)} translated reasoning entries:"]
    for idx, rec in enumerate(records, start=1):
        ts = datetime.fromtimestamp(rec.created_at, tz=timezone.utc).strftime("%H:%M:%SZ")
        flags = " [fallback]" if rec.fallback else ""
        sess = rec.session_id or "default"
        lines.append(
            f"{idx}. [{ts} session={sess} lang={rec.target_language}{flags}] "
            f"{rec.translated_text}"
        )
    return "\n".join(lines)


def _safe_set_config(ctx: Any, key: str, value: Any) -> None:
    if hasattr(ctx, "set_config"):
        try:
            ctx.set_config(key, value)
        except Exception:
            pass


def register(ctx: Any) -> None:
    """Register ``thinking-to`` hooks, command, and unload lifecycle with Hermes."""
    settings = load_settings(ctx)

    def _get_runtime() -> _PluginRuntime:
        return _RUNTIME_SLOT.get(lambda: _PluginRuntime(ReasoningPipeline(settings)))

    runtime = _get_runtime()
    runtime.pipeline.update_settings(settings)

    def on_stream_start(**kwargs: Any) -> None:
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or cfg.mode == "display_transform":
            return
        coords = _extract_stream_coords(kwargs)
        if cfg.mode == "auto" and rt.is_display_claimed(coords):
            return
        home_key, session_id, stream_id = coords
        rt.pipeline.start_stream(session_id, stream_id, hermes_home_key=home_key)

    def on_stream_delta(**kwargs: Any) -> None:
        if kwargs.get("kind") != "reasoning":
            return
        delta = kwargs.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or cfg.mode == "display_transform":
            return
        coords = _extract_stream_coords(kwargs)
        if cfg.mode == "auto" and rt.is_display_claimed(coords):
            return
        home_key, session_id, stream_id = coords
        rt.pipeline.push_delta(
            delta,
            session_id=session_id,
            stream_id=stream_id,
            hermes_home_key=home_key,
        )

    def on_stream_end(**kwargs: Any) -> None:
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if cfg.mode == "display_transform":
            return
        coords = _extract_stream_coords(kwargs)
        if cfg.mode == "auto" and rt.pop_display_claimed(coords):
            return
        if not cfg.enabled:
            return
        home_key, session_id, stream_id = coords
        rt.pipeline.end_stream(session_id, stream_id, hermes_home_key=home_key, wait=True)

    def on_session_end(**kwargs: Any) -> None:
        rt = _get_runtime()
        home_key = str(kwargs.get("hermes_home_key") or get_hermes_home_key() or "default")
        session_id = str(kwargs.get("session_id") or "default")
        rt.clear_session_claims(home_key, session_id)
        rt.pipeline.end_session(session_id, hermes_home_key=home_key, wait=True)

    def transform_reasoning_display(**kwargs: Any) -> str:
        raw_text = kwargs.get("text")
        if raw_text is None:
            raw_text = kwargs.get("delta", "")
        text = str(raw_text) if raw_text is not None else ""
        phase = str(kwargs.get("phase") or kwargs.get("event") or "delta")
        if phase not in ("delta", "flush"):
            phase = "delta"

        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or cfg.mode == "observer":
            return "" if phase == "flush" else text

        coords = _extract_stream_coords(kwargs)
        if cfg.mode == "auto":
            rt.claim_display_stream(coords)

        home_key, session_id, stream_id = coords
        try:
            return rt.pipeline.transform_delta(
                text,
                session_id=session_id,
                stream_id=stream_id,
                hermes_home_key=home_key,
                phase=phase,
                model=str(kwargs.get("model") or ""),
                provider=str(kwargs.get("provider") or ""),
            )
        except Exception:
            return "" if phase == "flush" else text

    def handle_command(raw_args: str = "", **_kwargs: Any) -> str:
        rt = _get_runtime()
        tokens = (raw_args or "").strip().split()
        if not tokens or tokens[0].lower() == "status":
            return _format_status(rt)

        sub = tokens[0].lower()
        if sub == "last":
            limit = 5
            if len(tokens) > 1:
                try:
                    limit = int(tokens[1])
                except ValueError:
                    return "Usage: /thinking-to last [N] (N must be a positive integer)"
                if limit <= 0:
                    return "Usage: /thinking-to last [N] (N must be a positive integer)"
            return _format_last(rt, limit)

        if sub in ("on", "off"):
            enabled = sub == "on"
            rt.pipeline.update_settings(enabled=enabled)
            _safe_set_config(ctx, "enabled", enabled)
            s = rt.pipeline.settings
            return (
                f"thinking-to: {'enabled' if enabled else 'disabled'} "
                f"(target_language={s.target_language}, mode={s.mode})."
            )

        if sub == "lang":
            if len(tokens) < 2 or not tokens[1].strip():
                return "Usage: /thinking-to lang <code>"
            code = tokens[1].strip()
            rt.pipeline.update_settings(target_language=code)
            _safe_set_config(ctx, "target_language", code)
            return f"thinking-to: target_language set to '{code}'."

        return (
            "Usage: /thinking-to <status | last [N] | on | off | lang <code>>"
        )

    ctx.register_hook("on_stream_start", on_stream_start)
    ctx.register_hook("on_stream_delta", on_stream_delta)
    ctx.register_hook("on_stream_end", on_stream_end)
    ctx.register_hook("on_session_end", on_session_end)
    ctx.register_hook("transform_reasoning_display", transform_reasoning_display)

    ctx.register_command(
        "thinking-to",
        handle_command,
        description="Inspect or control real-time reasoning translation.",
        args_hint="status | last [N] | on | off | lang <code>",
        busy_policy="dispatch",
    )

    def _on_unload() -> None:
        rt = _RUNTIME_SLOT.peek()
        if rt is not None:
            try:
                rt.pipeline.shutdown(wait=True)
            finally:
                _RUNTIME_SLOT.reset()

    if hasattr(ctx, "on_unload"):
        ctx.on_unload(_on_unload)


__all__ = ["register"]
