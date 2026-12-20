"""Hermes Agent plugin entry point for ``thinking-to``.

Translates LLM internal reasoning streams into a required target language
for ``hermes-cli`` using only the Hermes Public Plugin API. Requires
``plugins.isolation: in_process`` so ``ctx.post_message`` can deliver full
translated reasoning blocks to the exact bound CLI session.
"""

from __future__ import annotations

import json
import logging
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

from thinking_to import settings as _settings_mod
from thinking_to.lang_detect import (
    detect_user_language,
    extract_user_text,
    normalize_language_input,
    primary_lang,
)
from thinking_to.pipeline import ReasoningPipeline, StreamKey
from thinking_to.settings import (
    default_translator_model_for_backend,
    format_show_reasoning_required_message,
    get_hermes_home_key,
    load_settings,
    resolve_cli_show_reasoning,
    resolve_stream_reasoning_deltas,
    validate_translator_backend,
)

logger = logging.getLogger("thinking_to")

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


_SET_LANGUAGE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "set_thinking_language",
    "description": (
        "Set the target language for translating the model's internal reasoning "
        "stream (e.g. 'ru', 'en', 'uk', 'de', 'fr', 'es', 'zh', 'ja', 'ko'). "
        "Accepts ISO/BCP-47 language codes or common language names."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "description": (
                    "Target language code (e.g. 'ru', 'en', 'uk', 'de', 'pt-BR') "
                    "or language name (e.g. 'Russian', 'English', 'Deutsch')."
                ),
            },
        },
        "required": ["language"],
    },
}


@dataclass(slots=True)
class SessionState:
    """Per-session stream sequence, active stream, pending reasoning, and turn tracking."""

    stream_seq: int = 0
    active_stream_id: Optional[str] = None
    active_streams: set[str] = field(default_factory=set)
    pending_reasoning: set[str] = field(default_factory=set)
    turn_streams: dict[str, list[str]] = field(default_factory=dict)

    def next_stream_id(self) -> str:
        self.stream_seq += 1
        stream_id = f"seq-{self.stream_seq}"
        self.active_stream_id = stream_id
        return stream_id

    def get_or_alloc_stream_id(self, *, clear_active: bool = False) -> str:
        stream_id = self.active_stream_id
        if stream_id is None:
            self.stream_seq += 1
            stream_id = f"seq-{self.stream_seq}"
            if not clear_active:
                self.active_stream_id = stream_id
        elif clear_active:
            self.active_stream_id = None
        return stream_id

    def pop_active_stream_id(self) -> Optional[str]:
        stream_id = self.active_stream_id
        self.active_stream_id = None
        return stream_id

    def track_stream(
        self,
        stream_id: str,
        *,
        turn_id: Optional[str] = None,
    ) -> None:
        self.active_streams.add(stream_id)
        if turn_id:
            lst = self.turn_streams.setdefault(turn_id, [])
            if stream_id not in lst:
                lst.append(stream_id)

    def mark_pending_reasoning(
        self,
        stream_id: str,
        *,
        turn_id: Optional[str] = None,
    ) -> None:
        self.track_stream(stream_id, turn_id=turn_id)
        self.pending_reasoning.add(stream_id)

    def pop_pending_for_text(
        self,
        *,
        explicit_stream_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        iteration: Any = None,
    ) -> list[str]:
        """Return and clear pending-reasoning stream IDs matching a text delta without allocating seq-N."""
        if not self.pending_reasoning:
            return []

        matched: list[str] = []
        if explicit_stream_id:
            if explicit_stream_id in self.pending_reasoning:
                matched.append(explicit_stream_id)
        elif turn_id:
            if iteration is not None:
                exact = f"{turn_id}:{iteration}"
                if exact in self.pending_reasoning:
                    matched.append(exact)
                elif turn_id in self.pending_reasoning:
                    matched.append(turn_id)
            else:
                prefix = f"{turn_id}:"
                for sid in list(self.pending_reasoning):
                    if sid == turn_id or sid.startswith(prefix):
                        matched.append(sid)
        else:
            if self.active_stream_id and self.active_stream_id in self.pending_reasoning:
                matched.append(self.active_stream_id)
            else:
                matched.extend(list(self.pending_reasoning))

        for sid in matched:
            self.pending_reasoning.discard(sid)
        return matched

    def resolve_end_streams(
        self,
        *,
        explicit_stream_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        iteration: Any = None,
    ) -> list[str]:
        """Resolve and clear stream IDs to end on ``on_stream_end``, handling turn_id vs turn_id:iteration."""
        to_end: list[str] = []

        if explicit_stream_id:
            to_end.append(explicit_stream_id)
            for tid, lst in list(self.turn_streams.items()):
                if explicit_stream_id in lst:
                    lst.remove(explicit_stream_id)
                    if not lst:
                        self.turn_streams.pop(tid, None)
        elif turn_id:
            tracked = self.turn_streams.get(turn_id)
            if iteration is not None:
                exact = f"{turn_id}:{iteration}"
                to_end.append(exact)
                if tracked is not None:
                    if exact in tracked:
                        tracked.remove(exact)
                    elif turn_id in tracked:
                        # Stream was opened without iteration but closed with iteration.
                        to_end.append(turn_id)
                        tracked.remove(turn_id)
                    if not tracked:
                        self.turn_streams.pop(turn_id, None)
            else:
                if tracked:
                    to_end.extend(tracked)
                    self.turn_streams.pop(turn_id, None)
                else:
                    to_end.append(turn_id)
        else:
            if self.active_stream_id is not None:
                to_end.append(self.active_stream_id)
                self.active_stream_id = None

        for sid in to_end:
            self.active_streams.discard(sid)
            self.pending_reasoning.discard(sid)
            if self.active_stream_id == sid:
                self.active_stream_id = None

        return to_end

    def is_idle(self) -> bool:
        """Return True when this session has no active, pending, or turn-tracked streams."""
        return (
            self.active_stream_id is None
            and not self.active_streams
            and not self.pending_reasoning
            and not self.turn_streams
        )


class _PluginRuntime:
    """Holds the active translation pipeline and per-session stream tracking."""

    def __init__(self, pipeline: ReasoningPipeline) -> None:
        self.pipeline = pipeline
        self._stream_lock = threading.Lock()
        self._sessions: dict[tuple[str, str], SessionState] = {}

    def _get_or_create_session(self, home_key: str, session_id: str) -> SessionState:
        """Return existing SessionState or create one (caller must hold ``_stream_lock``)."""
        session_key = (home_key, session_id)
        state = self._sessions.get(session_key)
        if state is None:
            state = SessionState()
            self._sessions[session_key] = state
        return state

    def next_stream_id(self, home_key: str, session_id: str) -> str:
        with self._stream_lock:
            return self._get_or_create_session(home_key, session_id).next_stream_id()

    def get_or_alloc_stream_id(
        self,
        home_key: str,
        session_id: str,
        *,
        clear_active: bool = False,
    ) -> str:
        with self._stream_lock:
            return self._get_or_create_session(
                home_key, session_id
            ).get_or_alloc_stream_id(clear_active=clear_active)

    def pop_active_stream_id(self, home_key: str, session_id: str) -> Optional[str]:
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            if state is None:
                return None
            return state.pop_active_stream_id()

    def peek_active_stream_id(self, home_key: str, session_id: str) -> Optional[str]:
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            return state.active_stream_id if state is not None else None

    def track_stream(
        self,
        home_key: str,
        session_id: str,
        stream_id: str,
        *,
        turn_id: Optional[str] = None,
    ) -> None:
        with self._stream_lock:
            self._get_or_create_session(home_key, session_id).track_stream(
                stream_id, turn_id=turn_id
            )

    def is_session_stream_active(self, home_key: str, session_id: str) -> bool:
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            return bool(state.active_streams) if state is not None else False

    def mark_pending_reasoning(
        self,
        home_key: str,
        session_id: str,
        stream_id: str,
        *,
        turn_id: Optional[str] = None,
    ) -> None:
        with self._stream_lock:
            self._get_or_create_session(home_key, session_id).mark_pending_reasoning(
                stream_id, turn_id=turn_id
            )

    def has_pending_reasoning(self, home_key: str, session_id: str) -> bool:
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            return bool(state.pending_reasoning) if state is not None else False

    def pop_pending_for_text(
        self,
        home_key: str,
        session_id: str,
        *,
        explicit_stream_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        iteration: Any = None,
    ) -> list[str]:
        """Return and clear pending-reasoning stream IDs matching a text delta without allocating seq-N."""
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            if state is None:
                return []
            return state.pop_pending_for_text(
                explicit_stream_id=explicit_stream_id,
                turn_id=turn_id,
                iteration=iteration,
            )

    def resolve_and_clear_end_streams(
        self,
        home_key: str,
        session_id: str,
        *,
        explicit_stream_id: Optional[str] = None,
        turn_id: Optional[str] = None,
        iteration: Any = None,
    ) -> list[str]:
        """Resolve stream IDs to end on ``on_stream_end``, handling turn_id vs turn_id:iteration."""
        session_key = (home_key, session_id)
        with self._stream_lock:
            state = self._sessions.get(session_key)
            if state is None:
                if explicit_stream_id:
                    return [explicit_stream_id]
                if turn_id:
                    return (
                        [f"{turn_id}:{iteration}"]
                        if iteration is not None
                        else [turn_id]
                    )
                return []
            to_end = state.resolve_end_streams(
                explicit_stream_id=explicit_stream_id,
                turn_id=turn_id,
                iteration=iteration,
            )
            if state.is_idle() and state.stream_seq == 0:
                self._sessions.pop(session_key, None)
            return to_end

    def clear_session(self, home_key: str, session_id: str) -> None:
        """Atomically prune all stream sequence counters, active streams, and pending state for a session."""
        with self._stream_lock:
            self._sessions.pop((home_key, session_id), None)


_RUNTIME_SLOT: SingletonSlot[_PluginRuntime] = SingletonSlot()


def _extract_home_and_session(kwargs: dict[str, Any]) -> tuple[str, str]:
    home_key = str(kwargs.get("hermes_home_key") or get_hermes_home_key() or "default")
    session_id = str(kwargs.get("session_id") or "default")
    return home_key, session_id


def _extract_stream_coords(
    kwargs: dict[str, Any],
    runtime: Optional[_PluginRuntime] = None,
    *,
    start_new: bool = False,
    end_stream: bool = False,
) -> StreamKey:
    home_key, session_id = _extract_home_and_session(kwargs)
    if kwargs.get("stream_id"):
        stream_id = str(kwargs["stream_id"])
    elif kwargs.get("turn_id"):
        turn_id = str(kwargs["turn_id"])
        if "iteration" in kwargs and kwargs["iteration"] is not None:
            stream_id = f"{turn_id}:{kwargs['iteration']}"
        else:
            stream_id = turn_id
    elif runtime is not None:
        if start_new:
            stream_id = runtime.next_stream_id(home_key, session_id)
        else:
            stream_id = runtime.get_or_alloc_stream_id(
                home_key,
                session_id,
                clear_active=end_stream,
            )
    else:
        stream_id = "default"
    return (home_key, session_id, stream_id)


def _format_status(
    runtime: Optional[_PluginRuntime],
    *,
    active: bool = True,
    inactive_reason: str = "",
    stream_deltas_enabled: Optional[bool] = None,
) -> str:
    if not active or runtime is None:
        lines = ["thinking-to: inactive"]
        if inactive_reason:
            lines.append(f"warning: {inactive_reason}")
        return "\n".join(lines)

    s = runtime.pipeline.settings
    stats = runtime.pipeline.get_stats()
    state_label = "on" if s.enabled else "off"
    backend_display = (s.translator_backend or "openai").strip().lower() or "openai"
    url_display = (
        s.effective_translator_url if s.effective_translator_url else "<missing>"
    )
    lang_display = s.target_language if s.target_language else "<missing>"
    circuit_open = bool(stats.get("circuit_open", False))

    if backend_display == "deepl":
        header_line = (
            f"thinking-to: {state_label} | backend={backend_display} "
            f"| target_language={lang_display} | translator_url={url_display}"
        )
    else:
        header_line = (
            f"thinking-to: {state_label} | backend={backend_display} "
            f"| target_language={lang_display} "
            f"| translator_model={s.translator_model} | translator_url={url_display}"
        )

    lines = [
        header_line,
        f"options: auto_detect_language={str(s.auto_detect_language).lower()} "
        f"| adaptive_chunking={str(s.adaptive_chunking).lower()} "
        f"| max_concurrency={s.max_concurrency} "
        f"| drain_on_stream_end_ms={s.drain_on_stream_end_ms}",
        f"stats: translated={stats['translated_chunks']} skipped={stats['skipped_chunks']} "
        f"fallback={stats['fallback_chunks']} errors={stats['error_count']} "
        f"avg_latency_ms={stats['avg_latency_ms']} active_streams={stats['active_streams']} "
        f"circuit_open={str(circuit_open).lower()}",
    ]
    if not s.is_configured:
        lines.append(f"warning: {s.missing_config_message()}")
    api_key_warn = s.api_key_missing_warning()
    if api_key_warn:
        lines.append(f"warning: {api_key_warn}")
    if circuit_open:
        lines.append(
            "warning: translator circuit breaker is open; requests will fail-open "
            "to original text until cooldown expires."
        )
    if stream_deltas_enabled is False:
        lines.append(
            "warning: plugins.stream_reasoning_deltas is false; "
            "run `hermes config set plugins.stream_reasoning_deltas true` and restart."
        )
    return "\n".join(lines)


def _format_last(
    runtime: _PluginRuntime,
    limit: int,
    session_id: Optional[str] = None,
) -> str:
    records = runtime.pipeline.store.get_last(limit=limit, session_id=session_id)
    if not records:
        if session_id:
            return (
                f"thinking-to: no translated reasoning entries recorded yet "
                f"for session '{session_id}'."
            )
        return "thinking-to: no translated reasoning entries recorded yet."

    header = f"thinking-to: last {len(records)} translated reasoning entries"
    if session_id:
        header += f" (session={session_id})"
    lines = [f"{header}:"]
    for idx, rec in enumerate(records, start=1):
        ts = datetime.fromtimestamp(rec.created_at, tz=timezone.utc).strftime("%H:%M:%SZ")
        flags = ""
        if rec.fallback:
            flags += " [fallback]"
        if getattr(rec, "skipped", False):
            flags += " [skipped]"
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
    """Register ``thinking-to`` hooks, tool, slash command, and unload lifecycle.

    Always registers all manifest-declared hooks, tools, commands, and unload
    callbacks so ``hermes plugins validate`` and ``hermes plugins doctor`` pass
    with 0 warnings. Enforces the CLI ``show_reasoning: false`` gate dynamically
    at runtime so toggling ``/reasoning off`` activates seamlessly without restart.
    """
    settings = load_settings(ctx)
    cli_show_reasoning = resolve_cli_show_reasoning()
    if cli_show_reasoning:
        logger.warning("%s", format_show_reasoning_required_message())
    else:
        if not resolve_stream_reasoning_deltas():
            logger.warning(
                "thinking-to: plugins.stream_reasoning_deltas is false; "
                "run `hermes config set plugins.stream_reasoning_deltas true` and restart."
            )
        if not settings.is_configured:
            logger.warning("%s", settings.missing_config_message())
        api_key_warn = settings.api_key_missing_warning()
        if api_key_warn:
            logger.warning("thinking-to: %s", api_key_warn)

    warned_post_errors: set[str] = set()
    warned_post_lock = threading.Lock()
    gate_blocked_sessions: set[tuple[str, str]] = set()
    gate_lock = threading.Lock()

    def _check_gate_live(session_key: Optional[tuple[str, str]] = None) -> bool:
        blocked = bool(resolve_cli_show_reasoning())
        with gate_lock:
            if blocked:
                if session_key is not None:
                    gate_blocked_sessions.add(session_key)
            else:
                gate_blocked_sessions.clear()
        return blocked

    def _post_to_session(text: str) -> None:
        if not hasattr(ctx, "post_message"):
            return
        handle = ctx.post_message(text)
        if not getattr(handle, "ok", False):
            err = str(getattr(handle, "error", None) or "unknown")
            with warned_post_lock:
                first_seen = err not in warned_post_errors
                if first_seen:
                    warned_post_errors.add(err)
            if first_seen:
                logger.warning("thinking-to: ctx.post_message failed: %s", err)

    def _get_runtime() -> _PluginRuntime:
        return _RUNTIME_SLOT.get(
            lambda: _PluginRuntime(
                ReasoningPipeline(load_settings(ctx), output_writer=_post_to_session)
            )
        )

    if not cli_show_reasoning:
        runtime = _get_runtime()
        runtime.pipeline.update_settings(settings)

    def on_stream_start(**kwargs: Any) -> None:
        home_key, session_id = _extract_home_and_session(kwargs)
        if _check_gate_live((home_key, session_id)):
            return
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured:
            return
        home_key, session_id, stream_id = _extract_stream_coords(
            kwargs, rt, start_new=True
        )
        turn_id = str(kwargs["turn_id"]) if kwargs.get("turn_id") else None
        rt.track_stream(home_key, session_id, stream_id, turn_id=turn_id)
        rt.pipeline.start_stream(session_id, stream_id, hermes_home_key=home_key)

    def on_stream_delta(**kwargs: Any) -> None:
        kind = kwargs.get("kind")
        if kind == "text":
            rt = _RUNTIME_SLOT.peek()
            if rt is None:
                return
            home_key, session_id = _extract_home_and_session(kwargs)
            if not rt.has_pending_reasoning(home_key, session_id):
                return
            cfg = rt.pipeline.settings
            if not cfg.enabled or not cfg.is_configured:
                return
            explicit_sid = str(kwargs["stream_id"]) if kwargs.get("stream_id") else None
            turn_id = str(kwargs["turn_id"]) if kwargs.get("turn_id") else None
            iteration = kwargs.get("iteration")
            pending_sids = rt.pop_pending_for_text(
                home_key,
                session_id,
                explicit_stream_id=explicit_sid,
                turn_id=turn_id,
                iteration=iteration,
            )
            for sid in pending_sids:
                rt.pipeline.flush_stream_buffer(
                    session_id,
                    sid,
                    hermes_home_key=home_key,
                )
            return

        if kind != "reasoning":
            return
        delta = kwargs.get("delta")
        if not isinstance(delta, str) or not delta:
            return

        home_key, session_id = _extract_home_and_session(kwargs)
        session_key = (home_key, session_id)
        with gate_lock:
            if session_key in gate_blocked_sessions:
                return
        existing_rt = _RUNTIME_SLOT.peek()
        if existing_rt is None or not existing_rt.is_session_stream_active(
            home_key, session_id
        ):
            if _check_gate_live(session_key):
                return

        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured:
            return
        home_key, session_id, stream_id = _extract_stream_coords(kwargs, rt)
        turn_id = str(kwargs["turn_id"]) if kwargs.get("turn_id") else None
        rt.mark_pending_reasoning(home_key, session_id, stream_id, turn_id=turn_id)
        rt.pipeline.push_delta(
            delta,
            session_id=session_id,
            stream_id=stream_id,
            hermes_home_key=home_key,
        )

    def on_stream_end(**kwargs: Any) -> None:
        home_key, session_id = _extract_home_and_session(kwargs)
        with gate_lock:
            gate_blocked_sessions.discard((home_key, session_id))
        rt = _RUNTIME_SLOT.peek()
        if rt is None:
            return
        cfg = rt.pipeline.settings
        explicit_sid = str(kwargs["stream_id"]) if kwargs.get("stream_id") else None
        turn_id = str(kwargs["turn_id"]) if kwargs.get("turn_id") else None
        iteration = kwargs.get("iteration")
        stream_ids = rt.resolve_and_clear_end_streams(
            home_key,
            session_id,
            explicit_stream_id=explicit_sid,
            turn_id=turn_id,
            iteration=iteration,
        )
        if not cfg.enabled or not cfg.is_configured:
            return

        drain_ms = cfg.drain_on_stream_end_ms
        for sid in stream_ids:
            if drain_ms > 0:
                rt.pipeline.end_stream(
                    session_id,
                    sid,
                    hermes_home_key=home_key,
                    wait=True,
                    timeout_s=drain_ms / 1000.0,
                )
            else:
                rt.pipeline.end_stream(
                    session_id,
                    sid,
                    hermes_home_key=home_key,
                    wait=False,
                )

    def on_session_end(**kwargs: Any) -> None:
        home_key, session_id = _extract_home_and_session(kwargs)
        with gate_lock:
            gate_blocked_sessions.discard((home_key, session_id))
        rt = _RUNTIME_SLOT.peek()
        if rt is None:
            return
        rt.clear_session(home_key, session_id)
        rt.pipeline.end_session(session_id, hermes_home_key=home_key, wait=False)

    def on_pre_llm_call(**kwargs: Any) -> None:
        if _check_gate_live():
            return None
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured or not cfg.auto_detect_language:
            return None
        user_text = extract_user_text(kwargs.get("user_message"))
        if not user_text:
            return None
        detected = detect_user_language(user_text)
        if detected is None:
            return None
        home_key, session_id = _extract_home_and_session(kwargs)
        current_lang = (
            rt.pipeline.get_session_language(session_id, hermes_home_key=home_key)
            or cfg.target_language
        )
        if primary_lang(detected) != primary_lang(current_lang):
            if primary_lang(detected) == primary_lang(cfg.target_language):
                rt.pipeline.clear_session_language(session_id, hermes_home_key=home_key)
            else:
                rt.pipeline.set_session_language(
                    session_id,
                    detected,
                    hermes_home_key=home_key,
                )
        return None

    def set_thinking_language_tool(args: dict[str, Any], **_kwargs: Any) -> str:
        if _check_gate_live():
            return json.dumps(
                {"ok": False, "error": format_show_reasoning_required_message()},
                ensure_ascii=False,
            )
        raw_lang = args.get("language") if isinstance(args, dict) else None
        code, err = normalize_language_input(raw_lang)
        if err is not None or code is None:
            return json.dumps(
                {"ok": False, "error": err or "Invalid language."},
                ensure_ascii=False,
            )
        rt = _get_runtime()
        rt.pipeline.update_settings(target_language=code)
        rt.pipeline.clear_session_language()
        _safe_set_config(ctx, "target_language", code)
        return json.dumps(
            {
                "ok": True,
                "target_language": code,
                "message": f"thinking-to target language set to '{code}'.",
            },
            ensure_ascii=False,
        )

    def handle_command(raw_args: str = "", **_kwargs: Any) -> str:
        tokens = (raw_args or "").strip().split()
        if _check_gate_live():
            reason = format_show_reasoning_required_message()
            if not tokens or tokens[0].lower() == "status":
                return _format_status(None, active=False, inactive_reason=reason)
            return reason

        rt = _get_runtime()
        if not tokens or tokens[0].lower() == "status":
            return _format_status(
                rt,
                active=True,
                stream_deltas_enabled=resolve_stream_reasoning_deltas(),
            )

        sub = tokens[0].lower()
        if sub == "last":
            limit = 5
            session_filter: Optional[str] = None
            if len(tokens) > 1:
                try:
                    limit = int(tokens[1])
                except ValueError:
                    return (
                        "Usage: /thinking-to last [N] [session_id] "
                        "(N must be a positive integer)"
                    )
                if limit <= 0:
                    return (
                        "Usage: /thinking-to last [N] [session_id] "
                        "(N must be a positive integer)"
                    )
            if len(tokens) > 2:
                session_filter = tokens[2]
            return _format_last(rt, limit, session_id=session_filter)

        if sub in ("on", "off"):
            enabled = sub == "on"
            rt.pipeline.update_settings(enabled=enabled)
            _safe_set_config(ctx, "enabled", enabled)
            s = rt.pipeline.settings
            msg = (
                f"thinking-to: {'enabled' if enabled else 'disabled'} "
                f"(target_language={s.target_language or '<missing>'})."
            )
            if enabled and not s.is_configured:
                msg += f"\nwarning: {s.missing_config_message()}"
            return msg

        if sub == "lang":
            if len(tokens) < 2 or not tokens[1].strip():
                return "Usage: /thinking-to lang <code>"
            code, err = normalize_language_input(tokens[1])
            if err is not None or code is None:
                return f"thinking-to: invalid language - {err}"
            rt.pipeline.update_settings(target_language=code)
            rt.pipeline.clear_session_language()
            _safe_set_config(ctx, "target_language", code)
            return f"thinking-to: target_language set to '{code}'."

        if sub == "backend":
            if len(tokens) < 2 or not tokens[1].strip():
                return "Usage: /thinking-to backend <openai|deepl|gemini>"
            new_backend = tokens[1].strip().lower()
            err = validate_translator_backend(new_backend)
            if err is not None:
                return f"thinking-to: invalid backend - {err}"

            cur = rt.pipeline.settings
            old_backend = (cur.translator_backend or "openai").strip().lower()
            old_default_model = default_translator_model_for_backend(old_backend)
            new_default_model = default_translator_model_for_backend(new_backend)

            update_kwargs: dict[str, Any] = {"translator_backend": new_backend}
            switched_model: Optional[str] = None
            if (
                not (cur.translator_model or "").strip()
                or cur.translator_model == old_default_model
            ) and cur.translator_model != new_default_model:
                update_kwargs["translator_model"] = new_default_model
                switched_model = new_default_model

            if cur.api_key_env:
                resolved_secret = _settings_mod._default_get_secret(
                    cur.api_key_env, None
                )
                if resolved_secret:
                    update_kwargs["api_key"] = str(resolved_secret).strip()

            rt.pipeline.update_settings(**update_kwargs)
            _safe_set_config(ctx, "translator_backend", new_backend)
            if switched_model is not None:
                _safe_set_config(ctx, "translator_model", switched_model)

            s = rt.pipeline.settings
            url_display = s.effective_translator_url or "<missing>"
            if new_backend == "deepl":
                msg = (
                    f"thinking-to: translator_backend set to '{new_backend}' "
                    f"(translator_url={url_display})."
                )
            else:
                msg = (
                    f"thinking-to: translator_backend set to '{new_backend}' "
                    f"(translator_model={s.translator_model}, translator_url={url_display})."
                )
            if not s.is_configured:
                msg += f"\nwarning: {s.missing_config_message()}"
            api_key_warn = s.api_key_missing_warning()
            if api_key_warn:
                msg += f"\nwarning: {api_key_warn}"
            return msg

        if sub == "model":
            if len(tokens) < 2 or not tokens[1].strip():
                return "Usage: /thinking-to model <model_id>"
            new_model = tokens[1].strip()
            rt.pipeline.update_settings(translator_model=new_model)
            _safe_set_config(ctx, "translator_model", new_model)
            s = rt.pipeline.settings
            return (
                f"thinking-to: translator_model set to '{new_model}' "
                f"(backend={s.translator_backend})."
            )

        return (
            "Usage: /thinking-to <status | last [N] [session_id] | on | off | "
            "lang <code> | backend <openai|deepl|gemini> | model <model_id>>"
        )

    ctx.register_hook("on_stream_start", on_stream_start)
    ctx.register_hook("on_stream_delta", on_stream_delta)
    ctx.register_hook("on_stream_end", on_stream_end)
    ctx.register_hook("on_session_end", on_session_end)
    ctx.register_hook("pre_llm_call", on_pre_llm_call)

    if hasattr(ctx, "register_tool"):
        ctx.register_tool(
            name="set_thinking_language",
            toolset="thinking_to",
            schema=_SET_LANGUAGE_TOOL_SCHEMA,
            handler=set_thinking_language_tool,
            description=_SET_LANGUAGE_TOOL_SCHEMA["description"],
        )

    ctx.register_command(
        "thinking-to",
        handle_command,
        description="Inspect or control real-time reasoning translation.",
        args_hint="status | last [N] [session_id] | on | off | lang <code> | backend <openai|deepl|gemini> | model <model_id>",
        busy_policy="dispatch",
    )

    def _on_unload() -> None:
        with gate_lock:
            gate_blocked_sessions.clear()
        rt = _RUNTIME_SLOT.peek()
        if rt is not None:
            try:
                rt.pipeline.shutdown(wait=True)
            finally:
                _RUNTIME_SLOT.reset()

    if hasattr(ctx, "on_unload"):
        ctx.on_unload(_on_unload)


__all__ = ["register"]
