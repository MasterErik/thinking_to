"""Per-stream reasoning translation pipeline with strict FIFO delivery."""

from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from thinking_to.chunker import ReasoningChunker
from thinking_to.lang_detect import detect_target_language
from thinking_to.settings import PluginSettings, get_hermes_home_key
from thinking_to.store import ThoughtStore
from thinking_to.translator import TranslationResult, Translator, TranslatorConfig

StreamKey = tuple[str, str, str]  # (hermes_home_key, session_id, stream_id)
DEFAULT_STREAM_TTL_S: float = 1800.0
_UNSET = object()


def _default_clock_ms() -> float:
    return time.monotonic() * 1000.0


def _spawn_context_thread(
    target: Callable[..., Any],
    *,
    name: str,
    daemon: bool = True,
) -> threading.Thread:
    """Spawn a worker thread preserving ``contextvars`` via Hermes Public API when present."""
    try:
        from agent.memory_provider import spawn_context_thread

        thread = spawn_context_thread(target, name=name, daemon=daemon)
        thread.start()
        return thread
    except ImportError:
        ctx = contextvars.copy_context()
        thread = threading.Thread(
            target=ctx.run,
            args=(target,),
            name=name,
            daemon=daemon,
        )
        thread.start()
        return thread


@dataclass(slots=True)
class _QueuedItem:
    text: str
    done_event: Optional[threading.Event] = None
    result: Optional[TranslationResult] = None
    error: Optional[BaseException] = None


class _StreamState:
    """Mutable per-stream state isolated by ``(hermes_home_key, session_id, stream_id)``."""

    def __init__(
        self,
        key: StreamKey,
        chunker: ReasoningChunker,
        now_ms: float,
    ) -> None:
        self.key = key
        self.chunker = chunker
        self.last_activity_ms = now_ms
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.queue: deque[_QueuedItem] = deque()
        self.closed = False
        self.worker: Optional[threading.Thread] = None
        self.worker_started = False


class ReasoningPipeline:
    """Coordinates chunking, language skip, translation, FIFO ordering, and persistence."""

    def __init__(
        self,
        settings: Optional[PluginSettings] = None,
        *,
        translator: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        store: Optional[ThoughtStore] = None,
        home_key_provider: Optional[Callable[[], str]] = None,
        clock_ms: Optional[Callable[[], float]] = None,
        ttl_s: float = DEFAULT_STREAM_TTL_S,
        on_chunk_delivered: Optional[Callable[[StreamKey, TranslationResult], None]] = None,
        thread_spawner: Optional[Callable[..., threading.Thread]] = None,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")

        self._settings = settings or PluginSettings()
        self._llm_client = llm_client
        self._external_translator = translator is not None
        self._translator = (
            translator
            if translator is not None
            else self._build_translator(self._settings, llm_client=self._llm_client)
        )
        self._owns_store = store is None
        self._store = (
            store
            if store is not None
            else ThoughtStore(
                keep_history_count=self._settings.keep_history_count,
                write_live_log=self._settings.write_live_log,
                home_key_provider=home_key_provider,
            )
        )
        self._home_key_provider = home_key_provider or get_hermes_home_key
        self._clock_ms = clock_ms or _default_clock_ms
        self._ttl_ms = float(ttl_s) * 1000.0
        self._on_chunk_delivered = on_chunk_delivered
        self._thread_spawner = thread_spawner or _spawn_context_thread

        self._streams_lock = threading.Lock()
        self._streams: dict[StreamKey, _StreamState] = {}

        self._stats_lock = threading.Lock()
        self._translated_chunks = 0
        self._skipped_chunks = 0
        self._fallback_chunks = 0
        self._error_count = 0
        self._total_latency_ms = 0.0
        self._latency_samples = 0

    @property
    def settings(self) -> PluginSettings:
        """Return current plugin settings."""
        return self._settings

    @property
    def store(self) -> ThoughtStore:
        """Return underlying :class:`ThoughtStore`."""
        return self._store

    @staticmethod
    def _build_translator(
        settings: PluginSettings,
        *,
        llm_client: Optional[Any] = None,
    ) -> Translator:
        return Translator(
            TranslatorConfig(
                base_url=settings.provider_base_url,
                model=settings.translator_model,
                api_key=settings.api_key,
                target_language=settings.target_language,
                timeout_s=settings.timeout_s,
                reasoning_effort=settings.reasoning_effort or None,
                preserve_original_on_error=settings.preserve_original_on_error,
                llm_client=llm_client,
            )
        )

    def _resolve_key(
        self,
        session_id: str,
        stream_id: str,
        hermes_home_key: Optional[str],
    ) -> StreamKey:
        home = (
            str(hermes_home_key)
            if hermes_home_key is not None and str(hermes_home_key)
            else str(self._home_key_provider() or "default")
        )
        sess = str(session_id or "default")
        strm = str(stream_id or "default")
        return (home, sess, strm)

    def _new_chunker(self) -> ReasoningChunker:
        return ReasoningChunker(
            buffer_min_chars=self._settings.buffer_min_chars,
            buffer_max_chars=self._settings.buffer_max_chars,
            flush_idle_ms=self._settings.flush_idle_ms,
        )

    def _get_or_create_stream(self, key: StreamKey, now_ms: float) -> _StreamState:
        with self._streams_lock:
            state = self._streams.get(key)
            if state is None:
                state = _StreamState(key=key, chunker=self._new_chunker(), now_ms=now_ms)
                self._streams[key] = state
            return state

    def _ensure_worker_started(self, state: _StreamState) -> None:
        if state.worker_started:
            return
        state.worker_started = True
        thread_name = f"thinking-to-{state.key[1][:16]}-{state.key[2][:16]}"
        state.worker = self._thread_spawner(
            lambda: self._worker_loop(state),
            name=thread_name,
            daemon=True,
        )

    def _worker_loop(self, state: _StreamState) -> None:
        while True:
            item: Optional[_QueuedItem] = None
            with state.cond:
                while not state.queue:
                    if state.closed:
                        return
                    if (
                        self._settings.flush_idle_ms > 0
                        and not state.chunker.is_empty
                        and state.chunker.last_delta_ms is not None
                    ):
                        now_ms = self._clock_ms()
                        if state.chunker.should_flush_idle(now_ms=now_ms):
                            flushed = state.chunker.flush()
                            for chunk in flushed:
                                state.queue.append(_QueuedItem(text=chunk))
                            if state.queue:
                                break
                        remaining_ms = max(
                            1.0,
                            self._settings.flush_idle_ms
                            - (now_ms - state.chunker.last_delta_ms),
                        )
                        state.cond.wait(timeout=remaining_ms / 1000.0)
                    else:
                        state.cond.wait()

                if state.queue:
                    item = state.queue.popleft()

            if item is None:
                continue

            try:
                result = self._process_chunk(state.key, item.text)
                item.result = result
            except BaseException as exc:
                item.error = exc
            finally:
                if item.done_event is not None:
                    item.done_event.set()

    def _process_chunk(self, key: StreamKey, chunk: str) -> TranslationResult:
        home_key, session_id, stream_id = key
        cfg = self._settings

        detect = detect_target_language(
            chunk,
            target_language=cfg.target_language,
            skip_if_target_script_ratio=cfg.skip_if_target_script_ratio,
        )
        if detect.already_target:
            result = TranslationResult(
                text=chunk,
                original_text=chunk,
                fallback=False,
                latency_ms=0.0,
                error=None,
                model=cfg.translator_model,
                target_language=cfg.target_language,
                skipped=True,
            )
            with self._stats_lock:
                self._skipped_chunks += 1
        else:
            try:
                result = self._translator.translate(chunk, target_language=cfg.target_language)
            except Exception as exc:
                with self._stats_lock:
                    self._error_count += 1
                    if cfg.preserve_original_on_error:
                        self._fallback_chunks += 1
                if not cfg.preserve_original_on_error:
                    raise
                result = TranslationResult(
                    text=chunk,
                    original_text=chunk,
                    fallback=True,
                    latency_ms=0.0,
                    error=str(exc),
                    model=cfg.translator_model,
                    target_language=cfg.target_language,
                    skipped=False,
                )
            else:
                with self._stats_lock:
                    if result.fallback:
                        self._fallback_chunks += 1
                        self._error_count += 1
                    elif not result.skipped:
                        self._translated_chunks += 1
                        self._total_latency_ms += float(result.latency_ms)
                        self._latency_samples += 1

        if result.text:
            self._store.record_thought(
                result.text,
                session_id=session_id,
                stream_id=stream_id,
                hermes_home_key=home_key,
                target_language=cfg.target_language,
                model=result.model or cfg.translator_model,
                original_len=len(chunk),
                fallback=result.fallback,
                latency_ms=result.latency_ms,
                keep_history_count=cfg.keep_history_count,
            )
            self._store.append_live_log(
                result.text,
                session_id=session_id,
                stream_id=stream_id,
                write_live_log=cfg.write_live_log,
                target_language=cfg.target_language,
                fallback=result.fallback,
            )

        if self._on_chunk_delivered is not None:
            self._on_chunk_delivered(key, result)

        return result

    def start_stream(
        self,
        session_id: str,
        stream_id: str = "default",
        *,
        hermes_home_key: Optional[str] = None,
    ) -> StreamKey:
        """Initialize (or reset) stream state for ``(hermes_home_key, session_id, stream_id)``."""
        now_ms = self._clock_ms()
        self.evict_expired(now_ms=now_ms)
        key = self._resolve_key(session_id, stream_id, hermes_home_key)

        if not self._settings.enabled:
            return key

        old_state: Optional[_StreamState] = None
        with self._streams_lock:
            old_state = self._streams.pop(key, None)
            self._streams[key] = _StreamState(
                key=key,
                chunker=self._new_chunker(),
                now_ms=now_ms,
            )

        if old_state is not None:
            self._close_state(old_state, flush_remaining=False, wait=False, timeout_s=None)

        return key

    def push_delta(
        self,
        delta: str,
        *,
        session_id: str = "",
        stream_id: str = "default",
        hermes_home_key: Optional[str] = None,
    ) -> None:
        """Buffer a reasoning delta in observer mode and enqueue ready chunks FIFO."""
        if not self._settings.enabled or not delta:
            return

        now_ms = self._clock_ms()
        self.evict_expired(now_ms=now_ms)
        key = self._resolve_key(session_id, stream_id, hermes_home_key)
        state = self._get_or_create_stream(key, now_ms)

        with state.cond:
            if state.closed:
                return
            state.last_activity_ms = now_ms
            chunks = state.chunker.push(delta, now_ms=now_ms)
            if chunks:
                self._ensure_worker_started(state)
                for chunk in chunks:
                    state.queue.append(_QueuedItem(text=chunk))
                state.cond.notify_all()
            elif self._settings.flush_idle_ms > 0 and not state.chunker.is_empty:
                # Start worker if not yet started so idle timeout can flush tail automatically.
                self._ensure_worker_started(state)
                state.cond.notify_all()

    def end_stream(
        self,
        session_id: str,
        stream_id: str = "default",
        *,
        hermes_home_key: Optional[str] = None,
        wait: bool = True,
        timeout_s: Optional[float] = None,
    ) -> bool:
        """Flush any remaining buffered reasoning for one stream and clean it up."""
        key = self._resolve_key(session_id, stream_id, hermes_home_key)
        with self._streams_lock:
            state = self._streams.pop(key, None)

        if state is None:
            return True
        return self._close_state(state, flush_remaining=True, wait=wait, timeout_s=timeout_s)

    def end_session(
        self,
        session_id: str,
        *,
        hermes_home_key: Optional[str] = None,
        wait: bool = True,
        timeout_s: Optional[float] = None,
    ) -> int:
        """Flush and clean up all active streams belonging to ``session_id``."""
        home = (
            str(hermes_home_key)
            if hermes_home_key is not None and str(hermes_home_key)
            else str(self._home_key_provider() or "default")
        )
        sess = str(session_id or "default")

        matched: list[_StreamState] = []
        with self._streams_lock:
            keys_to_remove = [
                k for k in self._streams if k[0] == home and k[1] == sess
            ]
            for k in keys_to_remove:
                st = self._streams.pop(k, None)
                if st is not None:
                    matched.append(st)

        for state in matched:
            self._close_state(state, flush_remaining=True, wait=wait, timeout_s=timeout_s)
        return len(matched)

    def flush_idle_streams(self, now_ms: Optional[float] = None) -> int:
        """Force idle check across active streams; returns count of flushed chunks."""
        ts = self._clock_ms() if now_ms is None else float(now_ms)
        with self._streams_lock:
            states = list(self._streams.values())

        flushed_count = 0
        for state in states:
            with state.cond:
                if state.closed:
                    continue
                flushed = state.chunker.flush_if_idle(now_ms=ts)
                if flushed:
                    self._ensure_worker_started(state)
                    for chunk in flushed:
                        state.queue.append(_QueuedItem(text=chunk))
                    flushed_count += len(flushed)
                    state.cond.notify_all()
        return flushed_count

    def evict_expired(self, now_ms: Optional[float] = None) -> int:
        """Evict streams idle longer than ``ttl_s``."""
        ts = self._clock_ms() if now_ms is None else float(now_ms)
        expired: list[_StreamState] = []

        with self._streams_lock:
            expired_keys: list[StreamKey] = []
            for key, state in self._streams.items():
                if (ts - state.last_activity_ms) >= self._ttl_ms:
                    expired_keys.append(key)
            for key in expired_keys:
                st = self._streams.pop(key, None)
                if st is not None:
                    expired.append(st)

        for state in expired:
            self._close_state(state, flush_remaining=True, wait=False, timeout_s=None)
        return len(expired)

    def _close_state(
        self,
        state: _StreamState,
        *,
        flush_remaining: bool,
        wait: bool,
        timeout_s: Optional[float],
    ) -> bool:
        with state.cond:
            if flush_remaining:
                tail = state.chunker.flush(reset_state=True)
                if tail:
                    self._ensure_worker_started(state)
                    for chunk in tail:
                        state.queue.append(_QueuedItem(text=chunk))
            state.closed = True
            state.cond.notify_all()
            worker = state.worker

        if wait and worker is not None and threading.current_thread() is not worker:
            join_timeout = (
                self._settings.timeout_s if timeout_s is None else float(timeout_s)
            )
            worker.join(timeout=max(0.0, join_timeout))
            return not worker.is_alive()
        return True

    def transform_delta(
        self,
        delta: str,
        *,
        session_id: str = "",
        stream_id: str = "default",
        hermes_home_key: Optional[str] = None,
        phase: str = "delta",
        model: str = "",
        provider: str = "",
        timeout_s: Optional[float] = None,
    ) -> str:
        """Transform reasoning deltas synchronously in FIFO order for Variant A UI display."""
        del model, provider  # Accepted per Variant A hook contract
        if phase not in ("delta", "flush"):
            raise ValueError(f"Invalid transform phase: {phase!r}")

        now_ms = self._clock_ms()
        self.evict_expired(now_ms=now_ms)
        key = self._resolve_key(session_id, stream_id, hermes_home_key)

        if not self._settings.enabled:
            if phase == "flush":
                with self._streams_lock:
                    existing = self._streams.pop(key, None)
                if existing is not None:
                    with existing.cond:
                        leftover = existing.chunker.flush(reset_state=True)
                        existing.closed = True
                        existing.cond.notify_all()
                    return "".join(leftover) + (delta or "")
                return delta or ""
            return delta

        if phase == "delta":
            if not delta:
                return ""
            state = self._get_or_create_stream(key, now_ms)
            items: list[_QueuedItem] = []
            with state.cond:
                state.last_activity_ms = now_ms
                chunks = state.chunker.push(delta, now_ms=now_ms)
                if not chunks:
                    return ""
                self._ensure_worker_started(state)
                for chunk in chunks:
                    item = _QueuedItem(text=chunk, done_event=threading.Event())
                    items.append(item)
                    state.queue.append(item)
                state.cond.notify_all()

            wait_s = max(
                0.01,
                float(self._settings.timeout_s if timeout_s is None else timeout_s),
            )
            return self._await_items(items, wait_s)

        # phase == "flush"
        with self._streams_lock:
            state = self._streams.pop(key, None)

        if state is None:
            if not delta:
                return ""
            state = _StreamState(key=key, chunker=self._new_chunker(), now_ms=now_ms)

        items = []
        with state.cond:
            state.last_activity_ms = now_ms
            chunks = state.chunker.push(delta, now_ms=now_ms) if delta else []
            chunks.extend(state.chunker.flush(reset_state=True))
            if chunks:
                self._ensure_worker_started(state)
                for chunk in chunks:
                    item = _QueuedItem(text=chunk, done_event=threading.Event())
                    items.append(item)
                    state.queue.append(item)
            state.closed = True
            state.cond.notify_all()

        if not items:
            return ""

        wait_s = max(
            0.01,
            float(self._settings.timeout_s if timeout_s is None else timeout_s),
        )
        return self._await_items(items, wait_s)

    def _await_items(self, items: list[_QueuedItem], total_timeout_s: float) -> str:
        deadline = time.monotonic() + total_timeout_s
        out_parts: list[str] = []

        for item in items:
            assert item.done_event is not None
            remaining = max(0.0, deadline - time.monotonic())
            finished = item.done_event.wait(timeout=remaining)
            if not finished:
                with self._stats_lock:
                    self._error_count += 1
                    if self._settings.preserve_original_on_error:
                        self._fallback_chunks += 1
                if not self._settings.preserve_original_on_error:
                    raise TimeoutError(
                        f"Reasoning translation timed out after {total_timeout_s:.2f}s"
                    )
                out_parts.append(item.text)
                continue

            if item.error is not None:
                if not self._settings.preserve_original_on_error:
                    raise item.error
                out_parts.append(item.text)
                continue

            if item.result is not None:
                out_parts.append(item.result.text)
            else:
                out_parts.append(item.text)

        return "".join(out_parts)

    def get_stats(self) -> dict[str, Any]:
        """Return runtime counters and active stream count."""
        with self._streams_lock:
            active_streams = len(self._streams)
        with self._stats_lock:
            avg_latency = (
                round(self._total_latency_ms / self._latency_samples, 3)
                if self._latency_samples > 0
                else 0.0
            )
            return {
                "translated_chunks": self._translated_chunks,
                "skipped_chunks": self._skipped_chunks,
                "fallback_chunks": self._fallback_chunks,
                "error_count": self._error_count,
                "avg_latency_ms": avg_latency,
                "active_streams": active_streams,
            }

    def update_settings(
        self,
        settings: Optional[PluginSettings] = None,
        *,
        llm_client: Any = _UNSET,
        **kwargs: Any,
    ) -> PluginSettings:
        """Update runtime settings (and rebuild default translator/store options)."""
        if llm_client is not _UNSET:
            self._llm_client = llm_client

        if settings is not None:
            new_settings = settings
        elif kwargs:
            new_settings = replace(self._settings, **kwargs)
        else:
            new_settings = self._settings

        self._settings = new_settings
        self._store.keep_history_count = max(0, int(new_settings.keep_history_count))
        self._store.write_live_log = bool(new_settings.write_live_log)

        if not self._external_translator:
            self._translator = self._build_translator(
                new_settings,
                llm_client=self._llm_client,
            )
        elif isinstance(self._translator, Translator):
            self._translator.config.target_language = new_settings.target_language
            self._translator.config.timeout_s = new_settings.timeout_s
            self._translator.config.preserve_original_on_error = (
                new_settings.preserve_original_on_error
            )
            if llm_client is not _UNSET:
                self._translator.config.llm_client = self._llm_client

        return self._settings

    def shutdown(self, *, wait: bool = True, timeout_s: Optional[float] = None) -> None:
        """Flush and stop all active stream workers; close owned store."""
        with self._streams_lock:
            states = list(self._streams.values())
            self._streams.clear()

        for state in states:
            self._close_state(state, flush_remaining=True, wait=wait, timeout_s=timeout_s)

        if self._owns_store:
            self._store.close()


__all__ = [
    "DEFAULT_STREAM_TTL_S",
    "ReasoningPipeline",
    "StreamKey",
]
