"""Per-stream reasoning translation pipeline with strict FIFO delivery.

Pure observer-only pipeline: buffers incoming reasoning deltas, skips only
blank fragments, pure fenced-code slices, or English targets (``en``),
translates remaining chunks asynchronously per stream with bounded concurrency
in strict FIFO delivery order, and persists results to :class:`ThoughtStore`.
"""

from __future__ import annotations

import contextvars
import inspect
import logging
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

from thinking_to.chunker import ChunkSlice, ReasoningChunker
from thinking_to.deepl_translator import DeepLConfig, DeepLTranslator
from thinking_to.gemini_translator import GeminiConfig, GeminiTranslator
from thinking_to.settings import (
    DEFAULT_GEMINI_MODEL,
    MAX_MAX_CONCURRENCY,
    PluginSettings,
    get_hermes_home_key,
)
from thinking_to.store import ThoughtStore
from thinking_to.translator import TranslationResult, Translator, TranslatorConfig

logger = logging.getLogger("thinking_to")

StreamKey = tuple[str, str, str]  # (hermes_home_key, session_id, stream_id)
SessionKey = tuple[str, str]  # (hermes_home_key, session_id)
DEFAULT_STREAM_TTL_S: float = 1800.0
_EVICT_THROTTLE_MS: float = 30_000.0
_CONTEXT_TAIL_MAX_CHARS: int = 160
_LATENCY_EWMA_ALPHA: float = 0.25


def _default_output_writer(_text: str) -> None:
    """No-op fallback when no session-bound message poster is wired."""
    return None


def _default_clock_ms() -> float:
    return time.monotonic() * 1000.0


def _is_english_target(target_language: str) -> bool:
    """Return True when the normalized primary language subtag is ``en``."""
    raw = (target_language or "").strip().lower().replace("_", "-")
    primary = raw.split("-", 1)[0]
    return primary == "en"


def _extract_context_tail(text: str, max_chars: int = _CONTEXT_TAIL_MAX_CHARS) -> Optional[str]:
    """Return a clean read-only tail (up to ``max_chars``) of a previous prose chunk."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if len(cleaned) <= max_chars:
        return cleaned

    tail = cleaned[-max_chars:]
    # Avoid starting mid-word when we sliced inside a token.
    if not cleaned[-max_chars - 1].isspace() and not tail[0].isspace():
        for idx, ch in enumerate(tail):
            if ch.isspace():
                trimmed = tail[idx:].strip()
                if trimmed:
                    return trimmed
                break
    return tail.strip() or cleaned[-max_chars:]


def _detect_translator_kwargs(translator: Any) -> tuple[bool, bool]:
    """Return ``(accepts_context, accepts_in_code_fence)`` for ``translator.translate``."""
    fn = getattr(translator, "translate", None)
    if not callable(fn):
        return False, False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False, False
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return (
        has_var_kw or "context" in params,
        has_var_kw or "in_code_fence" in params,
    )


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


@dataclass(frozen=True, slots=True)
class _PipelineConfig:
    """Immutable snapshot of ``(settings, translator)`` swapped under ``_config_lock``."""

    settings: PluginSettings
    translator: Any
    accepts_context: bool = False
    accepts_in_code_fence: bool = False


@dataclass(frozen=True, slots=True)
class _QueuedChunk:
    """Chunk slice paired with the ``target_language`` and continuity metadata captured at enqueue."""

    text: str
    target_language: str
    starts_in_code_fence: bool = False
    is_pure_code: bool = False
    context: Optional[str] = None


@dataclass(slots=True)
class _InFlightItem:
    """FIFO slot representing either an async translation future or an immediate result."""

    item: _QueuedChunk
    cfg_snap: _PipelineConfig
    future: Optional[Future[TranslationResult]] = None
    immediate_result: Optional[TranslationResult] = None

    def is_done(self) -> bool:
        if self.future is None:
            return True
        return self.future.done()


class _StreamState:
    """Mutable per-stream state isolated by ``(hermes_home_key, session_id, stream_id)``."""

    def __init__(
        self,
        key: StreamKey,
        chunker: ReasoningChunker,
        now_ms: float,
        target_language: str,
        captured_context: contextvars.Context,
    ) -> None:
        self.key = key
        self.chunker = chunker
        self.last_activity_ms = now_ms
        self.target_language = target_language
        self.captured_context = captured_context
        self.header_emitted = False
        self.last_prose_context: Optional[str] = None
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.queue: deque[_QueuedChunk] = deque()
        self.closed = False
        self.worker: Optional[threading.Thread] = None
        self.worker_started = False


class ReasoningPipeline:
    """Coordinates chunking, bounded concurrent translation, FIFO ordering, and persistence."""

    def __init__(
        self,
        settings: Optional[PluginSettings] = None,
        *,
        translator: Optional[Any] = None,
        store: Optional[ThoughtStore] = None,
        home_key_provider: Optional[Callable[[], str]] = None,
        clock_ms: Optional[Callable[[], float]] = None,
        ttl_s: float = DEFAULT_STREAM_TTL_S,
        on_chunk_delivered: Optional[Callable[[StreamKey, TranslationResult], None]] = None,
        output_writer: Optional[Callable[[str], None]] = None,
        thread_spawner: Optional[Callable[..., threading.Thread]] = None,
    ) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be > 0")

        initial_settings = settings or PluginSettings()
        self._external_translator = translator is not None
        initial_translator = (
            translator
            if translator is not None
            else self._build_translator(initial_settings)
        )
        accepts_context, accepts_in_code_fence = _detect_translator_kwargs(initial_translator)

        self._config_lock = threading.Lock()
        self._config = _PipelineConfig(
            settings=initial_settings,
            translator=initial_translator,
            accepts_context=accepts_context,
            accepts_in_code_fence=accepts_in_code_fence,
        )
        self._retired_translators: list[Any] = []

        self._owns_store = store is None
        self._store = (
            store
            if store is not None
            else ThoughtStore(
                keep_history_count=initial_settings.keep_history_count,
                write_live_log=initial_settings.write_live_log,
                home_key_provider=home_key_provider,
            )
        )
        self._home_key_provider = home_key_provider or get_hermes_home_key
        self._clock_ms = clock_ms or _default_clock_ms
        self._ttl_ms = float(ttl_s) * 1000.0
        self._on_chunk_delivered = on_chunk_delivered
        self._output_writer = output_writer if output_writer is not None else _default_output_writer
        self._output_lock = threading.Lock()
        self._thread_spawner = thread_spawner or _spawn_context_thread

        self._executor_lock = threading.Lock()
        self._executor: Optional[ThreadPoolExecutor] = None
        self._shutting_down = False

        self._streams_lock = threading.Lock()
        self._streams: dict[StreamKey, _StreamState] = {}
        self._last_evict_ms: Optional[float] = None

        self._session_lang_lock = threading.Lock()
        self._session_languages: dict[SessionKey, str] = {}

        self._stats_lock = threading.Lock()
        self._translated_chunks = 0
        self._skipped_chunks = 0
        self._fallback_chunks = 0
        self._error_count = 0
        self._total_latency_ms = 0.0
        self._latency_samples = 0
        self._ewma_latency_ms: Optional[float] = None

    @property
    def settings(self) -> PluginSettings:
        """Return current plugin settings snapshot."""
        return self._get_config().settings

    @property
    def store(self) -> ThoughtStore:
        """Return underlying :class:`ThoughtStore`."""
        return self._store

    @property
    def ewma_latency_ms(self) -> Optional[float]:
        """Return EWMA latency (ms) of successful non-skipped translations, or ``None``."""
        with self._stats_lock:
            return self._ewma_latency_ms

    def _get_config(self) -> _PipelineConfig:
        with self._config_lock:
            return self._config

    @staticmethod
    def _default_model_label(cfg: PluginSettings) -> str:
        backend = (cfg.translator_backend or "").strip().lower()
        if backend == "deepl":
            return "deepl"
        if backend == "gemini":
            return cfg.translator_model or DEFAULT_GEMINI_MODEL
        return cfg.translator_model

    @staticmethod
    def _build_translator(settings: PluginSettings) -> Any:
        backend = (settings.translator_backend or "").strip().lower()
        if backend == "deepl":
            return DeepLTranslator(
                DeepLConfig(
                    translator_url=settings.effective_translator_url,
                    api_key=settings.api_key,
                    target_language=settings.target_language,
                    timeout_s=settings.timeout_s,
                    preserve_original_on_error=settings.preserve_original_on_error,
                )
            )
        if backend == "gemini":
            return GeminiTranslator(
                GeminiConfig(
                    translator_url=settings.effective_translator_url,
                    model=settings.translator_model or DEFAULT_GEMINI_MODEL,
                    api_key=settings.api_key,
                    target_language=settings.target_language,
                    timeout_s=settings.timeout_s,
                    reasoning_effort=settings.reasoning_effort or None,
                    preserve_original_on_error=settings.preserve_original_on_error,
                )
            )
        return Translator(
            TranslatorConfig(
                translator_url=settings.translator_url,
                model=settings.translator_model,
                api_key=settings.api_key,
                target_language=settings.target_language,
                timeout_s=settings.timeout_s,
                reasoning_effort=settings.reasoning_effort or None,
                preserve_original_on_error=settings.preserve_original_on_error,
            )
        )

    def _resolve_home_and_session(
        self,
        session_id: str,
        hermes_home_key: Optional[str],
    ) -> SessionKey:
        home = (
            str(hermes_home_key)
            if hermes_home_key is not None and str(hermes_home_key)
            else str(self._home_key_provider() or "default")
        )
        sess = str(session_id or "default")
        return (home, sess)

    def _resolve_key(
        self,
        session_id: str,
        stream_id: str,
        hermes_home_key: Optional[str],
    ) -> StreamKey:
        home, sess = self._resolve_home_and_session(session_id, hermes_home_key)
        strm = str(stream_id or "default")
        return (home, sess, strm)

    def set_session_language(
        self,
        session_id: str,
        target_language: str,
        *,
        hermes_home_key: Optional[str] = None,
    ) -> None:
        """Set a per-session ``target_language`` override without affecting other sessions."""
        lang = (target_language or "").strip()
        session_key = self._resolve_home_and_session(session_id, hermes_home_key)
        with self._session_lang_lock:
            if lang:
                self._session_languages[session_key] = lang
            else:
                self._session_languages.pop(session_key, None)

    def clear_session_language(
        self,
        session_id: Optional[str] = None,
        *,
        hermes_home_key: Optional[str] = None,
    ) -> None:
        """Clear one session's language override, or all overrides when ``session_id`` is None."""
        with self._session_lang_lock:
            if session_id is None:
                if hermes_home_key is None:
                    self._session_languages.clear()
                else:
                    home = str(hermes_home_key)
                    for key in [k for k in self._session_languages if k[0] == home]:
                        self._session_languages.pop(key, None)
                return
            session_key = self._resolve_home_and_session(session_id, hermes_home_key)
            self._session_languages.pop(session_key, None)

    def get_session_language(
        self,
        session_id: str,
        *,
        hermes_home_key: Optional[str] = None,
    ) -> Optional[str]:
        """Return the per-session language override for ``session_id``, or ``None``."""
        session_key = self._resolve_home_and_session(session_id, hermes_home_key)
        with self._session_lang_lock:
            return self._session_languages.get(session_key)

    def _effective_language(
        self,
        home_key: str,
        session_id: str,
        cfg: PluginSettings,
    ) -> str:
        with self._session_lang_lock:
            override = self._session_languages.get((home_key, session_id))
        return override or cfg.target_language

    @staticmethod
    def _new_chunker(settings: PluginSettings) -> ReasoningChunker:
        return ReasoningChunker(
            buffer_min_chars=settings.buffer_min_chars,
            buffer_max_chars=settings.buffer_max_chars,
            flush_idle_ms=settings.flush_idle_ms,
            adaptive_chunking=settings.adaptive_chunking,
        )

    def _get_or_create_stream(
        self,
        key: StreamKey,
        now_ms: float,
        settings: PluginSettings,
    ) -> _StreamState:
        with self._streams_lock:
            state = self._streams.get(key)
            if state is None:
                eff_lang = self._effective_language(key[0], key[1], settings)
                state = _StreamState(
                    key=key,
                    chunker=self._new_chunker(settings),
                    now_ms=now_ms,
                    target_language=eff_lang,
                    captured_context=contextvars.copy_context(),
                )
                self._streams[key] = state
            return state

    def _get_executor(self) -> Optional[ThreadPoolExecutor]:
        with self._executor_lock:
            if self._shutting_down:
                return None
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=MAX_MAX_CONCURRENCY * 2,
                    thread_name_prefix="thinking-to-xlat",
                )
            return self._executor

    def _ensure_worker_started(self, state: _StreamState) -> bool:
        """Start the stream worker inside ``state.captured_context`` if not running.

        Returns True if a new worker thread was started, False if already running.
        """
        if state.worker_started:
            return False
        state.worker_started = True
        thread_name = f"thinking-to-{state.key[1][:16]}-{state.key[2][:16]}"
        spawn_ctx = state.captured_context.copy()
        run_ctx = state.captured_context.copy()

        def _entry() -> None:
            run_ctx.run(self._worker_loop, state)

        try:
            state.worker = spawn_ctx.run(
                self._thread_spawner,
                _entry,
                name=thread_name,
                daemon=True,
            )
        except Exception:
            state.worker_started = False
            state.worker = None
            raise
        return True

    @staticmethod
    def _enqueue_slice_locked(
        state: _StreamState,
        sl: ChunkSlice,
        target_language: str,
    ) -> None:
        """Append one :class:`ChunkSlice` to ``state.queue`` with continuity context."""
        is_blank = not sl.text.strip()
        chunk_ctx = None if (is_blank or sl.is_pure_code) else state.last_prose_context
        state.queue.append(
            _QueuedChunk(
                text=sl.text,
                target_language=target_language,
                starts_in_code_fence=sl.starts_in_code_fence,
                is_pure_code=sl.is_pure_code,
                context=chunk_ctx,
            )
        )
        if not is_blank and not sl.is_pure_code:
            tail = _extract_context_tail(sl.text)
            if tail:
                state.last_prose_context = tail

    def _make_skipped_result(
        self,
        cfg: PluginSettings,
        item: _QueuedChunk,
    ) -> TranslationResult:
        with self._stats_lock:
            self._skipped_chunks += 1
        return TranslationResult(
            text=item.text,
            original_text=item.text,
            fallback=False,
            latency_ms=0.0,
            error=None,
            model=self._default_model_label(cfg),
            target_language=item.target_language,
            skipped=True,
        )

    def _translate_chunk(
        self,
        cfg_snap: _PipelineConfig,
        item: _QueuedChunk,
    ) -> TranslationResult:
        cfg = cfg_snap.settings
        translator = cfg_snap.translator
        lang = item.target_language

        call_kwargs: dict[str, Any] = {"target_language": lang}
        if cfg_snap.accepts_context:
            call_kwargs["context"] = item.context
        if cfg_snap.accepts_in_code_fence:
            call_kwargs["in_code_fence"] = item.starts_in_code_fence

        try:
            result = translator.translate(item.text, **call_kwargs)
        except Exception as exc:
            with self._stats_lock:
                self._error_count += 1
                if cfg.preserve_original_on_error:
                    self._fallback_chunks += 1
            if not cfg.preserve_original_on_error:
                raise
            return TranslationResult(
                text=item.text,
                original_text=item.text,
                fallback=True,
                latency_ms=0.0,
                error=str(exc),
                model=self._default_model_label(cfg),
                target_language=lang,
                skipped=False,
            )

        with self._stats_lock:
            if result.fallback:
                self._fallback_chunks += 1
                self._error_count += 1
            elif result.skipped:
                self._skipped_chunks += 1
            else:
                lat = max(0.0, float(result.latency_ms))
                self._translated_chunks += 1
                self._total_latency_ms += lat
                self._latency_samples += 1
                if self._ewma_latency_ms is None:
                    self._ewma_latency_ms = lat
                else:
                    self._ewma_latency_ms = (
                        _LATENCY_EWMA_ALPHA * lat
                        + (1.0 - _LATENCY_EWMA_ALPHA) * self._ewma_latency_ms
                    )
        return result

    def _deliver_result(
        self,
        state: _StreamState,
        cfg: PluginSettings,
        item: _QueuedChunk,
        result: TranslationResult,
    ) -> None:
        home_key, session_id, stream_id = state.key
        lang = item.target_language

        if result.fallback:
            logger.warning(
                "thinking-to translation fallback (session=%s stream=%s lang=%s latency_ms=%.1f): %s",
                session_id,
                stream_id,
                lang,
                result.latency_ms,
                result.error or "unknown error",
            )

        # Skip emitting/recording whitespace-only chunks (still notify callback below).
        if result.text and result.text.strip():
            self._emit_to_screen(state, result.text)
            try:
                self._store.record_thought(
                    result.text,
                    session_id=session_id,
                    stream_id=stream_id,
                    hermes_home_key=home_key,
                    target_language=lang,
                    model=result.model or self._default_model_label(cfg),
                    original_len=len(item.text),
                    fallback=result.fallback,
                    skipped=result.skipped,
                    latency_ms=result.latency_ms,
                    keep_history_count=cfg.keep_history_count,
                )
            except Exception as exc:
                logger.warning(
                    "thinking-to ThoughtStore.record_thought failed (session=%s stream=%s): %s",
                    session_id,
                    stream_id,
                    exc,
                )
            try:
                self._store.append_live_log(
                    result.text,
                    session_id=session_id,
                    stream_id=stream_id,
                    hermes_home_key=home_key,
                    write_live_log=cfg.write_live_log,
                    target_language=lang,
                    fallback=result.fallback,
                    skipped=result.skipped,
                )
            except Exception as exc:
                logger.warning(
                    "thinking-to ThoughtStore.append_live_log failed (session=%s stream=%s): %s",
                    session_id,
                    stream_id,
                    exc,
                )

        if self._on_chunk_delivered is not None:
            try:
                self._on_chunk_delivered(state.key, result)
            except Exception as exc:
                logger.warning(
                    "thinking-to on_chunk_delivered callback failed (session=%s stream=%s): %s",
                    session_id,
                    stream_id,
                    exc,
                )

    def _deliver_in_flight_entry(self, state: _StreamState, entry: _InFlightItem) -> None:
        try:
            if entry.future is not None:
                result = entry.future.result()
            else:
                assert entry.immediate_result is not None
                result = entry.immediate_result
            self._deliver_result(state, entry.cfg_snap.settings, entry.item, result)
        except Exception as exc:
            logger.warning(
                "thinking-to chunk processing failed (session=%s stream=%s): %s",
                state.key[1],
                state.key[2],
                exc,
            )

    @staticmethod
    def _is_skip_chunk(item: _QueuedChunk) -> bool:
        """Return True when ``item`` bypasses the translator LLM."""
        return (
            not item.text.strip()
            or item.is_pure_code
            or _is_english_target(item.target_language)
        )

    def _front_coalescable_status_locked(
        self,
        state: _StreamState,
        max_chars: int,
    ) -> tuple[bool, int, bool]:
        """Inspect front of ``state.queue`` and return ``(is_skip, run_len, is_sealed)``."""
        first = state.queue[0]
        if self._is_skip_chunk(first):
            return True, len(first.text), True

        run_len = len(first.text)
        sealed = False
        for idx in range(1, len(state.queue)):
            nxt = state.queue[idx]
            if (
                self._is_skip_chunk(nxt)
                or nxt.target_language != first.target_language
                or run_len + len(nxt.text) > max_chars
            ):
                sealed = True
                break
            run_len += len(nxt.text)
        return False, run_len, sealed

    def _can_dispatch_more_locked(
        self,
        state: _StreamState,
        cfg: PluginSettings,
    ) -> bool:
        """Return True when Nagle pacing permits opening another concurrent slot."""
        if not state.queue:
            return False
        if not cfg.adaptive_chunking:
            return True
        if state.closed:
            return True
        is_skip, run_len, sealed = self._front_coalescable_status_locked(
            state, cfg.buffer_max_chars
        )
        if is_skip or sealed:
            return True
        nagle_threshold = min(
            cfg.buffer_max_chars,
            max(2 * cfg.buffer_min_chars, int(0.75 * cfg.buffer_max_chars)),
        )
        return run_len >= nagle_threshold

    def _pop_coalesced_locked(
        self,
        state: _StreamState,
        max_chars: int,
        *,
        adaptive: Optional[bool] = None,
    ) -> _QueuedChunk:
        """Pop the next chunk, greedily coalescing compatible queued runs when adaptive."""
        use_adaptive = (
            self._get_config().settings.adaptive_chunking
            if adaptive is None
            else bool(adaptive)
        )
        first = state.queue.popleft()
        if not use_adaptive or self._is_skip_chunk(first):
            return first

        parts = [first.text]
        merged_len = len(first.text)
        while state.queue:
            nxt = state.queue[0]
            if self._is_skip_chunk(nxt):
                break
            if nxt.target_language != first.target_language:
                break
            if merged_len + len(nxt.text) > max_chars:
                break
            state.queue.popleft()
            parts.append(nxt.text)
            merged_len += len(nxt.text)

        if len(parts) == 1:
            return first
        return _QueuedChunk(
            text="".join(parts),
            target_language=first.target_language,
            starts_in_code_fence=first.starts_in_code_fence,
            is_pure_code=False,
            context=first.context,
        )

    def _process_chunk(
        self,
        state: _StreamState,
        item: _QueuedChunk,
        cfg_snap: Optional[_PipelineConfig] = None,
    ) -> TranslationResult:
        snap = cfg_snap if cfg_snap is not None else self._get_config()
        cfg = snap.settings
        if self._is_skip_chunk(item):
            result = self._make_skipped_result(cfg, item)
        else:
            result = self._translate_chunk(snap, item)
        self._deliver_result(state, cfg, item, result)
        return result

    def _submit_concurrent(
        self,
        state: _StreamState,
        cfg_snap: _PipelineConfig,
        item: _QueuedChunk,
    ) -> Optional[Future[TranslationResult]]:
        executor = self._get_executor()
        if executor is None:
            return None
        fut_ctx = state.captured_context.copy()
        try:
            future = executor.submit(fut_ctx.run, self._translate_chunk, cfg_snap, item)
        except RuntimeError:
            return None

        def _notify_worker(_fut: Future[TranslationResult], st: _StreamState = state) -> None:
            with st.cond:
                st.cond.notify_all()

        future.add_done_callback(_notify_worker)
        return future

    def _worker_loop(self, state: _StreamState) -> None:
        in_flight: deque[_InFlightItem] = deque()

        while True:
            # 1. Deliver any completed head items strictly in FIFO order.
            while in_flight and in_flight[0].is_done():
                head = in_flight.popleft()
                self._deliver_in_flight_entry(state, head)

            to_dispatch: list[_QueuedChunk] = []
            state_closed_and_empty = False
            should_exit = False
            max_conc = max(1, int(self._get_config().settings.max_concurrency))

            with state.cond:
                while True:
                    # Re-check completed head under lock to avoid any lost wakeup.
                    if in_flight and in_flight[0].is_done():
                        break

                    cfg = self._get_config().settings
                    max_conc = max(1, int(cfg.max_concurrency))

                    if state.queue and len(in_flight) < max_conc:
                        if not in_flight or self._can_dispatch_more_locked(state, cfg):
                            pending_in_flight = len(in_flight)
                            while state.queue and pending_in_flight < max_conc:
                                if (
                                    pending_in_flight > 0
                                    and not self._can_dispatch_more_locked(state, cfg)
                                ):
                                    break
                                item = self._pop_coalesced_locked(
                                    state,
                                    cfg.buffer_max_chars,
                                    adaptive=cfg.adaptive_chunking,
                                )
                                to_dispatch.append(item)
                                if not self._is_skip_chunk(item) or pending_in_flight > 0:
                                    pending_in_flight += 1
                            state_closed_and_empty = state.closed and not state.queue
                            break

                    if state.closed and not state.queue and not in_flight:
                        state.worker_started = False
                        state.worker = None
                        should_exit = True
                        break

                    flush_idle_ms = cfg.flush_idle_ms
                    if (
                        not state.closed
                        and flush_idle_ms > 0
                        and not state.chunker.is_empty
                        and state.chunker.last_delta_ms is not None
                    ):
                        now_ms = self._clock_ms()
                        elapsed_ms = now_ms - state.chunker.last_delta_ms
                        if elapsed_ms >= flush_idle_ms:
                            flushed_slices = state.chunker.flush_slices()
                            for sl in flushed_slices:
                                self._enqueue_slice_locked(state, sl, state.target_language)
                            if state.queue:
                                continue
                        remaining_ms = max(1.0, flush_idle_ms - elapsed_ms)
                        state.cond.wait(timeout=remaining_ms / 1000.0)
                        continue

                    if in_flight:
                        state.cond.wait()
                        continue

                    # Self-terminate once queue, in_flight, and pending buffer are empty
                    # so streams without on_stream_end never hold idle threads.
                    # Do NOT reset state.header_emitted here.
                    state.worker_started = False
                    state.worker = None
                    should_exit = True
                    break

            if should_exit:
                return

            if not to_dispatch:
                continue

            for idx, item in enumerate(to_dispatch):
                cfg_snap = self._get_config()
                cfg = cfg_snap.settings
                skip_llm = self._is_skip_chunk(item)
                if skip_llm:
                    skipped_res = self._make_skipped_result(cfg, item)
                    if not in_flight:
                        self._deliver_result(state, cfg, item, skipped_res)
                    else:
                        in_flight.append(
                            _InFlightItem(
                                item=item,
                                cfg_snap=cfg_snap,
                                immediate_result=skipped_res,
                            )
                        )
                    continue

                is_sole_final = (
                    not in_flight
                    and idx == len(to_dispatch) - 1
                    and state_closed_and_empty
                )
                if max_conc <= 1 or is_sole_final:
                    try:
                        self._process_chunk(state, item, cfg_snap=cfg_snap)
                    except Exception as exc:
                        logger.warning(
                            "thinking-to chunk processing failed (session=%s stream=%s): %s",
                            state.key[1],
                            state.key[2],
                            exc,
                        )
                    continue

                future = self._submit_concurrent(state, cfg_snap, item)
                if future is None:
                    # Fallback to inline execution if executor is shutting down.
                    try:
                        res = self._translate_chunk(cfg_snap, item)
                        if not in_flight:
                            self._deliver_result(state, cfg, item, res)
                        else:
                            in_flight.append(
                                _InFlightItem(
                                    item=item,
                                    cfg_snap=cfg_snap,
                                    immediate_result=res,
                                )
                            )
                    except Exception as exc:
                        logger.warning(
                            "thinking-to chunk processing failed (session=%s stream=%s): %s",
                            state.key[1],
                            state.key[2],
                            exc,
                        )
                else:
                    in_flight.append(
                        _InFlightItem(
                            item=item,
                            cfg_snap=cfg_snap,
                            future=future,
                        )
                    )

    def _emit_to_screen(self, state: _StreamState, text: str) -> None:
        """Emit a reasoning chunk to the bound session viewer in full (no truncation)."""
        if not text or not text.strip():
            return
        with self._output_lock:
            payload = text if state.header_emitted else f"[thinking]\n{text}"
            if not state.header_emitted:
                state.header_emitted = True
            try:
                self._output_writer(payload)
            except Exception as exc:
                logger.warning(
                    "thinking-to output delivery failed (stream=%s): %s",
                    state.key[2],
                    exc,
                )

    def close_screen_block(self, key: Optional[StreamKey] = None) -> None:
        """Reset active ``[thinking]`` header tracking for ``key`` (or all active streams)."""
        with self._streams_lock:
            if key is None:
                targets = list(self._streams.values())
            else:
                st = self._streams.get(key)
                targets = [st] if st is not None else []
        with self._output_lock:
            for st in targets:
                st.header_emitted = False

    def _maybe_evict_expired(self, now_ms: float) -> None:
        with self._streams_lock:
            last = self._last_evict_ms
            if last is not None and 0.0 <= (now_ms - last) < _EVICT_THROTTLE_MS:
                return
        self.evict_expired(now_ms=now_ms)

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
        cfg = self._get_config().settings

        if not cfg.enabled:
            return key

        eff_lang = self._effective_language(key[0], key[1], cfg)
        old_state: Optional[_StreamState] = None
        with self._streams_lock:
            old_state = self._streams.pop(key, None)
            self._streams[key] = _StreamState(
                key=key,
                chunker=self._new_chunker(cfg),
                now_ms=now_ms,
                target_language=eff_lang,
                captured_context=contextvars.copy_context(),
            )

        if old_state is not None:
            # Flush any remaining tail on stream-key collision instead of dropping it.
            self._close_state(old_state, flush_remaining=True, wait=False, timeout_s=None)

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
        cfg = self._get_config().settings
        if not cfg.enabled or not delta:
            return

        now_ms = self._clock_ms()
        self._maybe_evict_expired(now_ms)
        key = self._resolve_key(session_id, stream_id, hermes_home_key)
        state = self._get_or_create_stream(key, now_ms, cfg)
        eff_lang = self._effective_language(key[0], key[1], cfg)
        with self._stats_lock:
            ewma_latency_ms = self._ewma_latency_ms

        with state.cond:
            if state.closed:
                return
            state.last_activity_ms = now_ms
            state.target_language = eff_lang
            was_empty = state.chunker.is_empty
            slices = state.chunker.push_slices(
                delta,
                now_ms=now_ms,
                translator_latency_ms=ewma_latency_ms,
            )
            if slices:
                self._ensure_worker_started(state)
                for sl in slices:
                    self._enqueue_slice_locked(state, sl, state.target_language)
                state.cond.notify_all()
            elif cfg.flush_idle_ms > 0 and not state.chunker.is_empty:
                # Start worker if not yet running, or wake an untimed in_flight wait when
                # the buffer transitions from empty -> non-empty so it switches to timed idle wait.
                # Subsequent sub-threshold deltas (was_empty=False) do not wake the worker.
                if self._ensure_worker_started(state) or was_empty:
                    state.cond.notify_all()

    def end_stream(
        self,
        session_id: str,
        stream_id: str = "default",
        *,
        hermes_home_key: Optional[str] = None,
        wait: bool = False,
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
        wait: bool = False,
        timeout_s: Optional[float] = None,
    ) -> int:
        """Flush and clean up all active streams and language overrides for ``session_id``."""
        home, sess = self._resolve_home_and_session(session_id, hermes_home_key)
        self.clear_session_language(sess, hermes_home_key=home)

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
        flush_idle_ms = self._get_config().settings.flush_idle_ms
        if flush_idle_ms <= 0:
            return 0

        ts = self._clock_ms() if now_ms is None else float(now_ms)
        with self._streams_lock:
            states = list(self._streams.values())

        flushed_count = 0
        for state in states:
            with state.cond:
                if state.closed:
                    continue
                if (
                    not state.chunker.is_empty
                    and state.chunker.last_delta_ms is not None
                    and (ts - state.chunker.last_delta_ms) >= flush_idle_ms
                ):
                    flushed_slices = state.chunker.flush_slices()
                    if flushed_slices:
                        self._ensure_worker_started(state)
                        for sl in flushed_slices:
                            self._enqueue_slice_locked(state, sl, state.target_language)
                        flushed_count += len(flushed_slices)
                        state.cond.notify_all()
        return flushed_count

    def evict_expired(self, now_ms: Optional[float] = None) -> int:
        """Evict streams idle longer than ``ttl_s``."""
        ts = self._clock_ms() if now_ms is None else float(now_ms)
        expired: list[_StreamState] = []

        with self._streams_lock:
            self._last_evict_ms = ts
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
                tail_slices = state.chunker.flush_slices(reset_state=True)
                if tail_slices:
                    self._ensure_worker_started(state)
                    for sl in tail_slices:
                        self._enqueue_slice_locked(state, sl, state.target_language)
            state.closed = True
            state.cond.notify_all()
            worker = state.worker

        if wait and worker is not None and threading.current_thread() is not worker:
            cfg = self._get_config().settings
            join_timeout = cfg.timeout_s if timeout_s is None else float(timeout_s)
            worker.join(timeout=max(0.0, join_timeout))
            return not worker.is_alive()
        return True

    def flush_stream_buffer(
        self,
        session_id: str,
        stream_id: str = "default",
        *,
        hermes_home_key: Optional[str] = None,
    ) -> int:
        """Flush buffered reasoning text into the FIFO queue without closing the stream."""
        key = self._resolve_key(session_id, stream_id, hermes_home_key)
        with self._streams_lock:
            state = self._streams.get(key)
        if state is None:
            return 0
        with state.cond:
            if state.closed or state.chunker.is_empty:
                return 0
            flushed_slices = state.chunker.flush_slices()
            if not flushed_slices:
                return 0
            self._ensure_worker_started(state)
            for sl in flushed_slices:
                self._enqueue_slice_locked(state, sl, state.target_language)
            state.cond.notify_all()
            return len(flushed_slices)

    def get_stats(self) -> dict[str, Any]:
        """Return runtime counters, active stream count, and circuit breaker state."""
        with self._streams_lock:
            active_streams = len(self._streams)
        translator = self._get_config().translator
        circuit_open = bool(getattr(translator, "circuit_open", False))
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
                "circuit_open": circuit_open,
            }

    def update_settings(
        self,
        settings: Optional[PluginSettings] = None,
        **kwargs: Any,
    ) -> PluginSettings:
        """Atomically swap ``(settings, translator)`` snapshot and update store options."""
        with self._config_lock:
            old_cfg = self._config

            if settings is not None:
                new_settings = settings
            elif kwargs:
                new_settings = replace(old_cfg.settings, **kwargs)
            else:
                new_settings = old_cfg.settings

            old_s = old_cfg.settings
            same_transport = (
                old_s.translator_backend == new_settings.translator_backend
                and old_s.translator_url == new_settings.translator_url
                and old_s.translator_model == new_settings.translator_model
                and old_s.api_key == new_settings.api_key
                and old_s.timeout_s == new_settings.timeout_s
                and old_s.reasoning_effort == new_settings.reasoning_effort
                and old_s.preserve_original_on_error == new_settings.preserve_original_on_error
            )
            if not self._external_translator and not same_transport:
                new_translator = self._build_translator(new_settings)
                if old_cfg.translator is not None and hasattr(old_cfg.translator, "close"):
                    self._retired_translators.append(old_cfg.translator)
                accepts_context, accepts_in_code_fence = _detect_translator_kwargs(new_translator)
            else:
                new_translator = old_cfg.translator
                accepts_context = old_cfg.accepts_context
                accepts_in_code_fence = old_cfg.accepts_in_code_fence
                if isinstance(new_translator, (Translator, DeepLTranslator, GeminiTranslator)):
                    new_translator.config.target_language = new_settings.target_language
                    if self._external_translator:
                        new_translator.config.timeout_s = new_settings.timeout_s
                        new_translator.config.preserve_original_on_error = (
                            new_settings.preserve_original_on_error
                        )

            self._config = _PipelineConfig(
                settings=new_settings,
                translator=new_translator,
                accepts_context=accepts_context,
                accepts_in_code_fence=accepts_in_code_fence,
            )
            self._store.keep_history_count = max(0, int(new_settings.keep_history_count))
            self._store.write_live_log = bool(new_settings.write_live_log)
            return new_settings

    @staticmethod
    def _close_translator(translator: Any) -> None:
        if translator is None:
            return
        closer = getattr(translator, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:
                pass

    def shutdown(self, *, wait: bool = True, timeout_s: Optional[float] = None) -> None:
        """Flush and stop all active stream workers, close translator pools, and close owned store."""
        with self._streams_lock:
            states = list(self._streams.values())
            self._streams.clear()

        for state in states:
            self._close_state(state, flush_remaining=True, wait=wait, timeout_s=timeout_s)

        with self._executor_lock:
            self._shutting_down = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=wait)

        with self._session_lang_lock:
            self._session_languages.clear()

        with self._config_lock:
            current_translator = self._config.translator
            retired = list(self._retired_translators)
            self._retired_translators.clear()

        for tr in retired:
            self._close_translator(tr)
        self._close_translator(current_translator)

        if self._owns_store:
            self._store.close()


__all__ = [
    "DEFAULT_STREAM_TTL_S",
    "ReasoningPipeline",
    "SessionKey",
    "StreamKey",
]
