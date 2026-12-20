"""Unit tests for thinking_to.pipeline."""

from __future__ import annotations

import contextvars
import inspect
import json
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from thinking_to.deepl_translator import DeepLTranslator
from thinking_to.pipeline import ReasoningPipeline
from thinking_to.settings import PluginSettings
from thinking_to.store import ThoughtStore
from thinking_to.translator import TranslationResult, Translator

_PROFILE_VAR: contextvars.ContextVar[str] = contextvars.ContextVar(
    "test_profile_var", default="unset"
)


class _FakeClock:
    def __init__(self, initial_ms: float = 1000.0) -> None:
        self.now = initial_ms

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_ms: float) -> float:
        self.now += delta_ms
        return self.now


class _StubTranslator:
    """Minimal stub accepting only ``(text, *, target_language=...)``."""

    def __init__(self, handler, *, circuit_open: bool = False) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str]] = []
        self.closed = False
        self.circuit_open = circuit_open
        self._lock = threading.Lock()

    def translate(self, text: str, *, target_language: str = "ru") -> TranslationResult:
        with self._lock:
            self.calls.append((text, target_language))
        return self._handler(text, target_language)

    def close(self) -> None:
        self.closed = True


class _RichStubTranslator:
    """Stub accepting full ``(text, *, target_language, context, in_code_fence)`` signature."""

    def __init__(self, handler, *, circuit_open: bool = False) -> None:
        self._handler = handler
        self.calls: list[dict[str, object]] = []
        self.closed = False
        self.circuit_open = circuit_open
        self._lock = threading.Lock()

    def translate(
        self,
        text: str,
        *,
        target_language: str = "ru",
        context: str | None = None,
        in_code_fence: bool = False,
    ) -> TranslationResult:
        with self._lock:
            self.calls.append(
                {
                    "text": text,
                    "target_language": target_language,
                    "context": context,
                    "in_code_fence": in_code_fence,
                }
            )
        return self._handler(text, target_language, context, in_code_fence)

    def close(self) -> None:
        self.closed = True


def _make_store(tmp_dir: str, *, write_live_log: bool = False) -> ThoughtStore:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    return ThoughtStore(
        keep_history_count=50,
        write_live_log=write_live_log,
        db_conn=conn,
        data_dir=Path(tmp_dir),
    )


def _make_settings(**overrides) -> PluginSettings:
    defaults = dict(
        enabled=True,
        target_language="ru",
        translator_url="http://127.0.0.1:9999/v1",
        translator_model="openai/gpt-oss-120b",
        buffer_min_chars=30,
        buffer_max_chars=120,
        flush_idle_ms=0,
        timeout_s=2.0,
        preserve_original_on_error=True,
        keep_history_count=50,
        write_live_log=False,
        max_concurrency=1,
    )
    defaults.update(overrides)
    return PluginSettings(**defaults)


class TestReasoningPipelineObserver(unittest.TestCase):
    def test_transform_delta_and_dead_llm_client_removed(self) -> None:
        sig = inspect.signature(ReasoningPipeline.__init__)
        self.assertNotIn("llm_client", sig.parameters)
        update_sig = inspect.signature(ReasoningPipeline.update_settings)
        self.assertNotIn("llm_client", update_sig.parameters)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(text=text, original_text=text)
                ),
                store=store,
                output_writer=lambda _s: None,
            )
            try:
                self.assertFalse(hasattr(pipeline, "transform_delta"))
                self.assertFalse(hasattr(pipeline, "_await_items"))
            finally:
                pipeline.shutdown()

    def test_fifo_order_preserved_when_earlier_chunk_is_slower(self) -> None:
        delivered: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            if "First" in text:
                time.sleep(0.06)
                return TranslationResult(
                    text="[RU-1] " + text,
                    original_text=text,
                    latency_ms=60.0,
                    model="openai/gpt-oss-120b",
                    target_language=lang,
                )
            return TranslationResult(
                text="[RU-2] " + text,
                original_text=text,
                latency_ms=5.0,
                model="openai/gpt-oss-120b",
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=True)
            pipeline = ReasoningPipeline(
                _make_settings(
                    write_live_log=True,
                    buffer_min_chars=30,
                    buffer_max_chars=90,
                    max_concurrency=2,
                ),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _key, res: delivered.append(res.text),
                output_writer=lambda _s: None,
            )
            try:
                pipeline.start_stream("sess-fifo", "s1", hermes_home_key="home-1")
                pipeline.push_delta(
                    "First sentence is long enough to emit right away. ",
                    session_id="sess-fifo",
                    stream_id="s1",
                    hermes_home_key="home-1",
                )
                pipeline.push_delta(
                    "Second sentence also exceeds thirty chars cleanly. ",
                    session_id="sess-fifo",
                    stream_id="s1",
                    hermes_home_key="home-1",
                )
                self.assertTrue(
                    pipeline.end_stream("sess-fifo", "s1", hermes_home_key="home-1", wait=True)
                )

                self.assertEqual(len(delivered), 2)
                self.assertTrue(delivered[0].startswith("[RU-1]"))
                self.assertTrue(delivered[1].startswith("[RU-2]"))

                rows = store.get_last(10, session_id="sess-fifo")
                self.assertEqual([r.translated_text for r in reversed(rows)], delivered)
                self.assertTrue(all(not r.skipped for r in rows))

                log_text = (Path(tmp) / "live.log").read_text(encoding="utf-8")
                self.assertLess(log_text.index("[RU-1]"), log_text.index("[RU-2]"))
                self.assertIn("home=home-1", log_text)
            finally:
                pipeline.shutdown()

    def test_bounded_concurrent_translation_runs_in_parallel_and_delivers_fifo(self) -> None:
        in_flight_now = 0
        max_parallel = 0
        peak_reached = threading.Event()
        lock = threading.Lock()
        delivered_order: list[str] = []
        screen_out: list[str] = []
        seen_ctx_values: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            nonlocal in_flight_now, max_parallel
            seen_ctx_values.append(_PROFILE_VAR.get())
            with lock:
                in_flight_now += 1
                if in_flight_now > max_parallel:
                    max_parallel = in_flight_now
                if in_flight_now >= 2:
                    peak_reached.set()
            try:
                if "Chunk-1" in text:
                    # Wait until Chunk-2 has started in parallel, then finish AFTER Chunk-2
                    peak_reached.wait(timeout=1.5)
                    time.sleep(0.06)
                elif "Chunk-2" in text:
                    peak_reached.wait(timeout=1.5)
                    time.sleep(0.01)
                else:
                    time.sleep(0.01)
            finally:
                with lock:
                    in_flight_now -= 1
            tag = text.split(" ", 1)[0]
            return TranslationResult(
                text=f"[RU:{tag}] {text}",
                original_text=text,
                latency_ms=10.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=True)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=20,
                    buffer_max_chars=80,
                    max_concurrency=2,
                    write_live_log=True,
                    adaptive_chunking=False,
                ),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _key, res: delivered_order.append(res.text),
                output_writer=screen_out.append,
            )
            token = _PROFILE_VAR.set("ctx-concurrent")
            try:
                pipeline.start_stream("s-conc", "st1")
                pipeline.push_delta("Chunk-1 first slow sentence here. ", session_id="s-conc", stream_id="st1")
                pipeline.push_delta("Chunk-2 second fast sentence here. ", session_id="s-conc", stream_id="st1")
                pipeline.push_delta("Chunk-3 third trailing sentence. ", session_id="s-conc", stream_id="st1")
                self.assertTrue(pipeline.end_stream("s-conc", "st1", wait=True, timeout_s=3.0))

                self.assertEqual(max_parallel, 2)
                self.assertEqual(len(delivered_order), 3)
                self.assertTrue(delivered_order[0].startswith("[RU:Chunk-1]"))
                self.assertTrue(delivered_order[1].startswith("[RU:Chunk-2]"))
                self.assertTrue(delivered_order[2].startswith("[RU:Chunk-3]"))
                self.assertEqual(seen_ctx_values, ["ctx-concurrent"] * 3)

                # Single [thinking] header emitted once at start of stream
                self.assertEqual("".join(screen_out).count("[thinking]"), 1)
                rows = store.get_last(10, session_id="s-conc")
                self.assertEqual([r.translated_text for r in reversed(rows)], delivered_order)
            finally:
                _PROFILE_VAR.reset(token)
                pipeline.shutdown()

    def test_parallel_sessions_a_b_a_and_home_key_isolation(self) -> None:
        def handle(text: str, lang: str) -> TranslationResult:
            return TranslationResult(
                text=f"RU:{text}",
                original_text=text,
                latency_ms=2.0,
                model="openai/gpt-oss-120b",
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=25, buffer_max_chars=120),
                translator=_StubTranslator(handle),
                store=store,
            )
            try:
                pipeline.push_delta(
                    "Alpha part one ",
                    session_id="sess-A",
                    stream_id="st1",
                    hermes_home_key="home-1",
                )
                pipeline.push_delta(
                    "Beta complete message for session B. ",
                    session_id="sess-B",
                    stream_id="st1",
                    hermes_home_key="home-1",
                )
                pipeline.push_delta(
                    "Other home profile thought. ",
                    session_id="sess-A",
                    stream_id="st1",
                    hermes_home_key="home-2",
                )
                pipeline.push_delta(
                    "and alpha part two.",
                    session_id="sess-A",
                    stream_id="st1",
                    hermes_home_key="home-1",
                )

                self.assertEqual(pipeline.get_stats()["active_streams"], 3)

                closed_a = pipeline.end_session("sess-A", hermes_home_key="home-1", wait=True)
                self.assertEqual(closed_a, 1)
                self.assertEqual(pipeline.get_stats()["active_streams"], 2)

                pipeline.end_session("sess-B", hermes_home_key="home-1", wait=True)
                pipeline.end_session("sess-A", hermes_home_key="home-2", wait=True)
                self.assertEqual(pipeline.get_stats()["active_streams"], 0)

                all_rows = store.get_last(10)
                by_key = {(r.hermes_home_key, r.session_id): r.translated_text for r in all_rows}
                self.assertEqual(
                    by_key[("home-1", "sess-A")],
                    "RU:Alpha part one and alpha part two.",
                )
                self.assertEqual(
                    by_key[("home-1", "sess-B")],
                    "RU:Beta complete message for session B. ",
                )
                self.assertEqual(
                    by_key[("home-2", "sess-A")],
                    "RU:Other home profile thought. ",
                )
            finally:
                pipeline.shutdown()

    def test_skips_blank_without_emitting_or_recording_and_skips_english(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=3.0,
                target_language=lang,
            )
        )
        screen_out: list[str] = []
        callbacks: list[TranslationResult] = []
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=True)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    buffer_min_chars=25,
                    buffer_max_chars=200,
                    write_live_log=True,
                ),
                translator=translator,
                store=store,
                output_writer=screen_out.append,
                on_chunk_delivered=lambda _k, res: callbacks.append(res),
            )
            try:
                # Non-English target: even Cyrillic text is sent to translator
                russian_text = "Давайте проверим файл `chunker.py` и убедимся в работе. "
                pipeline.push_delta(russian_text, session_id="s-ru", stream_id="1")
                pipeline.end_stream("s-ru", "1", wait=True)
                self.assertEqual(len(translator.calls), 1)
                ru_rows = store.get_last(5, session_id="s-ru")
                self.assertEqual(len(ru_rows), 1)
                self.assertFalse(ru_rows[0].skipped)

                # Whitespace-only chunk: skipped with zero LLM call, NOT emitted/recorded,
                # but increments skipped_chunks and fires on_chunk_delivered.
                screen_count_before = len(screen_out)
                log_path = Path(tmp) / "live.log"
                log_before = log_path.read_text(encoding="utf-8")
                pipeline.push_delta("   \n\t  ", session_id="s-blank", stream_id="1")
                pipeline.end_stream("s-blank", "1", wait=True)
                self.assertEqual(len(translator.calls), 1)
                self.assertEqual(len(screen_out), screen_count_before)
                self.assertEqual(store.get_last(5, session_id="s-blank"), [])
                self.assertEqual(log_path.read_text(encoding="utf-8"), log_before)
                self.assertTrue(callbacks[-1].skipped)

                # English target ("en" or "en-US") skips translation with zero LLM call
                # and still emits/records
                pipeline.update_settings(target_language="en-US")
                en_text = "Let's check the implementation details carefully."
                pipeline.push_delta(en_text, session_id="s-en", stream_id="1")
                pipeline.end_stream("s-en", "1", wait=True)
                self.assertEqual(len(translator.calls), 1)

                en_rows = store.get_last(5, session_id="s-en")
                self.assertEqual(len(en_rows), 1)
                self.assertEqual(en_rows[0].translated_text, en_text)
                self.assertTrue(en_rows[0].skipped)
                self.assertFalse(en_rows[0].fallback)

                stats = pipeline.get_stats()
                self.assertEqual(stats["translated_chunks"], 1)
                self.assertEqual(stats["skipped_chunks"], 2)
            finally:
                pipeline.shutdown()

    def test_pure_code_slice_skips_llm_and_passes_context_and_fence_meta(self) -> None:
        rich = _RichStubTranslator(
            lambda text, lang, _ctx, _fence: TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=4.0,
                target_language=lang,
            )
        )
        screen_out: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=True)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    buffer_min_chars=30,
                    buffer_max_chars=120,
                    write_live_log=True,
                    adaptive_chunking=False,
                ),
                translator=rich,
                store=store,
                output_writer=screen_out.append,
            )
            try:
                fence = chr(96) * 3
                # 1. Pure fenced code block -> skipped by LLM, still emitted & recorded
                pure_code = f"{fence}python\ndef add(a, b):\n    return a + b\n{fence}\n"
                pipeline.start_stream("s-code", "st1")
                pipeline.push_delta(pure_code, session_id="s-code", stream_id="st1")
                pipeline.end_stream("s-code", "st1", wait=True)

                self.assertEqual(len(rich.calls), 0)
                self.assertEqual(pipeline.get_stats()["skipped_chunks"], 1)
                code_rows = store.get_last(5, session_id="s-code")
                self.assertEqual(len(code_rows), 1)
                self.assertTrue(code_rows[0].skipped)
                self.assertIn("def add(a, b):", code_rows[0].translated_text)
                self.assertIn("def add(a, b):", "".join(screen_out))

                # 2. Multi-chunk stream: prose chunk 1 -> prose chunk 2 receives source context
                pipeline.start_stream("s-ctx", "st2")
                pipeline.push_delta(
                    "First prose sentence explains the database migration plan. ",
                    session_id="s-ctx",
                    stream_id="st2",
                )
                pipeline.push_delta(
                    "Second prose sentence verifies the index creation step. ",
                    session_id="s-ctx",
                    stream_id="st2",
                )
                pipeline.end_stream("s-ctx", "st2", wait=True)

                self.assertEqual(len(rich.calls), 2)
                self.assertIsNone(rich.calls[0]["context"])
                self.assertFalse(rich.calls[0]["in_code_fence"])
                self.assertIsNotNone(rich.calls[1]["context"])
                self.assertIn("database migration plan", str(rich.calls[1]["context"]))
                self.assertLessEqual(len(str(rich.calls[1]["context"])), 160)

                # 3. Chunk starting inside an open code fence passes in_code_fence=True
                rich.calls.clear()
                pipeline.start_stream("s-fence", "st3")
                pipeline.push_delta(
                    f"Intro text before fence.\n{fence}python\nline_one = 1\n",
                    session_id="s-fence",
                    stream_id="st3",
                )
                # Force flush while still inside open fence, then send closing fence + prose
                pipeline.flush_stream_buffer("s-fence", "st3")
                pipeline.push_delta(
                    f"line_two = 2\n{fence}\nClosing prose after the block.",
                    session_id="s-fence",
                    stream_id="st3",
                )
                pipeline.end_stream("s-fence", "st3", wait=True)

                self.assertEqual(len(rich.calls), 2)
                self.assertFalse(rich.calls[0]["in_code_fence"])
                self.assertTrue(rich.calls[1]["in_code_fence"])
            finally:
                pipeline.shutdown()

    def test_per_session_language_isolation_and_end_session_cleanup(self) -> None:
        seen: list[tuple[str, str]] = []

        def handle(text: str, lang: str) -> TranslationResult:
            seen.append((text.strip(), lang))
            return TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=2.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(target_language="ru", buffer_min_chars=15, buffer_max_chars=200),
                translator=_StubTranslator(handle),
                store=store,
            )
            try:
                pipeline.start_stream("sess-A", "t1")
                pipeline.push_delta("Alpha start ", session_id="sess-A", stream_id="t1")

                # Session B switches to German — must NOT affect Session A's active stream
                pipeline.set_session_language("sess-B", "de")
                self.assertEqual(pipeline.get_session_language("sess-B"), "de")
                self.assertIsNone(pipeline.get_session_language("sess-A"))

                pipeline.push_delta("and alpha finish.", session_id="sess-A", stream_id="t1")
                pipeline.end_stream("sess-A", "t1", wait=True)

                pipeline.push_delta("Beta thought in German.", session_id="sess-B", stream_id="t1")
                pipeline.end_stream("sess-B", "t1", wait=True)

                self.assertIn(("Alpha start and alpha finish.", "ru"), seen)
                self.assertIn(("Beta thought in German.", "de"), seen)

                # end_session clears Session B's language override
                pipeline.end_session("sess-B", wait=True)
                self.assertIsNone(pipeline.get_session_language("sess-B"))

                # Global clear_session_language clears all remaining overrides
                pipeline.set_session_language("sess-A", "uk")
                pipeline.set_session_language("sess-C", "fr")
                pipeline.clear_session_language()
                self.assertIsNone(pipeline.get_session_language("sess-A"))
                self.assertIsNone(pipeline.get_session_language("sess-C"))
            finally:
                pipeline.shutdown()

    def test_end_stream_and_end_session_default_non_blocking(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def slow_handle(text: str, lang: str) -> TranslationResult:
            entered.set()
            release.wait(timeout=2.0)
            return TranslationResult(text="RU:" + text, original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=15, buffer_max_chars=120),
                translator=_StubTranslator(slow_handle),
                store=store,
            )
            try:
                pipeline.push_delta(
                    "Slow chunk waiting on external translator. ",
                    session_id="s-nb",
                    stream_id="1",
                )
                self.assertTrue(entered.wait(timeout=1.0))

                t0 = time.monotonic()
                res = pipeline.end_stream("s-nb", "1")
                elapsed = time.monotonic() - t0
                self.assertTrue(res)
                self.assertLess(elapsed, 0.25)

                pipeline.push_delta(
                    "Another slow chunk for end_session. ",
                    session_id="s-nb2",
                    stream_id="1",
                )
                t1 = time.monotonic()
                closed = pipeline.end_session("s-nb2")
                elapsed2 = time.monotonic() - t1
                self.assertEqual(closed, 1)
                self.assertLess(elapsed2, 0.25)
            finally:
                release.set()
                pipeline.shutdown(wait=True, timeout_s=2.0)

    def test_start_stream_collision_flushes_previous_tail_with_isolated_headers(self) -> None:
        delivered: list[str] = []
        screen_out: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            return TranslationResult(text="RU:" + text, original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=100, buffer_max_chars=300, flush_idle_ms=0),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _key, res: delivered.append(res.text),
                output_writer=screen_out.append,
            )
            try:
                pipeline.start_stream("s-coll", "default")
                pipeline.push_delta("tail one", session_id="s-coll", stream_id="default")
                # Collide on same key -> must flush "tail one" instead of dropping it,
                # and each _StreamState tracks its own header_emitted without racing.
                pipeline.start_stream("s-coll", "default")
                pipeline.push_delta("tail two", session_id="s-coll", stream_id="default")
                pipeline.end_stream("s-coll", "default", wait=True)

                deadline = time.monotonic() + 1.0
                while len(delivered) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)

                self.assertEqual(set(delivered), {"RU:tail one", "RU:tail two"})
                self.assertEqual("".join(screen_out).count("[thinking]"), 2)
            finally:
                pipeline.shutdown()

    def test_worker_self_terminates_after_idle_flush_and_preserves_header(self) -> None:
        delivered: list[str] = []
        screen_out: list[str] = []
        done1 = threading.Event()
        done2 = threading.Event()
        spawned_threads: list[threading.Thread] = []

        def tracking_spawner(target, *, name: str, daemon: bool = True) -> threading.Thread:
            t = threading.Thread(target=target, name=name, daemon=daemon)
            spawned_threads.append(t)
            t.start()
            return t

        def handle(text: str, lang: str) -> TranslationResult:
            delivered.append(text)
            if len(delivered) == 1:
                done1.set()
            elif len(delivered) == 2:
                done2.set()
            return TranslationResult(
                text="RU:" + text,
                original_text=text,
                latency_ms=2.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=120, buffer_max_chars=450, flush_idle_ms=40),
                translator=_StubTranslator(handle),
                store=store,
                output_writer=screen_out.append,
                thread_spawner=tracking_spawner,
            )
            try:
                pipeline.push_delta(
                    "First short fragment without ending",
                    session_id="s-auto-idle",
                    stream_id="1",
                )
                self.assertTrue(done1.wait(timeout=1.5))
                self.assertEqual(len(spawned_threads), 1)
                spawned_threads[0].join(timeout=1.0)
                self.assertFalse(spawned_threads[0].is_alive())

                # Future delta on the same stream restarts a worker cleanly WITHOUT repeating [thinking]
                pipeline.push_delta(
                    "Second short fragment later",
                    session_id="s-auto-idle",
                    stream_id="1",
                )
                self.assertTrue(done2.wait(timeout=1.5))
                self.assertEqual(len(spawned_threads), 2)
                spawned_threads[1].join(timeout=1.0)
                self.assertFalse(spawned_threads[1].is_alive())

                self.assertEqual(
                    delivered,
                    [
                        "First short fragment without ending",
                        "Second short fragment later",
                    ],
                )
                self.assertEqual("".join(screen_out).count("[thinking]"), 1)
            finally:
                pipeline.shutdown()

    def test_full_screen_output_no_truncation_and_skipped_printed(self) -> None:
        out: list[str] = []
        long_multiline = "\n".join(
            f"Строка рассуждения #{i} — полный текст без обрезки." for i in range(1, 22)
        )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(target_language="ru", buffer_min_chars=50, buffer_max_chars=2000),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(
                        text=long_multiline,
                        original_text=text,
                        target_language=lang,
                    )
                ),
                store=store,
                output_writer=out.append,
            )
            try:
                pipeline.push_delta(
                    "Long reasoning block to translate completely.",
                    session_id="s-full",
                    stream_id="1",
                )
                pipeline.end_stream("s-full", "1", wait=True)

                rendered = "".join(out)
                self.assertIn("[thinking]", rendered)
                for i in range(1, 22):
                    self.assertIn(f"Строка рассуждения #{i}", rendered)

                # English target skips LLM call but still prints reasoning to CLI screen
                out.clear()
                pipeline.update_settings(target_language="en")
                pipeline.push_delta(
                    "Direct English reasoning line.",
                    session_id="s-en-out",
                    stream_id="2",
                )
                pipeline.end_stream("s-en-out", "2", wait=True)
                self.assertIn("[thinking]", "".join(out))
                self.assertIn("Direct English reasoning line.", "".join(out))
            finally:
                pipeline.shutdown()

    def test_fail_open_on_translator_exception_and_fallback_result(self) -> None:
        calls = 0

        def flaky(text: str, lang: str) -> TranslationResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("network down")
            return TranslationResult(
                text=text,
                original_text=text,
                fallback=True,
                latency_ms=12.0,
                error="HTTP 503",
                model="openai/gpt-oss-120b",
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=30,
                    buffer_max_chars=200,
                    adaptive_chunking=False,
                ),
                translator=_StubTranslator(flaky),
                store=store,
                output_writer=lambda _s: None,
            )
            try:
                p1 = "First English sentence that fails with exception. "
                p2 = "Second English sentence returning fallback result. "
                with self.assertLogs("thinking_to", level="WARNING") as logs:
                    pipeline.push_delta(p1, session_id="s-err", stream_id="1")
                    pipeline.push_delta(p2, session_id="s-err", stream_id="1")
                    pipeline.end_stream("s-err", "1", wait=True)

                self.assertTrue(any("network down" in line for line in logs.output))
                self.assertTrue(any("HTTP 503" in line for line in logs.output))

                stats = pipeline.get_stats()
                self.assertEqual(stats["fallback_chunks"], 2)
                self.assertEqual(stats["error_count"], 2)
                self.assertEqual(stats["translated_chunks"], 0)

                rows = store.get_last(5, session_id="s-err")
                self.assertEqual([r.translated_text for r in reversed(rows)], [p1, p2])
                self.assertTrue(all(r.fallback for r in rows))
            finally:
                pipeline.shutdown()

    def test_preserve_original_false_and_store_errors_log_warnings(self) -> None:
        calls = 0
        delivered: list[str] = []

        def flaky(text: str, lang: str) -> TranslationResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("hard boom")
            return TranslationResult(
                text=f"RU:{text}",
                original_text=text,
                latency_ms=3.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=True)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=25,
                    buffer_max_chars=200,
                    preserve_original_on_error=False,
                    write_live_log=True,
                    adaptive_chunking=False,
                ),
                translator=_StubTranslator(flaky),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res.text),
            )
            try:
                with (
                    mock.patch.object(
                        store, "record_thought", side_effect=OSError("disk full db")
                    ),
                    mock.patch.object(
                        store, "append_live_log", side_effect=OSError("disk full log")
                    ),
                    self.assertLogs("thinking_to", level="WARNING") as logs,
                ):
                    pipeline.push_delta(
                        "First chunk raises with preserve_original=False. ",
                        session_id="s-warn",
                        stream_id="1",
                    )
                    pipeline.push_delta(
                        "Second chunk succeeds but store writes fail. ",
                        session_id="s-warn",
                        stream_id="1",
                    )
                    pipeline.end_stream("s-warn", "1", wait=True)

                joined = "\n".join(logs.output)
                self.assertIn("hard boom", joined)
                self.assertIn("disk full db", joined)
                self.assertIn("disk full log", joined)
                self.assertEqual(len(delivered), 1)
                self.assertTrue(delivered[0].startswith("RU:Second chunk"))
            finally:
                pipeline.shutdown()

    def test_idle_flush_ttl_eviction_and_throttle(self) -> None:
        clock = _FakeClock(initial_ms=1000.0)
        worker_gate = threading.Event()
        delivered = threading.Event()

        def gated_spawner(target, *, name: str, daemon: bool = True) -> threading.Thread:
            def runner() -> None:
                worker_gate.wait(timeout=2.0)
                target()

            t = threading.Thread(target=runner, name=name, daemon=daemon)
            t.start()
            return t

        def handle(text: str, lang: str) -> TranslationResult:
            delivered.set()
            return TranslationResult(
                text="RU:" + text,
                original_text=text,
                latency_ms=3.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=120, buffer_max_chars=450, flush_idle_ms=500),
                translator=_StubTranslator(handle),
                store=store,
                clock_ms=clock,
                ttl_s=2.0,
                thread_spawner=gated_spawner,
            )
            try:
                with mock.patch.object(
                    pipeline, "evict_expired", wraps=pipeline.evict_expired
                ) as spy_evict:
                    pipeline.push_delta(
                        "Partial reasoning text without punctuation",
                        session_id="s-idle",
                        stream_id="1",
                    )
                    # Second delta within 30s throttle window must NOT call evict_expired again
                    clock.advance(100.0)
                    pipeline.push_delta(
                        " more",
                        session_id="s-idle",
                        stream_id="1",
                    )
                    self.assertEqual(spy_evict.call_count, 1)

                self.assertEqual(pipeline.flush_idle_streams(now_ms=1300.0), 0)
                clock.advance(600.0)
                self.assertEqual(pipeline.flush_idle_streams(), 1)

                worker_gate.set()
                self.assertTrue(delivered.wait(timeout=1.0))

                clock.advance(2500.0)
                evicted = pipeline.evict_expired()
                self.assertEqual(evicted, 1)
                self.assertEqual(pipeline.get_stats()["active_streams"], 0)
            finally:
                worker_gate.set()
                pipeline.shutdown()

    def test_flush_idle_ms_zero_disables_flush_idle_streams(self) -> None:
        clock = _FakeClock(initial_ms=1000.0)
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=120, buffer_max_chars=450, flush_idle_ms=0),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(text=text, original_text=text)
                ),
                store=store,
                clock_ms=clock,
            )
            try:
                pipeline.push_delta("short buffer", session_id="s-zero", stream_id="1")
                clock.advance(60_000.0)
                self.assertEqual(pipeline.flush_idle_streams(), 0)
            finally:
                pipeline.shutdown()

    def test_sub_threshold_deltas_do_not_wake_running_worker(self) -> None:
        worker_gate = threading.Event()

        def gated_spawner(target, *, name: str, daemon: bool = True) -> threading.Thread:
            def runner() -> None:
                worker_gate.wait(timeout=2.0)
                target()

            t = threading.Thread(target=runner, name=name, daemon=daemon)
            t.start()
            return t

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=100, buffer_max_chars=300, flush_idle_ms=500),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(text=text, original_text=text)
                ),
                store=store,
                thread_spawner=gated_spawner,
            )
            try:
                pipeline.start_stream("s-wake", "1")
                state = pipeline._streams[("default", "s-wake", "1")]
                notify_calls = 0
                orig_notify = state.cond.notify_all

                def counting_notify() -> None:
                    nonlocal notify_calls
                    notify_calls += 1
                    orig_notify()

                state.cond.notify_all = counting_notify  # type: ignore[method-assign]
                pipeline.push_delta("tok1 ", session_id="s-wake", stream_id="1")
                self.assertEqual(notify_calls, 1)  # worker just started
                pipeline.push_delta("tok2 ", session_id="s-wake", stream_id="1")
                pipeline.push_delta("tok3 ", session_id="s-wake", stream_id="1")
                self.assertEqual(notify_calls, 1)  # no spurious wakes on sub-threshold tokens
            finally:
                worker_gate.set()
                pipeline.shutdown()

    def test_sub_threshold_delta_while_in_flight_switches_to_timed_idle_flush(self) -> None:
        chunk1_entered = threading.Event()
        chunk2_started = threading.Event()
        release_chunk1 = threading.Event()
        delivered: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            if "First" in text:
                chunk1_entered.set()
                # Hold Chunk 1 until Chunk 2 starts concurrently via idle flush!
                release_chunk1.wait(timeout=2.0)
                return TranslationResult(
                    text=f"[RU-1] {text}",
                    original_text=text,
                    target_language=lang,
                )
            chunk2_started.set()
            return TranslationResult(
                text=f"[RU-2] {text}",
                original_text=text,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=30,
                    buffer_max_chars=200,
                    flush_idle_ms=40,
                    max_concurrency=2,
                    adaptive_chunking=False,
                ),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res.text),
            )
            try:
                pipeline.start_stream("s-inflight-idle", "st1")
                # Chunk 1 exceeds buffer_min_chars and leaves buffer empty while in flight
                pipeline.push_delta(
                    "First chunk exceeds threshold cleanly. ",
                    session_id="s-inflight-idle",
                    stream_id="st1",
                )
                self.assertTrue(chunk1_entered.wait(timeout=1.5))
                # Let worker enter untimed cond.wait() while Chunk 1 is in flight and buffer empty
                time.sleep(0.03)

                # Now send a sub-threshold Chunk 2 (buffer transitions empty -> non-empty)
                pipeline.push_delta(
                    "Short tail",
                    session_id="s-inflight-idle",
                    stream_id="st1",
                )

                # Worker MUST wake up, switch to timed 40ms idle flush, and dispatch Chunk 2
                # BEFORE Chunk 1 finishes!
                self.assertTrue(
                    chunk2_started.wait(timeout=1.0),
                    "Chunk 2 should be idle-flushed and dispatched concurrently while Chunk 1 is in flight",
                )
                release_chunk1.set()
                self.assertTrue(pipeline.end_stream("s-inflight-idle", "st1", wait=True, timeout_s=2.0))
                self.assertEqual(len(delivered), 2)
                self.assertTrue(delivered[0].startswith("[RU-1]"))
                self.assertTrue(delivered[1].startswith("[RU-2]"))
            finally:
                release_chunk1.set()
                pipeline.shutdown()

    def test_update_settings_is_thread_safe_and_shutdown_closes_translator(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(
                text=f"{lang}:{text}",
                original_text=text,
                latency_ms=4.0,
                target_language=lang,
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=False)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    write_live_log=False,
                    buffer_min_chars=25,
                ),
                translator=translator,
                store=store,
            )
            errors: list[BaseException] = []

            def updater() -> None:
                try:
                    for lang in ("uk", "de", "ru", "fr"):
                        pipeline.update_settings(target_language=lang, write_live_log=True)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            def producer() -> None:
                try:
                    for idx in range(8):
                        pipeline.push_delta(
                            f"Inspecting configuration parameters #{idx} cleanly. ",
                            session_id="s-race",
                            stream_id=str(idx),
                        )
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=updater)
            t2 = threading.Thread(target=producer)
            t1.start()
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)

            self.assertEqual(errors, [])
            pipeline.shutdown(wait=True)
            self.assertTrue(translator.closed)
            self.assertTrue((Path(tmp) / "live.log").exists())

    def test_update_settings_reuses_translator_for_non_transport_and_exposes_circuit_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            stub = _StubTranslator(
                lambda text, lang: TranslationResult(text=text, original_text=text),
                circuit_open=True,
            )
            p_stub = ReasoningPipeline(_make_settings(), translator=stub, store=store)
            try:
                self.assertTrue(p_stub.get_stats()["circuit_open"])
                stub.circuit_open = False
                self.assertFalse(p_stub.get_stats()["circuit_open"])
            finally:
                p_stub.shutdown()

            pipeline = ReasoningPipeline(
                _make_settings(
                    translator_url="https://example.invalid/v1",
                    target_language="ru",
                ),
                store=_make_store(tmp),
            )
            try:
                initial_translator = pipeline._get_config().translator
                self.assertFalse(pipeline.get_stats()["circuit_open"])

                # All non-transport settings must reuse the existing Translator
                pipeline.update_settings(
                    target_language="uk",
                    auto_detect_language=False,
                    adaptive_chunking=False,
                    max_concurrency=3,
                    drain_on_stream_end_ms=500,
                    enabled=False,
                    write_live_log=True,
                    keep_history_count=20,
                )
                self.assertIs(pipeline._get_config().translator, initial_translator)
                self.assertEqual(pipeline._retired_translators, [])

                # Transport change rebuilds Translator and retires the previous one
                pipeline.update_settings(translator_model="other-model")
                self.assertIsNot(pipeline._get_config().translator, initial_translator)
                self.assertEqual(pipeline._retired_translators, [initial_translator])
            finally:
                pipeline.shutdown()


class TestContextVarPropagation(unittest.TestCase):
    def test_contextvar_propagates_to_fallback_worker_thread(self) -> None:
        seen_values: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            seen_values.append(_PROFILE_VAR.get())
            return TranslationResult(text=text, original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=25, buffer_max_chars=200),
                translator=_StubTranslator(handle),
                store=store,
            )
            token = _PROFILE_VAR.set("profile-alpha")
            try:
                pipeline.push_delta(
                    "This English text needs worker translation.",
                    session_id="ctx-1",
                    stream_id="1",
                )
                pipeline.end_stream("ctx-1", "1", wait=True)
                self.assertEqual(seen_values, ["profile-alpha"])
            finally:
                _PROFILE_VAR.reset(token)
                pipeline.shutdown()

    def test_evict_expired_and_end_session_preserve_original_stream_context(self) -> None:
        """Session B triggering eviction/shutdown must NEVER hijack Session A's bound context."""
        clock = _FakeClock(initial_ms=1000.0)
        delivered_contexts: list[tuple[str, str]] = []
        done_evict = threading.Event()
        done_end_sess = threading.Event()

        def output_writer(payload: str) -> None:
            ctx_val = _PROFILE_VAR.get()
            delivered_contexts.append((ctx_val, payload))
            if "Alpha-evict" in payload:
                done_evict.set()
            if "Alpha-endsess" in payload:
                done_end_sess.set()

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=200, buffer_max_chars=500, flush_idle_ms=0),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(
                        text=f"RU:{text}",
                        original_text=text,
                        target_language=lang,
                    )
                ),
                store=store,
                clock_ms=clock,
                ttl_s=1.0,
                output_writer=output_writer,
            )
            try:
                # Session A buffers sub-threshold text (no worker started yet!)
                tok_a = _PROFILE_VAR.set("session-A-bound")
                try:
                    pipeline.start_stream("sess-A", "evict-1")
                    pipeline.push_delta("Alpha-evict tail", session_id="sess-A", stream_id="evict-1")
                    pipeline.start_stream("sess-A", "endsess-2")
                    pipeline.push_delta("Alpha-endsess tail", session_id="sess-A", stream_id="endsess-2")
                finally:
                    _PROFILE_VAR.reset(tok_a)

                # Session B triggers evict_expired() under Session B's context!
                clock.advance(5000.0)
                tok_b = _PROFILE_VAR.set("session-B-bound")
                try:
                    evicted = pipeline.evict_expired()
                    self.assertEqual(evicted, 2)
                finally:
                    _PROFILE_VAR.reset(tok_b)

                self.assertTrue(done_evict.wait(timeout=2.0))
                self.assertTrue(done_end_sess.wait(timeout=2.0))

                for ctx_val, payload in delivered_contexts:
                    if "Alpha-" in payload:
                        self.assertEqual(ctx_val, "session-A-bound")
            finally:
                pipeline.shutdown()

    def test_uses_agent_memory_provider_spawn_context_thread_when_available(self) -> None:
        spawn_calls: list[str] = []

        def fake_spawn_context_thread(target, *, name: str, daemon: bool = True):
            spawn_calls.append(name)
            ctx = contextvars.copy_context()
            return threading.Thread(target=ctx.run, args=(target,), name=name, daemon=daemon)

        fake_agent_pkg = types.ModuleType("agent")
        fake_mp_mod = types.ModuleType("agent.memory_provider")
        fake_mp_mod.spawn_context_thread = fake_spawn_context_thread

        prev_agent = sys.modules.get("agent")
        prev_mp = sys.modules.get("agent.memory_provider")
        sys.modules["agent"] = fake_agent_pkg
        sys.modules["agent.memory_provider"] = fake_mp_mod

        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = _make_store(tmp)
                pipeline = ReasoningPipeline(
                    _make_settings(buffer_min_chars=20, buffer_max_chars=200),
                    translator=_StubTranslator(
                        lambda text, lang: TranslationResult(
                            text="ok", original_text=text, target_language=lang
                        )
                    ),
                    store=store,
                )
                try:
                    pipeline.push_delta(
                        "Translate this sentence cleanly.",
                        session_id="ctx-hermes",
                        stream_id="1",
                    )
                    pipeline.end_stream("ctx-hermes", "1", wait=True)
                    self.assertEqual(len(spawn_calls), 1)
                    self.assertIn("ctx-hermes", spawn_calls[0])
                finally:
                    pipeline.shutdown()
        finally:
            if prev_agent is None:
                sys.modules.pop("agent", None)
            else:
                sys.modules["agent"] = prev_agent
            if prev_mp is None:
                sys.modules.pop("agent.memory_provider", None)
            else:
                sys.modules["agent.memory_provider"] = prev_mp

    def test_enqueued_chunk_keeps_target_language_across_switch(self) -> None:
        seen_langs: list[str] = []
        release_first = threading.Event()
        first_entered = threading.Event()

        def handle(text: str, lang: str) -> TranslationResult:
            seen_langs.append(lang)
            if len(seen_langs) == 1:
                first_entered.set()
                release_first.wait(timeout=2.0)
            return TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    buffer_min_chars=10,
                    buffer_max_chars=200,
                    max_concurrency=1,
                ),
                translator=_StubTranslator(handle),
                store=store,
            )
            try:
                pipeline.push_delta("First sentence. ", session_id="s1", stream_id="t1")
                self.assertTrue(first_entered.wait(timeout=2.0))
                # Enqueue second chunk while language is still "ru"
                pipeline.push_delta("Second sentence. ", session_id="s1", stream_id="t1")
                # Flip global language to "en" before second chunk runs
                pipeline.update_settings(target_language="en")
                # Next stream starts under "en" and should skip
                pipeline.push_delta("Third sentence. ", session_id="s1", stream_id="t2")
                release_first.set()
                pipeline.end_stream("s1", "t1", wait=True)
                pipeline.end_stream("s1", "t2", wait=True)

                self.assertEqual(seen_langs, ["ru", "ru"])
                stats = pipeline.get_stats()
                self.assertEqual(stats["translated_chunks"], 2)
                self.assertEqual(stats["skipped_chunks"], 1)
            finally:
                pipeline.shutdown()


class TestAdaptiveCoalescingAndNagle(unittest.TestCase):
    def test_nagle_immediate_chunk0_and_coalescing_eliminates_orphan_tail(self) -> None:
        chunk1_entered = threading.Event()
        release_chunk1 = threading.Event()
        slot2_premature = threading.Event()
        calls: list[str] = []
        delivered: list[str] = []
        lock = threading.Lock()

        def handle(text: str, lang: str) -> TranslationResult:
            with lock:
                calls.append(text)
                call_num = len(calls)
            if call_num == 1:
                chunk1_entered.set()
                release_chunk1.wait(timeout=2.0)
            else:
                if not release_chunk1.is_set():
                    slot2_premature.set()
            return TranslationResult(
                text=f"[RU#{call_num}] {text}",
                original_text=text,
                latency_ms=100.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            # max=240, min=30 -> nagle_threshold = min(240, max(60, 180)) = 180
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=30,
                    buffer_max_chars=240,
                    max_concurrency=2,
                    adaptive_chunking=True,
                ),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res.text),
            )
            try:
                pipeline.start_stream("s-nagle", "st1")
                c1 = "First chunk dispatches right away with zero delay. "
                c2 = "Second chunk arrives while first is in flight. "
                c3 = "Third chunk also queues while first runs. "
                tail = "Short 14ch tail"
                # Chunk 1 dispatches immediately (in_flight == 0 -> 0ms TTFC penalty).
                pipeline.push_delta(c1, session_id="s-nagle", stream_id="st1")
                self.assertTrue(chunk1_entered.wait(timeout=1.5))

                # Enqueue Chunk 2, Chunk 3, and a 15-char orphan tail while Chunk 1 is in flight.
                # Combined length = 47 + 42 + 15 = 104 < nagle_threshold (180), so Nagle holds them!
                pipeline.push_delta(c2, session_id="s-nagle", stream_id="st1")
                pipeline.push_delta(c3, session_id="s-nagle", stream_id="st1")
                pipeline.push_delta(tail, session_id="s-nagle", stream_id="st1")
                pipeline.flush_stream_buffer("s-nagle", "st1")

                time.sleep(0.05)
                self.assertFalse(
                    slot2_premature.is_set(),
                    "Nagle gate must hold sub-threshold queued chunks while Chunk 1 is in flight",
                )

                # Once Chunk 1 finishes, queued chunks + orphan tail coalesce into ONE call!
                release_chunk1.set()
                self.assertTrue(pipeline.end_stream("s-nagle", "st1", wait=True, timeout_s=2.0))

                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0], c1)
                self.assertEqual(calls[1], c2 + c3 + tail)
                self.assertEqual(len(delivered), 2)
                self.assertTrue(delivered[0].startswith("[RU#1]"))
                self.assertTrue(delivered[1].startswith("[RU#2]"))
            finally:
                release_chunk1.set()
                pipeline.shutdown()

    def test_nagle_opens_slot2_at_threshold_while_chunk1_in_flight(self) -> None:
        chunk1_entered = threading.Event()
        slot2_entered = threading.Event()
        release_chunk1 = threading.Event()
        calls: list[str] = []
        delivered: list[str] = []
        lock = threading.Lock()

        def handle(text: str, lang: str) -> TranslationResult:
            with lock:
                calls.append(text)
                idx = len(calls)
            if idx == 1:
                chunk1_entered.set()
                release_chunk1.wait(timeout=2.0)
            elif idx == 2:
                slot2_entered.set()
            return TranslationResult(
                text=f"[RU#{idx}] {text}",
                original_text=text,
                latency_ms=50.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            # max=120, min=30 -> nagle_threshold = min(120, max(60, 90)) = 90
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=30,
                    buffer_max_chars=120,
                    max_concurrency=2,
                    adaptive_chunking=True,
                ),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res.text),
            )
            try:
                pipeline.start_stream("s-thresh", "st1")
                c1 = "Chunk one enters slot one immediately. "
                c2 = "Chunk two has forty-six characters in total. "  # 45 chars < 90
                c3 = "Chunk three adds fifty more characters cleanly. "  # 48 chars -> total 93 >= 90 <= 120

                pipeline.push_delta(c1, session_id="s-thresh", stream_id="st1")
                self.assertTrue(chunk1_entered.wait(timeout=1.5))

                pipeline.push_delta(c2, session_id="s-thresh", stream_id="st1")
                time.sleep(0.04)
                self.assertFalse(slot2_entered.is_set())

                # Pushing c3 crosses nagle_threshold=90 -> slot 2 MUST open while c1 is still in flight!
                pipeline.push_delta(c3, session_id="s-thresh", stream_id="st1")
                self.assertTrue(
                    slot2_entered.wait(timeout=1.5),
                    "Slot 2 should open concurrently once queued run reaches nagle_threshold",
                )
                release_chunk1.set()
                self.assertTrue(pipeline.end_stream("s-thresh", "st1", wait=True, timeout_s=2.0))

                self.assertEqual(calls, [c1, c2 + c3])
                self.assertEqual(len(delivered), 2)
                self.assertTrue(delivered[0].startswith("[RU#1]"))
                self.assertTrue(delivered[1].startswith("[RU#2]"))
            finally:
                release_chunk1.set()
                pipeline.shutdown()

    def test_nagle_barrier_sealing_on_pure_code_and_language_switch(self) -> None:
        fence = chr(96) * 3

        # Case A: pure code block seals preceding small prose chunk and never merges with it
        chunk1_entered = threading.Event()
        chunk2_entered = threading.Event()
        release_chunk1 = threading.Event()
        calls: list[tuple[str, str]] = []
        delivered: list[TranslationResult] = []
        lock = threading.Lock()

        def handle_code_barrier(text: str, lang: str) -> TranslationResult:
            with lock:
                calls.append((text, lang))
                idx = len(calls)
            if idx == 1:
                chunk1_entered.set()
                release_chunk1.wait(timeout=2.0)
            elif idx == 2:
                chunk2_entered.set()
            return TranslationResult(
                text=f"[{lang}#{idx}] {text}",
                original_text=text,
                latency_ms=20.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            # max=300, min=30 -> nagle_threshold = 225
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    buffer_min_chars=30,
                    buffer_max_chars=300,
                    max_concurrency=2,
                    adaptive_chunking=True,
                ),
                translator=_StubTranslator(handle_code_barrier),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res),
            )
            try:
                pipeline.start_stream("s-bar", "st1")
                p1 = "First prose sentence enters flight immediately. "
                p2 = "Small prose before code block.\n"  # 31 chars < 225, ends at line start
                code_blk = f"{fence}python\nx = 42\nprint(x)\n{fence}\n"

                pipeline.push_delta(p1, session_id="s-bar", stream_id="st1")
                self.assertTrue(chunk1_entered.wait(timeout=1.5))

                pipeline.push_delta(p2, session_id="s-bar", stream_id="st1")
                time.sleep(0.04)
                self.assertFalse(chunk2_entered.is_set())

                # Enqueueing pure code behind p2 seals p2 -> slot 2 dispatches p2 immediately!
                pipeline.push_delta(code_blk, session_id="s-bar", stream_id="st1")
                self.assertTrue(
                    chunk2_entered.wait(timeout=1.5),
                    "Pure code barrier behind p2 should seal p2 and bypass Nagle wait",
                )
                release_chunk1.set()
                self.assertTrue(pipeline.end_stream("s-bar", "st1", wait=True, timeout_s=2.0))

                self.assertEqual(calls, [(p1, "ru"), (p2, "ru")])
                self.assertEqual(len(delivered), 3)
                self.assertFalse(delivered[0].skipped)
                self.assertFalse(delivered[1].skipped)
                self.assertTrue(delivered[2].skipped)
                self.assertEqual(delivered[2].text, code_blk)
            finally:
                release_chunk1.set()
                pipeline.shutdown()

        # Case B: language switch seals preceding small chunk and never merges across languages
        lang_c1_entered = threading.Event()
        lang_c2_entered = threading.Event()
        lang_release = threading.Event()
        lang_calls: list[tuple[str, str]] = []
        lang_lock = threading.Lock()

        def handle_lang_barrier(text: str, lang: str) -> TranslationResult:
            with lang_lock:
                lang_calls.append((text, lang))
                idx = len(lang_calls)
            if idx == 1:
                lang_c1_entered.set()
                lang_release.wait(timeout=2.0)
            elif idx == 2:
                lang_c2_entered.set()
            return TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=15.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    buffer_min_chars=30,
                    buffer_max_chars=300,
                    max_concurrency=2,
                    adaptive_chunking=True,
                ),
                translator=_StubTranslator(handle_lang_barrier),
                store=store,
            )
            try:
                pipeline.start_stream("s-lbar", "st1")
                ru1 = "First Russian chunk enters slot one right away. "
                ru2 = "Second small Russian chunk before switch. "
                de3 = "Third chunk after session switches to German. "

                pipeline.push_delta(ru1, session_id="s-lbar", stream_id="st1")
                self.assertTrue(lang_c1_entered.wait(timeout=1.5))

                pipeline.push_delta(ru2, session_id="s-lbar", stream_id="st1")
                time.sleep(0.04)
                self.assertFalse(lang_c2_entered.is_set())

                # Switch session language to German and push de3 -> seals ru2!
                pipeline.set_session_language("s-lbar", "de")
                pipeline.push_delta(de3, session_id="s-lbar", stream_id="st1")
                self.assertTrue(
                    lang_c2_entered.wait(timeout=1.5),
                    "Language change barrier should seal ru2 and open slot 2 immediately",
                )
                lang_release.set()
                self.assertTrue(pipeline.end_stream("s-lbar", "st1", wait=True, timeout_s=2.0))

                self.assertEqual(lang_calls, [(ru1, "ru"), (ru2, "ru"), (de3, "de")])
            finally:
                lang_release.set()
                pipeline.shutdown()

    def test_adaptive_chunking_false_disables_nagle_and_coalescing(self) -> None:
        chunk1_entered = threading.Event()
        chunk2_entered = threading.Event()
        release_chunk1 = threading.Event()
        calls: list[str] = []
        lock = threading.Lock()

        def handle(text: str, lang: str) -> TranslationResult:
            with lock:
                calls.append(text)
                idx = len(calls)
            if idx == 1:
                chunk1_entered.set()
                release_chunk1.wait(timeout=2.0)
            elif idx == 2:
                chunk2_entered.set()
            return TranslationResult(
                text=f"[RU] {text}",
                original_text=text,
                latency_ms=10.0,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=30,
                    buffer_max_chars=300,
                    max_concurrency=2,
                    adaptive_chunking=False,
                ),
                translator=_StubTranslator(handle),
                store=store,
            )
            try:
                pipeline.start_stream("s-raw", "st1")
                c1 = "Chunk one occupies slot one immediately. "
                c2 = "Small chunk two dispatches right away. "
                c3 = "Small chunk three stays separate too. "

                pipeline.push_delta(c1, session_id="s-raw", stream_id="st1")
                self.assertTrue(chunk1_entered.wait(timeout=1.5))

                # With adaptive_chunking=False, small c2 enters slot 2 immediately!
                pipeline.push_delta(c2, session_id="s-raw", stream_id="st1")
                self.assertTrue(chunk2_entered.wait(timeout=1.5))

                pipeline.push_delta(c3, session_id="s-raw", stream_id="st1")
                release_chunk1.set()
                self.assertTrue(pipeline.end_stream("s-raw", "st1", wait=True, timeout_s=2.0))

                self.assertEqual(calls, [c1, c2, c3])
            finally:
                release_chunk1.set()
                pipeline.shutdown()

    def test_ewma_latency_tracking_and_feedback_into_chunker(self) -> None:
        clock = _FakeClock(initial_ms=1000.0)
        latencies = iter([400.0, 800.0])

        def handle(text: str, lang: str) -> TranslationResult:
            if "fallback" in text:
                return TranslationResult(
                    text=text,
                    original_text=text,
                    fallback=True,
                    latency_ms=9999.0,
                    error="boom",
                    target_language=lang,
                )
            lat = next(latencies, 500.0)
            return TranslationResult(
                text=f"[RU] {text}",
                original_text=text,
                latency_ms=lat,
                target_language=lang,
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=120,
                    buffer_max_chars=600,
                    max_concurrency=1,
                    adaptive_chunking=True,
                ),
                translator=_StubTranslator(handle),
                store=store,
                clock_ms=clock,
            )
            try:
                self.assertIsNone(pipeline.ewma_latency_ms)

                # 1. Successful translation (400ms) initializes ewma_latency_ms = 400.0
                pipeline.push_delta("A" * 125 + ". ", session_id="s-lat", stream_id="st1")
                pipeline.end_stream("s-lat", "st1", wait=True)
                self.assertAlmostEqual(pipeline.ewma_latency_ms or 0.0, 400.0, places=4)

                # 2. Fallback translation must NOT affect ewma_latency_ms
                with self.assertLogs("thinking_to", level="WARNING"):
                    pipeline.push_delta(
                        "Trigger fallback " + "x" * 110 + ". ",
                        session_id="s-lat",
                        stream_id="st-fb",
                    )
                    pipeline.end_stream("s-lat", "st-fb", wait=True)
                self.assertAlmostEqual(pipeline.ewma_latency_ms or 0.0, 400.0, places=4)

                # 3. Skipped English chunk must NOT affect ewma_latency_ms
                pipeline.set_session_language("s-skip", "en")
                pipeline.push_delta("B" * 125 + ". ", session_id="s-skip", stream_id="st-en")
                pipeline.end_stream("s-skip", "st-en", wait=True)
                self.assertAlmostEqual(pipeline.ewma_latency_ms or 0.0, 400.0, places=4)

                # 4. Second successful translation (800ms) updates: 0.25*800 + 0.75*400 = 500.0
                pipeline.push_delta("C" * 125 + ". ", session_id="s-lat", stream_id="st2")
                pipeline.end_stream("s-lat", "st2", wait=True)
                self.assertAlmostEqual(pipeline.ewma_latency_ms or 0.0, 500.0, places=4)

                # 5. Feedback into chunker: fast arrival (0.6 ch/ms) + ewma_latency=500ms ->
                # little_target = 1.2 * 0.6 * 500 = 360 chars!
                pipeline.start_stream("s-fbk", "st3")
                state = pipeline._streams[("default", "s-fbk", "st3")]
                # Chunk 0 emits at 120 chars (t=1000)
                pipeline.push_delta("D" * 125 + ". ", session_id="s-fbk", stream_id="st3")
                # Advance 200ms and push 120 chars -> ewma_rate = 0.6 chars/ms;
                # sentence boundary at 120 chars MUST NOT emit because effective_min == 360!
                clock.advance(200.0)
                pipeline.push_delta("E" * 118 + ". ", session_id="s-fbk", stream_id="st3")
                self.assertEqual(
                    state.chunker.effective_min_chars(pipeline.ewma_latency_ms),
                    360,
                )
                self.assertFalse(state.chunker.is_empty)
                self.assertEqual(len(state.chunker), 120)

                pipeline.end_stream("s-fbk", "st3", wait=True)
            finally:
                pipeline.shutdown()


class _MockDeepLPipelineServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.status_code: int = 200
        self.error_body: bytes = b'{"message": "error"}'
        self.first_request_entered = threading.Event()
        self.release_first_request = threading.Event()
        self.hold_first_request = False
        self._lock = threading.Lock()
        state = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with state._lock:
                    req_idx = len(state.requests)
                    state.requests.append(
                        {"path": self.path, "headers": hdrs, "body": body}
                    )
                if state.hold_first_request and req_idx == 0:
                    state.first_request_entered.set()
                    state.release_first_request.wait(timeout=2.0)

                if state.status_code != 200:
                    code = state.status_code
                    payload = state.error_body
                else:
                    code = 200
                    src = body["text"][0]
                    lang = body["target_lang"]
                    payload = json.dumps(
                        {"translations": [{"text": f"[{lang}] {src}"}]}
                    ).encode("utf-8")

                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        host, port = self._server.server_address
        self.v2_url = f"http://{host}:{port}/v2"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()
        self.status_code = 200
        self.error_body = b'{"message": "error"}'
        self.first_request_entered.clear()
        self.release_first_request.clear()
        self.hold_first_request = False

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestReasoningPipelineDeepL(unittest.TestCase):
    server: _MockDeepLPipelineServer

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockDeepLPipelineServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def setUp(self) -> None:
        self.server.reset()

    def test_deepl_backend_end_to_end_xml_masking_languages_and_adaptive_coalescing(
        self,
    ) -> None:
        bt = chr(96)
        delivered: list[TranslationResult] = []
        screen_out: list[str] = []

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    translator_backend="deepl",
                    translator_url=self.server.v2_url,
                    api_key="pipeline-free-key:fx",
                    target_language="et",
                    buffer_min_chars=25,
                    buffer_max_chars=220,
                    max_concurrency=2,
                    adaptive_chunking=True,
                ),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res),
                output_writer=screen_out.append,
            )
            try:
                self.assertIsInstance(pipeline._get_config().translator, DeepLTranslator)

                # Hold Chunk 0 so Chunk 1 & Chunk 2 coalesce under adaptive Nagle pacing
                self.server.hold_first_request = True
                pipeline.start_stream("s-deepl", "st1")
                c0 = f"Check {bt}parse_xml(){bt} in C:\\Users\\dev\\a.py now. "
                c1 = "Second sentence waits in queue cleanly. "
                c2 = "Third sentence coalesces with second. "
                pipeline.push_delta(c0, session_id="s-deepl", stream_id="st1")
                self.assertTrue(self.server.first_request_entered.wait(timeout=2.0))
                pipeline.push_delta(c1, session_id="s-deepl", stream_id="st1")
                pipeline.push_delta(c2, session_id="s-deepl", stream_id="st1")
                self.server.release_first_request.set()
                self.assertTrue(
                    pipeline.end_stream("s-deepl", "st1", wait=True, timeout_s=3.0)
                )

                # Adaptive coalescing merges c1+c2 into a single DeepL call -> 2 requests total
                self.assertEqual(len(self.server.requests), 2)
                req0 = self.server.requests[0]
                self.assertEqual(
                    req0["headers"]["authorization"],
                    "DeepL-Auth-Key pipeline-free-key:fx",
                )
                self.assertEqual(req0["body"]["target_lang"], "ET")
                self.assertEqual(req0["body"]["tag_handling"], "xml")
                self.assertEqual(req0["body"]["ignore_tags"], ["keep"])
                self.assertNotIn("parse_xml()", req0["body"]["text"][0])
                self.assertNotIn("C:\\Users\\dev\\a.py", req0["body"]["text"][0])

                # Code and Windows path restored verbatim in delivered text
                self.assertEqual(delivered[0].text, f"[ET] {c0}")
                self.assertEqual(delivered[0].model, "deepl-free")
                self.assertIn(c1, delivered[1].text)
                self.assertIn(c2, delivered[1].text)
                self.assertIn("parse_xml()", "".join(screen_out))

                # Per-session language switches to Finnish ("fi") and Russian ("ru")
                self.server.reset()
                pipeline.set_session_language("s-fi", "fi")
                pipeline.push_delta(
                    "Checking Finnish reasoning translation.",
                    session_id="s-fi",
                    stream_id="st-fi",
                )
                self.assertTrue(pipeline.end_stream("s-fi", "st-fi", wait=True))
                self.assertEqual(self.server.requests[-1]["body"]["target_lang"], "FI")

                pipeline.set_session_language("s-ru", "ru")
                pipeline.push_delta(
                    "Checking Russian reasoning translation.",
                    session_id="s-ru",
                    stream_id="st-ru",
                )
                self.assertTrue(pipeline.end_stream("s-ru", "st-ru", wait=True))
                self.assertEqual(self.server.requests[-1]["body"]["target_lang"], "RU")

                # Skipped English chunk records model="deepl" (not openai/gpt-oss-120b)
                pipeline.set_session_language("s-en", "en")
                pipeline.push_delta(
                    "Direct English reasoning skipped by pipeline.",
                    session_id="s-en",
                    stream_id="st-en",
                )
                self.assertTrue(pipeline.end_stream("s-en", "st-en", wait=True))
                en_rows = store.get_last(1, session_id="s-en")
                self.assertEqual(len(en_rows), 1)
                self.assertTrue(en_rows[0].skipped)
                self.assertEqual(en_rows[0].model, "deepl")
            finally:
                self.server.release_first_request.set()
                pipeline.shutdown()

    def test_deepl_backend_update_settings_and_quota_456_circuit_breaker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    translator_backend="deepl",
                    translator_url=self.server.v2_url,
                    api_key="quota-key:fx",
                    target_language="ru",
                    buffer_min_chars=20,
                    buffer_max_chars=120,
                    max_concurrency=1,
                    adaptive_chunking=False,
                ),
                store=store,
            )
            try:
                tr_initial = pipeline._get_config().translator
                self.assertIsInstance(tr_initial, DeepLTranslator)

                # Non-transport setting change reuses DeepLTranslator and updates target_language
                pipeline.update_settings(target_language="fi")
                self.assertIs(pipeline._get_config().translator, tr_initial)
                self.assertEqual(tr_initial.config.target_language, "fi")

                # Switching backend to openai rebuilds translator as Translator
                pipeline.update_settings(translator_backend="openai")
                self.assertIsInstance(pipeline._get_config().translator, Translator)

                # Switch back to deepl and trigger HTTP 456 quota exceeded
                pipeline.update_settings(
                    translator_backend="deepl",
                    target_language="ru",
                )
                self.assertIsInstance(pipeline._get_config().translator, DeepLTranslator)

                self.server.status_code = 456
                self.server.error_body = b'{"message": "Quota exceeded"}'

                with self.assertLogs("thinking_to", level="WARNING") as logs:
                    pipeline.push_delta(
                        "First chunk triggers 456 quota limit. ",
                        session_id="s-quota",
                        stream_id="st1",
                    )
                    pipeline.push_delta(
                        "Second chunk short-circuits immediately. ",
                        session_id="s-quota",
                        stream_id="st1",
                    )
                    self.assertTrue(pipeline.end_stream("s-quota", "st1", wait=True))

                self.assertTrue(any("HTTP 456" in m for m in logs.output))
                self.assertEqual(len(self.server.requests), 1)
                stats = pipeline.get_stats()
                self.assertTrue(stats["circuit_open"])
                self.assertEqual(stats["fallback_chunks"], 2)
            finally:
                pipeline.shutdown()


class _MockOpenAIGeminiPipelineServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self._lock = threading.Lock()
        state = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with state._lock:
                    state.requests.append(
                        {"path": self.path, "headers": hdrs, "body": body}
                    )
                if "reasoning" in body:
                    err = json.dumps(
                        {"error": {"message": 'Unknown name "reasoning": Cannot find field.'}}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if body.get("reasoning_effort") == "none":
                    err = json.dumps(
                        {"error": {"message": "Invalid reasoning_effort 'none' for Gemini 3"}}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                user_text = body["messages"][1]["content"]
                if "<text>\n" in user_text and user_text.endswith("\n</text>"):
                    inner = user_text.rsplit("<text>\n", 1)[1][: -len("\n</text>")]
                else:
                    inner = user_text
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": f"[GEM-OAI] {inner}",
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        host, port = self._server.server_address
        self.openai_url = f"http://{host}:{port}/v1beta/openai"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestReasoningPipelineOpenAIGeminiCompat(unittest.TestCase):
    server: _MockOpenAIGeminiPipelineServer

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockOpenAIGeminiPipelineServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def setUp(self) -> None:
        self.server.reset()

    def test_gemini_flash_lite_via_openai_backend_pipeline_end_to_end(self) -> None:
        delivered: list[TranslationResult] = []
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    translator_backend="openai",
                    translator_url=self.server.openai_url,
                    translator_model="gemini-3.1-flash-lite",
                    api_key="AIzaPipelineKey",
                    target_language="ru",
                    buffer_min_chars=20,
                    buffer_max_chars=200,
                    max_concurrency=1,
                    adaptive_chunking=False,
                ),
                store=store,
                on_chunk_delivered=lambda _k, res: delivered.append(res),
            )
            try:
                tr_initial = pipeline._get_config().translator
                self.assertIsInstance(tr_initial, Translator)

                pipeline.start_stream("s-gem", "st1")
                pipeline.push_delta(
                    "Translating reasoning via Gemini Flash-Lite OpenAI-compat.",
                    session_id="s-gem",
                    stream_id="st1",
                )
                self.assertTrue(pipeline.end_stream("s-gem", "st1", wait=True))

                self.assertEqual(
                    self.server.requests[-1]["path"],
                    "/v1beta/openai/chat/completions",
                )
                self.assertEqual(
                    self.server.requests[-1]["headers"]["authorization"],
                    "Bearer AIzaPipelineKey",
                )
                self.assertEqual(
                    self.server.requests[-1]["body"]["model"],
                    "gemini-3.1-flash-lite",
                )
                self.assertEqual(
                    self.server.requests[-1]["body"]["reasoning_effort"],
                    "minimal",
                )
                self.assertEqual(len(delivered), 1)
                self.assertEqual(delivered[0].model, "gemini-3.1-flash-lite")
                self.assertTrue(delivered[0].text.startswith("[GEM-OAI] "))

                # Non-transport setting update reuses Translator
                pipeline.update_settings(target_language="uk")
                self.assertIs(pipeline._get_config().translator, tr_initial)
                self.assertEqual(tr_initial.config.target_language, "uk")

                # Changing translator_model rebuilds Translator with new model
                pipeline.update_settings(translator_model="gemini-2.5-flash-lite")
                tr_25 = pipeline._get_config().translator
                self.assertIsInstance(tr_25, Translator)
                self.assertIsNot(tr_25, tr_initial)
                self.assertEqual(tr_25.config.model, "gemini-2.5-flash-lite")

                # Switching backend between openai and deepl rebuilds cleanly
                pipeline.update_settings(translator_backend="deepl")
                self.assertIsInstance(pipeline._get_config().translator, DeepLTranslator)
                pipeline.update_settings(translator_backend="openai")
                self.assertIsInstance(pipeline._get_config().translator, Translator)
            finally:
                pipeline.shutdown()


if __name__ == "__main__":
    unittest.main()
