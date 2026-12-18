"""Unit tests for thinking_to.pipeline."""

from __future__ import annotations

import contextvars
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from thinking_to.pipeline import ReasoningPipeline
from thinking_to.settings import PluginSettings
from thinking_to.store import ThoughtStore
from thinking_to.translator import TranslationResult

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
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def translate(self, text: str, *, target_language: str = "ru") -> TranslationResult:
        with self._lock:
            self.calls.append((text, target_language))
        return self._handler(text, target_language)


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
        mode="observer",
        provider_base_url="http://127.0.0.1:9999/v1",
        translator_model="openai/gpt-oss-120b",
        buffer_min_chars=30,
        buffer_max_chars=120,
        flush_idle_ms=0,
        timeout_s=2.0,
        preserve_original_on_error=True,
        keep_history_count=50,
        write_live_log=False,
    )
    defaults.update(overrides)
    return PluginSettings(**defaults)


class TestReasoningPipelineObserver(unittest.TestCase):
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
                _make_settings(write_live_log=True, buffer_min_chars=30, buffer_max_chars=90),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _key, res: delivered.append(res.text),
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
                    pipeline.end_stream("sess-fifo", "s1", hermes_home_key="home-1")
                )

                self.assertEqual(len(delivered), 2)
                self.assertTrue(delivered[0].startswith("[RU-1]"))
                self.assertTrue(delivered[1].startswith("[RU-2]"))

                rows = store.get_last(10, session_id="sess-fifo")
                # get_last returns newest first
                self.assertEqual([r.translated_text for r in reversed(rows)], delivered)

                log_text = (Path(tmp) / "live.log").read_text(encoding="utf-8")
                self.assertLess(log_text.index("[RU-1]"), log_text.index("[RU-2]"))
            finally:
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
                # Interleave A -> B -> A and distinct hermes_home_key for same session id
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

                closed_a = pipeline.end_session("sess-A", hermes_home_key="home-1")
                self.assertEqual(closed_a, 1)
                # sess-B in home-1 and sess-A in home-2 must remain active
                self.assertEqual(pipeline.get_stats()["active_streams"], 2)

                pipeline.end_session("sess-B", hermes_home_key="home-1")
                pipeline.end_session("sess-A", hermes_home_key="home-2")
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

    def test_target_script_is_skipped_without_calling_translator(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(text="SHOULD NOT RUN", original_text=text)
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=25, buffer_max_chars=200),
                translator=translator,
                store=store,
            )
            try:
                russian_text = "Давайте проверим файл `chunker.py` и убедимся в работе. "
                pipeline.push_delta(russian_text, session_id="s-ru", stream_id="1")
                pipeline.end_stream("s-ru", "1")

                self.assertEqual(translator.calls, [])
                stats = pipeline.get_stats()
                self.assertEqual(stats["skipped_chunks"], 1)
                self.assertEqual(stats["translated_chunks"], 0)

                rows = store.get_last(5, session_id="s-ru")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].translated_text, russian_text)
                self.assertFalse(rows[0].fallback)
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
                _make_settings(buffer_min_chars=30, buffer_max_chars=200),
                translator=_StubTranslator(flaky),
                store=store,
            )
            try:
                p1 = "First English sentence that fails with exception. "
                p2 = "Second English sentence returning fallback result. "
                pipeline.push_delta(p1, session_id="s-err", stream_id="1")
                pipeline.push_delta(p2, session_id="s-err", stream_id="1")
                pipeline.end_stream("s-err", "1")

                stats = pipeline.get_stats()
                self.assertEqual(stats["fallback_chunks"], 2)
                self.assertEqual(stats["error_count"], 2)
                self.assertEqual(stats["translated_chunks"], 0)

                rows = store.get_last(5, session_id="s-err")
                self.assertEqual([r.translated_text for r in reversed(rows)], [p1, p2])
                self.assertTrue(all(r.fallback for r in rows))
            finally:
                pipeline.shutdown()

    def test_idle_flush_and_ttl_eviction(self) -> None:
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
                pipeline.push_delta(
                    "Partial reasoning text without punctuation",
                    session_id="s-idle",
                    stream_id="1",
                )
                self.assertEqual(pipeline.flush_idle_streams(now_ms=1300.0), 0)
                clock.advance(600.0)
                self.assertEqual(pipeline.flush_idle_streams(), 1)

                worker_gate.set()
                self.assertTrue(delivered.wait(timeout=1.0))

                # Advance beyond TTL (2000ms) -> stream should be evicted automatically
                clock.advance(2500.0)
                evicted = pipeline.evict_expired()
                self.assertEqual(evicted, 1)
                self.assertEqual(pipeline.get_stats()["active_streams"], 0)
            finally:
                worker_gate.set()
                pipeline.shutdown()

    def test_worker_auto_idle_flush_delivers_tail(self) -> None:
        delivered = threading.Event()

        def handle(text: str, lang: str) -> TranslationResult:
            delivered.set()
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
            )
            try:
                pipeline.push_delta(
                    "Short English reasoning fragment waiting on idle timer",
                    session_id="s-auto-idle",
                    stream_id="1",
                )
                self.assertTrue(delivered.wait(timeout=1.5))
                rows = store.get_last(5, session_id="s-auto-idle")
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0].translated_text.startswith("RU:"))
            finally:
                pipeline.shutdown()

    def test_pipeline_uses_llm_client_when_base_url_empty(self) -> None:
        calls: list[dict[str, object]] = []

        class _FakeLlm:
            def complete(self, messages, **kwargs):
                calls.append({"messages": messages, **kwargs})
                return types.SimpleNamespace(
                    text=f"[RU] {messages[1]['content']}",
                    model="openai/gpt-oss-120b",
                )

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(provider_base_url="", buffer_min_chars=20, buffer_max_chars=200),
                llm_client=_FakeLlm(),
                store=store,
            )
            try:
                pipeline.push_delta(
                    "Checking ctx.llm routing inside ReasoningPipeline.",
                    session_id="s-llm",
                    stream_id="1",
                )
                pipeline.end_stream("s-llm", "1")

                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["task"], "thinking_to")
                self.assertNotIn("model", calls[0])
                self.assertNotIn("provider", calls[0])
                rows = store.get_last(5, session_id="s-llm")
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0].translated_text.startswith("[RU] "))
            finally:
                pipeline.shutdown()


class TestReasoningPipelineTransformMode(unittest.TestCase):
    def test_transform_delta_buffers_emits_and_flushes(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=10.0,
                target_language=lang,
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=30, buffer_max_chars=120),
                translator=translator,
                store=store,
            )
            try:
                # Below min_chars -> buffers and returns ""
                self.assertEqual(
                    pipeline.transform_delta(
                        "Checking files. ",
                        session_id="ui-1",
                        stream_id="st",
                        phase="delta",
                    ),
                    "",
                )
                # Crosses min_chars with boundary -> emits translated chunk
                out1 = pipeline.transform_delta(
                    "Now verifying chunker behavior. Tail",
                    session_id="ui-1",
                    stream_id="st",
                    phase="delta",
                )
                self.assertEqual(
                    out1,
                    "[ru] Checking files. Now verifying chunker behavior. ",
                )
                # Flush remaining "Tail" (<12 letters -> skipped at 0ms)
                out2 = pipeline.transform_delta(
                    "",
                    session_id="ui-1",
                    stream_id="st",
                    phase="flush",
                )
                self.assertEqual(out2, "Tail")
                self.assertEqual(pipeline.get_stats()["active_streams"], 0)
            finally:
                pipeline.shutdown()

    def test_transform_flush_times_out_fail_open(self) -> None:
        release = threading.Event()

        def slow_translate(text: str, lang: str) -> TranslationResult:
            release.wait(timeout=1.0)
            return TranslationResult(text="LATE", original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    buffer_min_chars=100,
                    buffer_max_chars=300,
                    timeout_s=0.05,
                    preserve_original_on_error=True,
                ),
                translator=_StubTranslator(slow_translate),
                store=store,
            )
            try:
                pipeline.transform_delta(
                    "Some English thought exceeding twelve letters.",
                    session_id="ui-timeout",
                    phase="delta",
                )
                flushed = pipeline.transform_delta(
                    "",
                    session_id="ui-timeout",
                    phase="flush",
                    timeout_s=0.05,
                )
                self.assertEqual(
                    flushed, "Some English thought exceeding twelve letters."
                )
                stats = pipeline.get_stats()
                self.assertGreaterEqual(stats["fallback_chunks"], 1)
                self.assertGreaterEqual(stats["error_count"], 1)
            finally:
                release.set()
                pipeline.shutdown()

    def test_transform_disabled_passes_through_untouched(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(text="UNUSED", original_text=text)
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(enabled=False),
                translator=translator,
                store=store,
            )
            try:
                self.assertEqual(
                    pipeline.transform_delta("raw delta ", session_id="s-off"),
                    "raw delta ",
                )
                self.assertEqual(translator.calls, [])
            finally:
                pipeline.shutdown()

    def test_update_settings_updates_runtime_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp, write_live_log=False)
            pipeline = ReasoningPipeline(
                _make_settings(
                    target_language="ru",
                    write_live_log=False,
                    buffer_min_chars=25,
                ),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(
                        text=f"{lang}:{text}",
                        original_text=text,
                        latency_ms=4.0,
                        target_language=lang,
                    )
                ),
                store=store,
            )
            try:
                pipeline.update_settings(target_language="uk", write_live_log=True)
                out = pipeline.transform_delta(
                    "Inspecting configuration parameters carefully.",
                    session_id="s-upd",
                    phase="flush",
                )
                self.assertTrue(out.startswith("uk:"))
                self.assertTrue((Path(tmp) / "live.log").exists())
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
                pipeline.end_stream("ctx-1", "1")
                self.assertEqual(seen_values, ["profile-alpha"])
            finally:
                _PROFILE_VAR.reset(token)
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
                    pipeline.end_stream("ctx-hermes", "1")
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


if __name__ == "__main__":
    unittest.main()
