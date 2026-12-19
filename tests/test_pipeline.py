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
        self.closed = False
        self._lock = threading.Lock()

    def translate(self, text: str, *, target_language: str = "ru") -> TranslationResult:
        with self._lock:
            self.calls.append((text, target_language))
        return self._handler(text, target_language)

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
        mode="observer",
        translator_url="http://127.0.0.1:9999/v1",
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
    def test_transform_delta_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(),
                translator=_StubTranslator(
                    lambda text, lang: TranslationResult(text=text, original_text=text)
                ),
                store=store,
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

    def test_skips_only_blank_and_english_target(self) -> None:
        translator = _StubTranslator(
            lambda text, lang: TranslationResult(
                text=f"[{lang}] {text}",
                original_text=text,
                latency_ms=3.0,
                target_language=lang,
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(target_language="ru", buffer_min_chars=25, buffer_max_chars=200),
                translator=translator,
                store=store,
            )
            try:
                # Non-English target: even Cyrillic text is sent to translator (no lang_detect)
                russian_text = "Давайте проверим файл `chunker.py` и убедимся в работе. "
                pipeline.push_delta(russian_text, session_id="s-ru", stream_id="1")
                pipeline.end_stream("s-ru", "1", wait=True)
                self.assertEqual(len(translator.calls), 1)
                ru_rows = store.get_last(5, session_id="s-ru")
                self.assertEqual(len(ru_rows), 1)
                self.assertFalse(ru_rows[0].skipped)

                # Blank text is skipped with zero LLM call
                pipeline.push_delta("   \n\t  ", session_id="s-blank", stream_id="1")
                pipeline.end_stream("s-blank", "1", wait=True)
                self.assertEqual(len(translator.calls), 1)
                blank_rows = store.get_last(5, session_id="s-blank")
                self.assertEqual(len(blank_rows), 1)
                self.assertTrue(blank_rows[0].skipped)

                # English target ("en" or "en-US") skips translation with zero LLM call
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

    def test_start_stream_collision_flushes_previous_tail(self) -> None:
        delivered: list[str] = []

        def handle(text: str, lang: str) -> TranslationResult:
            return TranslationResult(text="RU:" + text, original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(buffer_min_chars=100, buffer_max_chars=300, flush_idle_ms=0),
                translator=_StubTranslator(handle),
                store=store,
                on_chunk_delivered=lambda _key, res: delivered.append(res.text),
            )
            try:
                pipeline.start_stream("s-coll", "default")
                pipeline.push_delta("tail one", session_id="s-coll", stream_id="default")
                # Collide on same key -> must flush "tail one" instead of dropping it
                pipeline.start_stream("s-coll", "default")
                pipeline.push_delta("tail two", session_id="s-coll", stream_id="default")
                pipeline.end_stream("s-coll", "default", wait=True)

                # Wait briefly for the flushed collision worker if still finishing
                deadline = time.monotonic() + 1.0
                while len(delivered) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)

                self.assertEqual(set(delivered), {"RU:tail one", "RU:tail two"})
            finally:
                pipeline.shutdown()

    def test_worker_self_terminates_after_idle_flush_and_restarts_cleanly(self) -> None:
        delivered: list[str] = []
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
                # Worker must exit cleanly after idle flush drains queue
                spawned_threads[0].join(timeout=1.0)
                self.assertFalse(spawned_threads[0].is_alive())

                # Future delta on the same stream restarts a worker cleanly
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
                pipeline.end_stream("s-err", "1", wait=True)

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

                clock.advance(2500.0)
                evicted = pipeline.evict_expired()
                self.assertEqual(evicted, 1)
                self.assertEqual(pipeline.get_stats()["active_streams"], 0)
            finally:
                worker_gate.set()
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

    def test_pipeline_uses_llm_client_when_translator_url_empty(self) -> None:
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
                _make_settings(translator_url="", buffer_min_chars=20, buffer_max_chars=200),
                llm_client=_FakeLlm(),
                store=store,
            )
            try:
                pipeline.push_delta(
                    "Checking ctx.llm routing inside ReasoningPipeline.",
                    session_id="s-llm",
                    stream_id="1",
                )
                pipeline.end_stream("s-llm", "1", wait=True)

                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["task"], "thinking_to")
                self.assertNotIn("model", calls[0])
                self.assertNotIn("provider", calls[0])
                rows = store.get_last(5, session_id="s-llm")
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0].translated_text.startswith("[RU] "))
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
            return TranslationResult(text=f"[{lang}] {text}", original_text=text, target_language=lang)

        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(target_language="ru", buffer_min_chars=10, buffer_max_chars=200),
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

    def test_update_settings_reuses_translator_when_only_language_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = _make_store(tmp)
            pipeline = ReasoningPipeline(
                _make_settings(
                    translator_url="https://example.invalid/v1",
                    target_language="ru",
                ),
                store=store,
            )
            try:
                initial_translator = pipeline._get_config().translator
                pipeline.update_settings(target_language="uk")
                self.assertIs(pipeline._get_config().translator, initial_translator)
                self.assertEqual(pipeline._retired_translators, [])

                pipeline.update_settings(translator_model="other-model")
                self.assertIsNot(pipeline._get_config().translator, initial_translator)
                self.assertEqual(pipeline._retired_translators, [initial_translator])
            finally:
                pipeline.shutdown()


if __name__ == "__main__":
    unittest.main()
