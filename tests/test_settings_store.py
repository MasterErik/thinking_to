"""Unit tests for thinking_to.settings and thinking_to.store."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from thinking_to.settings import (
    DEFAULT_MODE,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_TIMEOUT_S,
    DEFAULT_TRANSLATOR_MODEL,
    PluginSettings,
    load_settings,
    validate_language_code,
    validate_translator_url,
)
from thinking_to.store import (
    DEFAULT_LIVE_LOG_MAX_BYTES,
    LIVE_LOG_BACKUP_FILENAME,
    LIVE_LOG_FILENAME,
    ThoughtRecord,
    ThoughtStore,
)


class _FakeCtx:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        self.get_config_keys: list[str] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        self.get_config_keys.append(key)
        return self._config.get(key, default)


class TestPluginSettings(unittest.TestCase):
    def test_defaults_and_missing_translator_url_validation(self) -> None:
        ctx = _FakeCtx({})
        settings = load_settings(ctx, hermes_config={})
        self.assertIsInstance(settings, PluginSettings)
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.target_language, "ru")
        self.assertEqual(settings.mode, "observer")
        self.assertEqual(DEFAULT_MODE, "observer")
        self.assertEqual(settings.translator_url, "")
        self.assertFalse(hasattr(settings, "provider_base_url"))
        self.assertFalse(hasattr(settings, "skip_if_target_script_ratio"))
        self.assertEqual(settings.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(DEFAULT_TRANSLATOR_MODEL, "openai/gpt-oss-120b")
        self.assertNotIn("model", ctx.get_config_keys)
        self.assertIn("translator_model", ctx.get_config_keys)
        self.assertIn("translator_url", ctx.get_config_keys)
        self.assertEqual(settings.api_key_env, "")
        self.assertEqual(settings.buffer_min_chars, 120)
        self.assertEqual(settings.buffer_max_chars, 450)
        self.assertEqual(settings.flush_idle_ms, 700)
        self.assertEqual(settings.timeout_s, 6.0)
        self.assertEqual(DEFAULT_TIMEOUT_S, 6.0)
        self.assertTrue(settings.preserve_original_on_error)
        self.assertEqual(settings.keep_history_count, 50)
        self.assertFalse(settings.write_live_log)
        self.assertEqual(settings.reasoning_effort, "none")
        self.assertEqual(DEFAULT_REASONING_EFFORT, "none")
        self.assertEqual(settings.api_key, "")

        # Required translator_url validation helpers
        self.assertFalse(settings.is_configured)
        self.assertEqual(settings.missing_required_settings(), ("translator_url",))
        self.assertIn("translator_url", settings.missing_config_message())

    def test_ctx_get_config_overrides(self) -> None:
        ctx = _FakeCtx(
            {
                "enabled": False,
                "target_language": "uk",
                "mode": "observer",
                "translator_url": "https://openrouter.ai/api/v1",
                "translator_model": "deepseek/deepseek-chat",
                "api_key_env": "OPENROUTER_API_KEY",
                "buffer_min_chars": 80,
                "buffer_max_chars": 300,
                "flush_idle_ms": 500,
                "timeout_s": 4.2,
                "preserve_original_on_error": False,
                "keep_history_count": 25,
                "write_live_log": True,
                "reasoning_effort": "low",
            }
        )
        secrets = {"OPENROUTER_API_KEY": "sk-secret-from-scope"}
        settings = load_settings(
            ctx,
            hermes_config={},
            secret_getter=lambda name, default=None: secrets.get(name, default),
        )

        self.assertNotIn("model", ctx.get_config_keys)
        self.assertTrue(settings.is_configured)
        self.assertEqual(settings.missing_required_settings(), ())
        self.assertEqual(settings.missing_config_message(), "")
        self.assertFalse(settings.enabled)
        self.assertEqual(settings.target_language, "uk")
        self.assertEqual(settings.mode, "observer")
        self.assertEqual(settings.translator_url, "https://openrouter.ai/api/v1")
        self.assertEqual(settings.translator_model, "deepseek/deepseek-chat")
        self.assertEqual(settings.api_key_env, "OPENROUTER_API_KEY")
        self.assertEqual(settings.api_key, "sk-secret-from-scope")
        self.assertNotIn("sk-secret-from-scope", repr(settings))
        self.assertEqual(settings.buffer_min_chars, 80)
        self.assertEqual(settings.buffer_max_chars, 300)
        self.assertEqual(settings.flush_idle_ms, 500)
        self.assertEqual(settings.timeout_s, 4.2)
        self.assertFalse(settings.preserve_original_on_error)
        self.assertEqual(settings.keep_history_count, 25)
        self.assertTrue(settings.write_live_log)
        self.assertEqual(settings.reasoning_effort, "low")

    def test_no_auxiliary_fallback_and_no_plaintext_api_key(self) -> None:
        hermes_cfg = {
            "auxiliary": {
                "approval": {
                    "provider": "custom",
                    "model": "aux-fast-model",
                    "base_url": "http://127.0.0.1:8080/v1",
                    "api_key_env": "AUX_KEY_ENV",
                    "api_key": "plaintext-leak",
                    "timeout": 9.5,
                    "reasoning_effort": "minimal",
                }
            }
        }
        settings = load_settings(
            _FakeCtx({}),
            hermes_config=hermes_cfg,
            secret_getter=lambda name, default=None: "aux-secret" if name == "AUX_KEY_ENV" else default,
        )
        self.assertEqual(settings.translator_url, "")
        self.assertEqual(settings.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(settings.api_key_env, "")
        self.assertEqual(settings.api_key, "")
        self.assertEqual(settings.timeout_s, 6.0)
        self.assertEqual(settings.reasoning_effort, "none")

    def test_never_reads_os_environ_for_secrets(self) -> None:
        ctx = _FakeCtx({"api_key_env": "THINKING_TO_TEST_SECRET"})
        with patch.dict(os.environ, {"THINKING_TO_TEST_SECRET": "leaked-env-value"}):
            settings = load_settings(
                ctx,
                hermes_config={},
                secret_getter=lambda _name, default=None: default,
            )
        self.assertEqual(settings.api_key, "")

    def test_url_and_language_validation(self) -> None:
        self.assertIsNotNone(validate_translator_url(""))
        self.assertIsNotNone(validate_translator_url("ftp://example.com"))
        self.assertIsNone(validate_translator_url("https://api.example.com/v1"))
        self.assertIsNotNone(validate_language_code(""))
        self.assertIsNotNone(validate_language_code("invalid language!"))
        self.assertIsNone(validate_language_code("ru"))
        self.assertIsNone(validate_language_code("pt-BR"))

    def test_invalid_mode_and_buffer_bounds_are_normalized(self) -> None:
        for bad_mode in ("invalid_mode", "auto", "display_transform"):
            ctx = _FakeCtx(
                {
                    "mode": bad_mode,
                    "buffer_min_chars": 200,
                    "buffer_max_chars": 100,
                }
            )
            settings = load_settings(ctx, hermes_config={})
            self.assertEqual(settings.mode, "observer")
            self.assertEqual(settings.buffer_min_chars, 200)
            self.assertEqual(settings.buffer_max_chars, 200)


class TestThoughtStore(unittest.TestCase):
    def test_record_get_last_skipped_home_filter_and_pruning(self) -> None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            store = ThoughtStore(
                keep_history_count=3,
                db_conn=conn,
                home_key_provider=lambda: "profile-a",
            )
            for idx in range(5):
                rec = store.record_thought(
                    f"Мысль #{idx}",
                    session_id="sess-1" if idx % 2 == 0 else "sess-2",
                    stream_id=f"stream-{idx}",
                    hermes_home_key="profile-a" if idx < 4 else "profile-b",
                    target_language="ru",
                    model="openai/gpt-oss-120b",
                    original_len=20 + idx,
                    fallback=(idx == 4),
                    skipped=(idx == 3),
                    latency_ms=12.5 + idx,
                    created_at=1000.0 + idx,
                )
                self.assertIsInstance(rec, ThoughtRecord)

            last_all = store.get_last(limit=10)
            self.assertEqual([r.translated_text for r in last_all], ["Мысль #4", "Мысль #3", "Мысль #2"])
            self.assertTrue(last_all[0].fallback)
            self.assertFalse(last_all[0].skipped)
            self.assertTrue(last_all[1].skipped)
            self.assertFalse(last_all[2].skipped)
            self.assertEqual(last_all[0].original_len, 24)
            self.assertEqual(last_all[0].model, "openai/gpt-oss-120b")

            sess1 = store.get_last(limit=5, session_id="sess-1")
            self.assertEqual([r.translated_text for r in sess1], ["Мысль #4", "Мысль #2"])

            # Filter by explicit hermes_home_key
            home_a = store.get_last(limit=5, hermes_home_key="profile-a")
            self.assertEqual([r.translated_text for r in home_a], ["Мысль #3", "Мысль #2"])

            self.assertEqual(store.get_last(limit=0), [])
            store.record_thought("Ephemeral", keep_history_count=0)
            self.assertEqual(store.get_last(limit=5), [])
        finally:
            conn.close()

    def test_legacy_table_migration_adds_skipped_column(self) -> None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            conn.execute(
                """
                CREATE TABLE thoughts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    hermes_home_key TEXT NOT NULL,
                    target_language TEXT NOT NULL,
                    model TEXT NOT NULL,
                    original_len INTEGER NOT NULL,
                    translated_text TEXT NOT NULL,
                    fallback INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO thoughts (
                    session_id, stream_id, hermes_home_key, target_language,
                    model, original_len, translated_text, fallback, latency_ms, created_at
                ) VALUES ('old-sess', 'st0', 'default', 'ru', 'm', 5, 'hello', 0, 1.0, 100.0)
                """
            )
            conn.commit()

            store = ThoughtStore(db_conn=conn)
            rows = store.get_last(5)
            self.assertEqual(len(rows), 1)
            self.assertFalse(rows[0].skipped)

            store.record_thought("new-skipped", session_id="s-new", skipped=True)
            rows_after = store.get_last(5)
            self.assertTrue(rows_after[0].skipped)
            self.assertFalse(rows_after[1].skipped)
        finally:
            conn.close()

    def test_sqlite_file_live_log_home_key_and_rotation(self) -> None:
        self.assertEqual(DEFAULT_LIVE_LOG_MAX_BYTES, 5 * 1024 * 1024)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store_disabled = ThoughtStore(write_live_log=False, data_dir=tmp_path)
            self.assertIsNone(
                store_disabled.append_live_log("Skipped", session_id="s1", stream_id="st1")
            )
            self.assertFalse((tmp_path / LIVE_LOG_FILENAME).exists())

            store = ThoughtStore(
                keep_history_count=10,
                write_live_log=True,
                live_log_max_bytes=160,
                data_dir=tmp_path,
                home_key_provider=lambda: "home-key-1",
            )
            try:
                store.record_thought(
                    "Проверяем `settings.py`.",
                    session_id="sess-abc",
                    stream_id="stream-1",
                    model="openai/gpt-oss-120b",
                )
                log_path = store.append_live_log(
                    "Первая длинная запись для проверки ротации live.log.",
                    session_id="sess-abc",
                    stream_id="stream-1",
                    hermes_home_key="home-explicit",
                    target_language="ru",
                    skipped=True,
                )
                self.assertIsNotNone(log_path)
                assert log_path is not None
                self.assertEqual(log_path, tmp_path / LIVE_LOG_FILENAME)
                content = log_path.read_text(encoding="utf-8")
                self.assertIn("home=home-explicit", content)
                self.assertIn("session=sess-abc", content)
                self.assertIn("stream=stream-1", content)
                self.assertIn("lang=ru", content)
                self.assertIn("skipped=true", content)
                self.assertTrue((tmp_path / "data.db").exists())

                # Second entry pushes over 160 bytes -> rotates first entry to live.log.1
                store.append_live_log(
                    "Вторая длинная запись запускает ротацию файла.",
                    session_id="sess-abc",
                    stream_id="stream-2",
                    target_language="ru",
                )
                backup_path = tmp_path / LIVE_LOG_BACKUP_FILENAME
                self.assertTrue(backup_path.exists())
                self.assertIn("stream=stream-1", backup_path.read_text(encoding="utf-8"))
                self.assertIn("stream=stream-2", log_path.read_text(encoding="utf-8"))

                # Rotation disabled when live_log_max_bytes=0
                store.append_live_log(
                    "Третья запись без ротации.",
                    session_id="sess-abc",
                    stream_id="stream-3",
                    live_log_max_bytes=0,
                )
                self.assertIn("stream=stream-3", log_path.read_text(encoding="utf-8"))
                self.assertIn("stream=stream-1", backup_path.read_text(encoding="utf-8"))

                store_reopened = ThoughtStore(data_dir=tmp_path)
                try:
                    rows = store_reopened.get_last(limit=5)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0].translated_text, "Проверяем `settings.py`.")
                finally:
                    store_reopened.close()
            finally:
                store.close()

    def test_close_does_not_close_external_or_plugin_db_connections(self) -> None:
        ext_conn = sqlite3.connect(":memory:", check_same_thread=False)
        plugin_conn = sqlite3.connect(":memory:", check_same_thread=False)
        try:
            ext_store = ThoughtStore(db_conn=ext_conn)
            ext_store.record_thought("external row")
            ext_store.close()
            # Must still be usable after store.close()
            self.assertEqual(ext_conn.execute("SELECT COUNT(*) FROM thoughts").fetchone()[0], 1)

            with patch("thinking_to.store._default_plugin_db", return_value=plugin_conn):
                plugin_store = ThoughtStore()
                plugin_store.record_thought("plugin_db row")
                plugin_store.close()
            # plugin_db() shared connection must NOT be closed
            self.assertEqual(plugin_conn.execute("SELECT COUNT(*) FROM thoughts").fetchone()[0], 1)
        finally:
            ext_conn.close()
            plugin_conn.close()

    def test_profile_key_isolation_with_db_factory(self) -> None:
        conns_opened: list[sqlite3.Connection] = []
        current_key = {"value": "profile-1"}

        def factory() -> sqlite3.Connection:
            c = sqlite3.connect(":memory:", check_same_thread=False)
            conns_opened.append(c)
            return c

        store = ThoughtStore(
            db_factory=factory,
            home_key_provider=lambda: current_key["value"],
        )
        try:
            store.record_thought("Profile 1 thought", session_id="s1")
            current_key["value"] = "profile-2"
            store.record_thought("Profile 2 thought", session_id="s1")

            self.assertEqual(len(conns_opened), 2)
            p2 = store.get_last(limit=5)
            self.assertEqual([r.translated_text for r in p2], ["Profile 2 thought"])

            current_key["value"] = "profile-1"
            p1 = store.get_last(limit=5)
            self.assertEqual([r.translated_text for r in p1], ["Profile 1 thought"])
        finally:
            store.close()

    def test_concurrent_writes_and_live_log_are_thread_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = ThoughtStore(
                keep_history_count=50,
                write_live_log=True,
                data_dir=tmp_path,
            )
            errors: list[BaseException] = []

            def worker(idx: int) -> None:
                try:
                    for j in range(5):
                        msg = f"Thread-{idx} chunk-{j}"
                        store.record_thought(msg, session_id=f"s-{idx}", stream_id=f"st-{j}")
                        store.append_live_log(msg, session_id=f"s-{idx}", stream_id=f"st-{j}")
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

            try:
                self.assertEqual(errors, [])
                self.assertEqual(len(store.get_last(limit=50)), 30)
                lines = (tmp_path / LIVE_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 30)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
