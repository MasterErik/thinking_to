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
)
from thinking_to.store import ThoughtRecord, ThoughtStore


class _FakeCtx:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        self.get_config_keys: list[str] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        self.get_config_keys.append(key)
        return self._config.get(key, default)


class TestPluginSettings(unittest.TestCase):
    def test_defaults_include_gpt_oss_120b(self) -> None:
        ctx = _FakeCtx({})
        settings = load_settings(ctx, hermes_config={})
        self.assertIsInstance(settings, PluginSettings)
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.target_language, "ru")
        self.assertEqual(settings.mode, "observer")
        self.assertEqual(DEFAULT_MODE, "observer")
        self.assertEqual(settings.provider_base_url, "")
        self.assertEqual(settings.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(DEFAULT_TRANSLATOR_MODEL, "openai/gpt-oss-120b")
        self.assertNotIn("model", ctx.get_config_keys)
        self.assertIn("translator_model", ctx.get_config_keys)
        self.assertEqual(settings.api_key_env, "")
        self.assertEqual(settings.skip_if_target_script_ratio, 0.35)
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

    def test_ctx_get_config_overrides(self) -> None:
        ctx = _FakeCtx(
            {
                "enabled": False,
                "target_language": "uk",
                "mode": "observer",
                "provider_base_url": "https://openrouter.ai/api/v1",
                "translator_model": "deepseek/deepseek-chat",
                "api_key_env": "OPENROUTER_API_KEY",
                "skip_if_target_script_ratio": 0.45,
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
        self.assertFalse(settings.enabled)
        self.assertEqual(settings.target_language, "uk")
        self.assertEqual(settings.mode, "observer")
        self.assertEqual(settings.provider_base_url, "https://openrouter.ai/api/v1")
        self.assertEqual(settings.translator_model, "deepseek/deepseek-chat")
        self.assertEqual(settings.api_key_env, "OPENROUTER_API_KEY")
        self.assertEqual(settings.api_key, "sk-secret-from-scope")
        self.assertNotIn("sk-secret-from-scope", repr(settings))
        self.assertEqual(settings.skip_if_target_script_ratio, 0.45)
        self.assertEqual(settings.buffer_min_chars, 80)
        self.assertEqual(settings.buffer_max_chars, 300)
        self.assertEqual(settings.flush_idle_ms, 500)
        self.assertEqual(settings.timeout_s, 4.2)
        self.assertFalse(settings.preserve_original_on_error)
        self.assertEqual(settings.keep_history_count, 25)
        self.assertTrue(settings.write_live_log)
        self.assertEqual(settings.reasoning_effort, "low")

    def test_unconfigured_hermes_auxiliary_defaults_do_not_clobber_plugin_defaults(self) -> None:
        # Mirrors Hermes DEFAULT_CONFIG["auxiliary"] where model/base_url are empty
        hermes_cfg = {
            "auxiliary": {
                "openrouter_model": "",
                "approval": {
                    "provider": "auto",
                    "model": "",
                    "base_url": "",
                    "api_key": "",
                    "timeout": 30,
                    "reasoning_effort": "",
                },
                "compression": {
                    "provider": "auto",
                    "model": "",
                    "base_url": "",
                    "api_key": "",
                    "timeout": 120,
                    "reasoning_effort": "",
                },
            }
        }
        settings = load_settings(_FakeCtx({}), hermes_config=hermes_cfg)
        self.assertEqual(settings.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(settings.provider_base_url, "")
        self.assertEqual(settings.timeout_s, 6.0)
        self.assertEqual(settings.reasoning_effort, "none")

    def test_auxiliary_fallback_only_fills_empty_fields(self) -> None:
        hermes_cfg = {
            "auxiliary": {
                "approval": {
                    "provider": "custom",
                    "model": "aux-fast-model",
                    "base_url": "http://127.0.0.1:8080/v1",
                    "api_key_env": "AUX_KEY_ENV",
                    "timeout": 9.5,
                    "reasoning_effort": "minimal",
                }
            }
        }
        # Plugin leaves provider_base_url, translator_model, api_key_env, timeout_s, reasoning_effort empty
        ctx_empty = _FakeCtx({})
        settings_fallback = load_settings(
            ctx_empty,
            hermes_config=hermes_cfg,
            secret_getter=lambda name, default=None: "aux-secret" if name == "AUX_KEY_ENV" else default,
        )
        self.assertEqual(settings_fallback.provider_base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(settings_fallback.translator_model, "aux-fast-model")
        self.assertEqual(settings_fallback.api_key_env, "AUX_KEY_ENV")
        self.assertEqual(settings_fallback.api_key, "aux-secret")
        self.assertEqual(settings_fallback.timeout_s, 9.5)
        self.assertEqual(settings_fallback.reasoning_effort, "minimal")

        # Plugin overrides translator_model and timeout_s, inherits provider_base_url from auxiliary
        ctx_partial = _FakeCtx(
            {
                "translator_model": "openai/gpt-oss-120b",
                "timeout_s": 5.0,
                "reasoning_effort": "none",
            }
        )
        settings_partial = load_settings(ctx_partial, hermes_config=hermes_cfg)
        self.assertNotIn("model", ctx_partial.get_config_keys)
        self.assertEqual(settings_partial.provider_base_url, "http://127.0.0.1:8080/v1")
        self.assertEqual(settings_partial.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(settings_partial.timeout_s, 5.0)
        self.assertEqual(settings_partial.reasoning_effort, "none")

    def test_never_reads_os_environ_for_secrets(self) -> None:
        ctx = _FakeCtx({"api_key_env": "THINKING_TO_TEST_SECRET"})
        with patch.dict(os.environ, {"THINKING_TO_TEST_SECRET": "leaked-env-value"}):
            # When secret_scope returns None, os.environ must NOT be consulted
            settings = load_settings(
                ctx,
                hermes_config={},
                secret_getter=lambda _name, default=None: default,
            )
        self.assertEqual(settings.api_key, "")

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
    def test_record_get_last_and_pruning(self) -> None:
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
                    target_language="ru",
                    model="openai/gpt-oss-120b",
                    original_len=20 + idx,
                    fallback=(idx == 4),
                    latency_ms=12.5 + idx,
                    created_at=1000.0 + idx,
                )
                self.assertIsInstance(rec, ThoughtRecord)
                self.assertEqual(rec.hermes_home_key, "profile-a")

            # Only latest 3 rows (idx 4, 3, 2) should remain after pruning
            last_all = store.get_last(limit=10)
            self.assertEqual([r.translated_text for r in last_all], ["Мысль #4", "Мысль #3", "Мысль #2"])
            self.assertTrue(last_all[0].fallback)
            self.assertFalse(last_all[1].fallback)
            self.assertEqual(last_all[0].original_len, 24)
            self.assertEqual(last_all[0].model, "openai/gpt-oss-120b")

            # Filter by session_id
            sess1 = store.get_last(limit=5, session_id="sess-1")
            self.assertEqual([r.translated_text for r in sess1], ["Мысль #4", "Мысль #2"])

            # Limit=0 returns empty
            self.assertEqual(store.get_last(limit=0), [])

            # Keep 0 clears rows
            store.record_thought("Ephemeral", keep_history_count=0)
            self.assertEqual(store.get_last(limit=5), [])
        finally:
            conn.close()

    def test_sqlite_file_and_live_log_in_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store_disabled = ThoughtStore(write_live_log=False, data_dir=tmp_path)
            self.assertIsNone(
                store_disabled.append_live_log("Skipped", session_id="s1", stream_id="st1")
            )
            self.assertFalse((tmp_path / "live.log").exists())

            store = ThoughtStore(
                keep_history_count=10,
                write_live_log=True,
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
                    "Проверяем `settings.py`.",
                    session_id="sess-abc",
                    stream_id="stream-1",
                    target_language="ru",
                )
                self.assertIsNotNone(log_path)
                assert log_path is not None
                self.assertEqual(log_path, tmp_path / "live.log")
                content = log_path.read_text(encoding="utf-8")
                self.assertIn("session=sess-abc", content)
                self.assertIn("stream=stream-1", content)
                self.assertIn("lang=ru", content)
                self.assertIn("Проверяем `settings.py`.", content)
                self.assertTrue((tmp_path / "data.db").exists())

                # Re-open from disk to confirm persistence
                store_reopened = ThoughtStore(data_dir=tmp_path)
                try:
                    rows = store_reopened.get_last(limit=5)
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0].translated_text, "Проверяем `settings.py`.")
                finally:
                    store_reopened.close()
            finally:
                store.close()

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
                lines = (tmp_path / "live.log").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 30)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
