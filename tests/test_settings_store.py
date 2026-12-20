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

import thinking_to
from thinking_to.chunker import DEFAULT_BUFFER_MAX_CHARS as CHUNKER_DEFAULT_BUFFER_MAX_CHARS
from thinking_to.settings import (
    DEFAULT_ADAPTIVE_CHUNKING,
    DEFAULT_AUTO_DETECT_LANGUAGE,
    DEFAULT_BUFFER_MAX_CHARS,
    DEFAULT_DEEPL_FREE_URL,
    DEFAULT_DEEPL_PRO_URL,
    DEFAULT_DRAIN_ON_STREAM_END_MS,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_URL,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_TIMEOUT_S,
    DEFAULT_TRANSLATOR_BACKEND,
    DEFAULT_TRANSLATOR_MODEL,
    SUPPORTED_TRANSLATOR_BACKENDS,
    PluginSettings,
    default_translator_model_for_backend,
    format_show_reasoning_required_message,
    load_settings,
    resolve_cli_show_reasoning,
    resolve_deepl_default_url,
    resolve_stream_reasoning_deltas,
    validate_language_code,
    validate_translator_backend,
    validate_translator_url,
)
from thinking_to.store import (
    DEFAULT_LIVE_LOG_MAX_BYTES,
    LIVE_LOG_BACKUP_FILENAME,
    LIVE_LOG_FILENAME,
    ThoughtRecord,
    ThoughtStore,
    _ROTATION_WARN_INTERVAL_S,
)


class _FakeCtx:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        self.get_config_keys: list[str] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        self.get_config_keys.append(key)
        return self._config.get(key, default)


class TestPluginSettings(unittest.TestCase):
    def test_defaults_and_required_settings_validation(self) -> None:
        ctx = _FakeCtx({})
        settings = load_settings(ctx, hermes_config={})
        self.assertIsInstance(settings, PluginSettings)
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.target_language, "")
        self.assertEqual(settings.translator_backend, "openai")
        self.assertEqual(DEFAULT_TRANSLATOR_BACKEND, "openai")
        self.assertEqual(SUPPORTED_TRANSLATOR_BACKENDS, ("openai", "deepl", "gemini"))
        self.assertFalse(hasattr(settings, "mode"))
        self.assertEqual(settings.translator_url, "")
        self.assertEqual(settings.effective_translator_url, "")
        self.assertFalse(hasattr(settings, "provider_base_url"))
        self.assertFalse(hasattr(settings, "skip_if_target_script_ratio"))
        self.assertEqual(settings.translator_model, "openai/gpt-oss-120b")
        self.assertEqual(DEFAULT_TRANSLATOR_MODEL, "openai/gpt-oss-120b")
        self.assertNotIn("model", ctx.get_config_keys)
        self.assertIn("translator_backend", ctx.get_config_keys)
        self.assertIn("translator_model", ctx.get_config_keys)
        self.assertIn("translator_url", ctx.get_config_keys)
        self.assertIn("target_language", ctx.get_config_keys)
        self.assertEqual(settings.api_key_env, "")
        self.assertEqual(settings.buffer_min_chars, 120)
        self.assertEqual(settings.buffer_max_chars, 600)
        self.assertEqual(DEFAULT_BUFFER_MAX_CHARS, 600)
        self.assertEqual(CHUNKER_DEFAULT_BUFFER_MAX_CHARS, 600)
        self.assertTrue(settings.adaptive_chunking)
        self.assertTrue(DEFAULT_ADAPTIVE_CHUNKING)
        self.assertEqual(settings.flush_idle_ms, 700)
        self.assertEqual(settings.timeout_s, 6.0)
        self.assertEqual(DEFAULT_TIMEOUT_S, 6.0)
        self.assertTrue(settings.preserve_original_on_error)
        self.assertEqual(settings.keep_history_count, 50)
        self.assertFalse(settings.write_live_log)
        self.assertEqual(settings.reasoning_effort, "none")
        self.assertEqual(DEFAULT_REASONING_EFFORT, "none")
        self.assertTrue(settings.auto_detect_language)
        self.assertTrue(DEFAULT_AUTO_DETECT_LANGUAGE)
        self.assertEqual(settings.max_concurrency, 2)
        self.assertEqual(DEFAULT_MAX_CONCURRENCY, 2)
        self.assertEqual(settings.drain_on_stream_end_ms, 0)
        self.assertEqual(DEFAULT_DRAIN_ON_STREAM_END_MS, 0)
        self.assertEqual(settings.api_key, "")
        self.assertEqual(settings.api_key_missing_warning(), "")

        # Required translator_url and target_language validation helpers
        self.assertFalse(settings.is_configured)
        self.assertEqual(
            settings.missing_required_settings(),
            ("translator_url", "target_language"),
        )
        msg = settings.missing_config_message()
        self.assertIn("translator_url", msg)
        self.assertIn("target_language", msg)

        # Missing target_language alone still marks plugin unconfigured
        only_url = load_settings(
            _FakeCtx({"translator_url": "https://openrouter.ai/api/v1"})
        )
        self.assertFalse(only_url.is_configured)
        self.assertEqual(only_url.missing_required_settings(), ("target_language",))
        self.assertIn("target_language", only_url.missing_config_message())

        # Invalid target_language fails is_configured even when non-empty
        bad_lang = load_settings(
            _FakeCtx(
                {
                    "translator_url": "https://openrouter.ai/api/v1",
                    "target_language": "invalid lang!",
                }
            )
        )
        self.assertFalse(bad_lang.is_configured)
        self.assertIn("target_language", bad_lang.missing_config_message())

    def test_ctx_get_config_overrides(self) -> None:
        ctx = _FakeCtx(
            {
                "enabled": False,
                "target_language": "uk",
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
                "auto_detect_language": False,
                "adaptive_chunking": False,
                "max_concurrency": 4,
                "drain_on_stream_end_ms": 2500,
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
        self.assertEqual(settings.api_key_missing_warning(), "")
        self.assertFalse(settings.enabled)
        self.assertEqual(settings.target_language, "uk")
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
        self.assertFalse(settings.auto_detect_language)
        self.assertFalse(settings.adaptive_chunking)
        self.assertEqual(settings.max_concurrency, 4)
        self.assertEqual(settings.drain_on_stream_end_ms, 2500)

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

    def test_buffer_bounds_and_cli_display_resolution(self) -> None:
        ctx = _FakeCtx(
            {
                "buffer_min_chars": 200,
                "buffer_max_chars": 100,
            }
        )
        settings = load_settings(ctx, hermes_config={})
        self.assertEqual(settings.buffer_min_chars, 200)
        self.assertEqual(settings.buffer_max_chars, 200)

        # Hermes CLI precedence: display.platforms.cli.show_reasoning -> display.show_reasoning -> True
        self.assertTrue(resolve_cli_show_reasoning({}))
        self.assertFalse(resolve_cli_show_reasoning({"display": {"show_reasoning": False}}))
        self.assertTrue(resolve_cli_show_reasoning({"display": {"show_reasoning": True}}))
        self.assertFalse(
            resolve_cli_show_reasoning(
                {
                    "display": {
                        "show_reasoning": True,
                        "platforms": {"cli": {"show_reasoning": False}},
                    }
                }
            )
        )
        self.assertTrue(
            resolve_cli_show_reasoning(
                {
                    "display": {
                        "show_reasoning": False,
                        "platforms": {"cli": {"show_reasoning": True}},
                    }
                }
            )
        )
        self.assertFalse(
            resolve_cli_show_reasoning(
                {"display": {"platforms": {"cli": {"show_reasoning": "off"}}}}
            )
        )
        self.assertFalse(resolve_stream_reasoning_deltas({}))
        self.assertTrue(resolve_stream_reasoning_deltas({"plugins": {"stream_reasoning_deltas": True}}))
        self.assertIn(
            "display.platforms.cli.show_reasoning false",
            format_show_reasoning_required_message(),
        )

    def test_new_settings_clamping_and_version_sync(self) -> None:
        self.assertEqual(thinking_to.__version__, "0.2.0")
        manifest_text = (Path(__file__).resolve().parent.parent / "plugin.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn('version: "0.2.0"', manifest_text)
        self.assertIn("auto_detect_language:", manifest_text)
        self.assertIn("adaptive_chunking:", manifest_text)
        self.assertIn("translator_backend:", manifest_text)
        self.assertIn("default: 600", manifest_text)
        self.assertIn("max_concurrency:", manifest_text)
        self.assertIn("drain_on_stream_end_ms:", manifest_text)

        # Clamping lower bounds
        low = load_settings(
            _FakeCtx(
                {
                    "auto_detect_language": "off",
                    "adaptive_chunking": "off",
                    "max_concurrency": 0,
                    "drain_on_stream_end_ms": -50,
                }
            )
        )
        self.assertFalse(low.auto_detect_language)
        self.assertFalse(low.adaptive_chunking)
        self.assertEqual(low.max_concurrency, 1)
        self.assertEqual(low.drain_on_stream_end_ms, 0)

        # Clamping upper bounds
        high = load_settings(
            _FakeCtx(
                {
                    "auto_detect_language": "yes",
                    "adaptive_chunking": "yes",
                    "max_concurrency": 99,
                    "drain_on_stream_end_ms": 25000,
                }
            )
        )
        self.assertTrue(high.auto_detect_language)
        self.assertTrue(high.adaptive_chunking)
        self.assertEqual(high.max_concurrency, 4)
        self.assertEqual(high.drain_on_stream_end_ms, 10000)

        # Invalid/bool values fall back to defaults
        invalid = load_settings(
            _FakeCtx(
                {
                    "max_concurrency": True,
                    "drain_on_stream_end_ms": "not-an-int",
                }
            )
        )
        self.assertEqual(invalid.max_concurrency, 2)
        self.assertEqual(invalid.drain_on_stream_end_ms, 0)

    def test_api_key_missing_warning(self) -> None:
        # Neither api_key_env nor api_key set -> no warning
        no_env = load_settings(_FakeCtx({}))
        self.assertEqual(no_env.api_key_missing_warning(), "")

        # api_key_env set and resolved -> no warning
        resolved = load_settings(
            _FakeCtx({"api_key_env": "GROQ_API_KEY"}),
            secret_getter=lambda name, default=None: "gsk-secret" if name == "GROQ_API_KEY" else default,
        )
        self.assertEqual(resolved.api_key_missing_warning(), "")

        # api_key_env set but unresolved -> warning mentioning env var name
        missing = load_settings(
            _FakeCtx({"api_key_env": "GROQ_API_KEY"}),
            secret_getter=lambda _name, default=None: default,
        )
        warning = missing.api_key_missing_warning()
        self.assertTrue(warning)
        self.assertIn("GROQ_API_KEY", warning)

        # Whitespace-only api_key still triggers warning
        ws = PluginSettings(api_key_env="OPENROUTER_API_KEY", api_key="   ")
        self.assertIn("OPENROUTER_API_KEY", ws.api_key_missing_warning())

        # DeepL backend warning clearly mentions DeepL and api_key_env
        deepl_missing = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: default,
        )
        deepl_warn = deepl_missing.api_key_missing_warning()
        self.assertTrue(deepl_warn)
        self.assertIn("DEEPL_API_KEY", deepl_warn)
        self.assertIn("DeepL", deepl_warn)

        deepl_resolved = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda name, default=None: "key-123:fx" if name == "DEEPL_API_KEY" else default,
        )
        self.assertEqual(deepl_resolved.api_key_missing_warning(), "")

    def test_translator_backend_validation_and_normalization(self) -> None:
        self.assertIsNone(validate_translator_backend("openai"))
        self.assertIsNone(validate_translator_backend("deepl"))
        self.assertIsNone(validate_translator_backend("OpenAI"))
        self.assertIsNone(validate_translator_backend("  DEEPL  "))
        self.assertIsNotNone(validate_translator_backend(""))
        self.assertIsNotNone(validate_translator_backend("   "))
        self.assertIsNotNone(validate_translator_backend("google"))

        # Empty/whitespace defaults to openai in load_settings
        empty_backend = load_settings(_FakeCtx({"translator_backend": "   "}))
        self.assertEqual(empty_backend.translator_backend, "openai")

        # Case-insensitive normalization in load_settings
        mixed_deepl = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "  DeepL ",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "free-key:fx",
        )
        self.assertEqual(mixed_deepl.translator_backend, "deepl")
        self.assertTrue(mixed_deepl.is_configured)

        # Unsupported backend fails validation even when URL and language are valid
        invalid_backend = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "LibreTranslate",
                    "translator_url": "https://libre.example.com/translate",
                    "target_language": "ru",
                }
            )
        )
        self.assertEqual(invalid_backend.translator_backend, "libretranslate")
        self.assertFalse(invalid_backend.is_configured)
        self.assertEqual(invalid_backend.missing_required_settings(), ())
        self.assertTrue(
            any("translator_backend" in err for err in invalid_backend.validation_errors())
        )
        self.assertIn("translator_backend", invalid_backend.missing_config_message())

    def test_deepl_default_url_resolution_and_custom_override(self) -> None:
        self.assertEqual(DEFAULT_DEEPL_FREE_URL, "https://api-free.deepl.com/v2/translate")
        self.assertEqual(DEFAULT_DEEPL_PRO_URL, "https://api.deepl.com/v2/translate")

        # Free key (:fx) or unset/whitespace key -> Free endpoint
        self.assertEqual(resolve_deepl_default_url(""), DEFAULT_DEEPL_FREE_URL)
        self.assertEqual(resolve_deepl_default_url("   "), DEFAULT_DEEPL_FREE_URL)
        self.assertEqual(resolve_deepl_default_url("abc-123:fx"), DEFAULT_DEEPL_FREE_URL)
        self.assertEqual(resolve_deepl_default_url("  abc-123:fx  "), DEFAULT_DEEPL_FREE_URL)

        # Pro key (no :fx suffix) -> Pro endpoint
        self.assertEqual(resolve_deepl_default_url("abc-123-pro"), DEFAULT_DEEPL_PRO_URL)
        self.assertEqual(resolve_deepl_default_url("abc-123:fx2"), DEFAULT_DEEPL_PRO_URL)

        # effective_translator_url on DeepL Free / Pro / unset key / custom override
        free_settings = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "free-token:fx",
        )
        self.assertEqual(free_settings.translator_url, "")
        self.assertEqual(free_settings.effective_translator_url, DEFAULT_DEEPL_FREE_URL)

        unset_key_settings = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: default,
        )
        self.assertEqual(unset_key_settings.effective_translator_url, DEFAULT_DEEPL_FREE_URL)

        pro_settings = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "pro-token-xyz",
        )
        self.assertEqual(pro_settings.effective_translator_url, DEFAULT_DEEPL_PRO_URL)

        custom_settings = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "translator_url": "http://127.0.0.1:9000/v2/translate",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "pro-token-xyz",
        )
        self.assertTrue(custom_settings.is_configured)
        self.assertEqual(
            custom_settings.effective_translator_url,
            "http://127.0.0.1:9000/v2/translate",
        )

        # OpenAI effective_translator_url returns trimmed URL or ""
        openai_settings = PluginSettings(
            translator_backend="openai",
            translator_url="  https://openrouter.ai/api/v1  ",
            target_language="ru",
        )
        self.assertEqual(
            openai_settings.effective_translator_url,
            "https://openrouter.ai/api/v1",
        )

    def test_deepl_required_settings_and_validation(self) -> None:
        # Missing both target_language and api_key_env (translator_url is NOT required)
        empty_deepl = load_settings(_FakeCtx({"translator_backend": "deepl"}))
        self.assertFalse(empty_deepl.is_configured)
        self.assertEqual(
            empty_deepl.missing_required_settings(),
            ("target_language", "api_key_env"),
        )
        msg = empty_deepl.missing_config_message()
        self.assertIn("target_language", msg)
        self.assertIn("api_key_env", msg)
        self.assertNotIn("translator_url", msg)

        # Missing api_key_env alone when api_key is empty
        no_key_deepl = load_settings(
            _FakeCtx({"translator_backend": "deepl", "target_language": "de"})
        )
        self.assertFalse(no_key_deepl.is_configured)
        self.assertEqual(no_key_deepl.missing_required_settings(), ("api_key_env",))
        self.assertTrue(
            any("api_key_env" in err for err in no_key_deepl.validation_errors())
        )

        # Direct construction with api_key (no api_key_env) is accepted cleanly
        direct_deepl = PluginSettings(
            translator_backend="deepl",
            target_language="ru",
            api_key="k:fx",
        )
        self.assertTrue(direct_deepl.is_configured)
        self.assertEqual(direct_deepl.missing_required_settings(), ())
        self.assertEqual(direct_deepl.validation_errors(), ())
        self.assertEqual(direct_deepl.effective_translator_url, DEFAULT_DEEPL_FREE_URL)

        # Invalid custom translator_url on DeepL still fails validation
        bad_url_deepl = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "deepl",
                    "translator_url": "ftp://not-http.example/v2/translate",
                    "target_language": "ru",
                    "api_key_env": "DEEPL_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "k:fx",
        )
        self.assertFalse(bad_url_deepl.is_configured)
        self.assertEqual(bad_url_deepl.missing_required_settings(), ())
        self.assertTrue(
            any("translator_url" in err for err in bad_url_deepl.validation_errors())
        )
        self.assertIn("translator_url", bad_url_deepl.missing_config_message())

        # OpenAI validation remains unchanged (api_key_env not required, translator_url required)
        openai_ok = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "openai",
                    "translator_url": "http://127.0.0.1:8080/v1",
                    "target_language": "ru",
                }
            )
        )
        self.assertTrue(openai_ok.is_configured)
        self.assertEqual(openai_ok.missing_required_settings(), ())
        self.assertEqual(openai_ok.validation_errors(), ())

    def test_gemini_backend_defaults_validation_and_api_key_warning(self) -> None:
        self.assertIsNone(validate_translator_backend("gemini"))
        self.assertIsNone(validate_translator_backend("  GEMINI "))
        self.assertEqual(
            DEFAULT_GEMINI_URL, "https://generativelanguage.googleapis.com/v1beta"
        )
        self.assertEqual(DEFAULT_GEMINI_MODEL, "gemini-3.1-flash-lite")
        self.assertEqual(
            default_translator_model_for_backend("gemini"), "gemini-3.1-flash-lite"
        )
        self.assertEqual(
            default_translator_model_for_backend("openai"), "openai/gpt-oss-120b"
        )

        # Missing target_language & api_key_env; translator_url optional; model defaults to gemini-3.1-flash-lite
        empty_gemini = load_settings(_FakeCtx({"translator_backend": "gemini"}))
        self.assertEqual(empty_gemini.translator_backend, "gemini")
        self.assertEqual(empty_gemini.translator_model, "gemini-3.1-flash-lite")
        self.assertEqual(empty_gemini.effective_translator_url, DEFAULT_GEMINI_URL)
        self.assertFalse(empty_gemini.is_configured)
        self.assertEqual(
            empty_gemini.missing_required_settings(),
            ("target_language", "api_key_env"),
        )
        self.assertNotIn("translator_url", empty_gemini.missing_config_message())

        # Valid Gemini config with api_key_env resolved via secret_getter
        ok_gemini = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "Gemini",
                    "target_language": "ru",
                    "api_key_env": "GEMINI_API_KEY",
                }
            ),
            secret_getter=lambda name, default=None: (
                "AIza-test-secret" if name == "GEMINI_API_KEY" else default
            ),
        )
        self.assertTrue(ok_gemini.is_configured)
        self.assertEqual(ok_gemini.translator_backend, "gemini")
        self.assertEqual(ok_gemini.translator_model, "gemini-3.1-flash-lite")
        self.assertEqual(ok_gemini.effective_translator_url, DEFAULT_GEMINI_URL)
        self.assertEqual(ok_gemini.api_key_missing_warning(), "")
        self.assertNotIn("AIza-test-secret", repr(ok_gemini))

        # Explicit translator_model & custom translator_url override defaults
        custom_gemini = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "gemini",
                    "translator_model": "gemini-2.5-flash-lite",
                    "translator_url": "https://proxy.example.com/gemini",
                    "target_language": "uk",
                    "api_key_env": "GEMINI_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: default,
        )
        self.assertTrue(custom_gemini.is_configured)
        self.assertEqual(custom_gemini.translator_model, "gemini-2.5-flash-lite")
        self.assertEqual(
            custom_gemini.effective_translator_url, "https://proxy.example.com/gemini"
        )
        warn = custom_gemini.api_key_missing_warning()
        self.assertIn("GEMINI_API_KEY", warn)
        self.assertIn("Gemini", warn)

        # Invalid custom URL on Gemini fails validation
        bad_url_gemini = load_settings(
            _FakeCtx(
                {
                    "translator_backend": "gemini",
                    "translator_url": "ftp://invalid.example/v1beta",
                    "target_language": "ru",
                    "api_key_env": "GEMINI_API_KEY",
                }
            ),
            secret_getter=lambda _name, default=None: "AIza-key",
        )
        self.assertFalse(bad_url_gemini.is_configured)
        self.assertIn("translator_url", bad_url_gemini.missing_config_message())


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
            ephemeral = store.record_thought("Ephemeral", keep_history_count=0)
            self.assertEqual(ephemeral.id, 0)
            self.assertEqual(ephemeral.translated_text, "Ephemeral")
            # keep_history_count=0 skips SQLite INSERT and DELETE completely
            self.assertEqual(
                [r.translated_text for r in store.get_last(limit=5)],
                ["Мысль #4", "Мысль #3", "Мысль #2"],
            )
        finally:
            conn.close()

    def test_keep_history_zero_skips_sqlite_insert_and_delete(self) -> None:
        # 1. With data_dir and keep_history_count=0, SQLite DB is not even created
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = ThoughtStore(keep_history_count=0, data_dir=tmp_path)
            try:
                rec = store.record_thought(
                    "Do not persist",
                    session_id="s-zero",
                    stream_id="st-zero",
                    hermes_home_key="home-z",
                    target_language="ru",
                    model="openai/gpt-oss-120b",
                    original_len=14,
                    fallback=True,
                    skipped=False,
                    latency_ms=3.5,
                    created_at=1234.5,
                )
                self.assertEqual(rec.id, 0)
                self.assertEqual(rec.session_id, "s-zero")
                self.assertEqual(rec.stream_id, "st-zero")
                self.assertEqual(rec.hermes_home_key, "home-z")
                self.assertEqual(rec.translated_text, "Do not persist")
                self.assertTrue(rec.fallback)
                self.assertEqual(rec.latency_ms, 3.5)
                self.assertEqual(rec.created_at, 1234.5)
                self.assertFalse((tmp_path / "data.db").exists())
            finally:
                store.close()

        # 2. db_factory is never even invoked when effective keep_n == 0
        factory_called = False

        def fail_factory() -> sqlite3.Connection:
            nonlocal factory_called
            factory_called = True
            raise AssertionError("db_factory must not be called when keep_history_count == 0")

        store_zero = ThoughtStore(keep_history_count=5, db_factory=fail_factory)
        rec_override = store_zero.record_thought("Ephemeral override", keep_history_count=0)
        self.assertEqual(rec_override.id, 0)
        self.assertFalse(factory_called)

    def test_owned_connection_pragmas_and_session_id_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = ThoughtStore(keep_history_count=10, data_dir=tmp_path)
            try:
                store.record_thought("First thought", session_id="sess-idx", stream_id="st-1")
                conn = store._get_connection("default")

                busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
                self.assertEqual(busy_timeout, 5000)

                journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                self.assertEqual(journal_mode, "wal")

                indexes = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'thoughts'"
                    ).fetchall()
                }
                self.assertIn("idx_thoughts_session_id", indexes)

                # Verify index columns match (session_id, id DESC)
                idx_info = conn.execute("PRAGMA index_xinfo(idx_thoughts_session_id)").fetchall()
                # Columns in index_xinfo: (seqno, cid, name, desc, coll, key)
                key_cols = [(row[2], row[3]) for row in idx_info if row[5] == 1]
                self.assertEqual(key_cols, [("session_id", 0), ("id", 1)])
            finally:
                store.close()

    def test_live_log_rotation_permission_error_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = ThoughtStore(
                write_live_log=True,
                live_log_max_bytes=80,
                data_dir=tmp_path,
            )
            try:
                first_path = store.append_live_log(
                    "Initial entry long enough to exceed 80 bytes on next write.",
                    session_id="s-win",
                    stream_id="st-1",
                )
                assert first_path is not None

                # Simulate Windows WinError 32 when Get-Content -Wait holds live.log open
                win_err = PermissionError(13, "File is being used by another process")
                fake_time = [100.0]

                with (
                    patch("thinking_to.store.os.replace", side_effect=win_err),
                    patch("thinking_to.store.time.monotonic", side_effect=lambda: fake_time[0]),
                    self.assertLogs("thinking_to.store", level="WARNING") as cm,
                ):
                    p2 = store.append_live_log(
                        "Second entry appended despite rotation lock.",
                        session_id="s-win",
                        stream_id="st-2",
                    )
                    # Immediate repeat within cooldown must be deduplicated
                    fake_time[0] = 105.0
                    p3 = store.append_live_log(
                        "Third entry appended without spamming warning.",
                        session_id="s-win",
                        stream_id="st-3",
                    )
                    self.assertEqual(len(cm.output), 1)
                    self.assertIn("Failed to rotate", cm.output[0])

                    # After cooldown elapses, warning may be emitted again
                    fake_time[0] = 100.0 + _ROTATION_WARN_INTERVAL_S + 1.0
                    p4 = store.append_live_log(
                        "Fourth entry after cooldown logs again.",
                        session_id="s-win",
                        stream_id="st-4",
                    )
                    self.assertEqual(len(cm.output), 2)

                self.assertEqual(p2, first_path)
                self.assertEqual(p3, first_path)
                self.assertEqual(p4, first_path)
                content = first_path.read_text(encoding="utf-8")
                self.assertIn("stream=st-1", content)
                self.assertIn("stream=st-2", content)
                self.assertIn("stream=st-3", content)
                self.assertIn("stream=st-4", content)
                self.assertFalse((tmp_path / LIVE_LOG_BACKUP_FILENAME).exists())

                # Once lock clears, rotation succeeds normally
                store.append_live_log(
                    "Fifth entry rotates cleanly after lock release.",
                    session_id="s-win",
                    stream_id="st-5",
                )
                self.assertTrue((tmp_path / LIVE_LOG_BACKUP_FILENAME).exists())
                self.assertIn("stream=st-5", first_path.read_text(encoding="utf-8"))
            finally:
                store.close()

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
