"""Unit tests for thinking_to.translator using a local HTTP/1.1 mock server."""

from __future__ import annotations

import json
import socket
import threading
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from thinking_to.translator import (
    DEFAULT_AUXILIARY_TASK,
    DEFAULT_REASONING_DISABLED_MODE,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    TranslationResult,
    Translator,
    TranslatorConfig,
    TranslatorError,
    build_system_prompt,
    normalize_chat_completions_url,
)


class _MockServerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.client_ports: list[int] = []
        self.handler: Optional[
            Callable[[BaseHTTPRequestHandler, dict[str, Any]], None]
        ] = None

    def reset(
        self,
        handler: Optional[
            Callable[[BaseHTTPRequestHandler, dict[str, Any]], None]
        ] = None,
    ) -> None:
        with self.lock:
            self.requests.clear()
            self.client_ports.clear()
            self.handler = handler


def _send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: bytes,
    *,
    extra_headers: Optional[dict[str, str]] = None,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(payload)))
    if extra_headers:
        for key, value in extra_headers.items():
            handler.send_header(key, value)
    handler.end_headers()
    handler.wfile.write(payload)


def _make_handler(state: _MockServerState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length)
            parsed_body: Any = None
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                parsed_body = raw_body.decode("utf-8", errors="replace")

            record = {
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": parsed_body,
                "client_port": self.client_address[1],
            }
            with state.lock:
                state.requests.append(record)
                state.client_ports.append(self.client_address[1])
                handler_fn = state.handler

            if handler_fn is not None:
                handler_fn(self, record)
                return

            payload = json.dumps(
                {
                    "id": "chatcmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "Проверим `server.rs` и `C:\\Java\\go\\thinking_to`.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            _send_json(self, 200, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return _Handler


class TestUrlNormalization(unittest.TestCase):
    def test_root_without_trailing_slash(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.openai.com"),
            "https://api.openai.com/v1/chat/completions",
        )

    def test_root_with_trailing_slash(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.openai.com/"),
            "https://api.openai.com/v1/chat/completions",
        )

    def test_with_v1_and_trailing_slashes(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("http://127.0.0.1:8080/v1"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("http://127.0.0.1:8080/v1///"),
            "http://127.0.0.1:8080/v1/chat/completions",
        )

    def test_versioned_paths_v2_and_paas_v4(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.example.com/v2"),
            "https://api.example.com/v2/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://api.example.com/v2/"),
            "https://api.example.com/v2/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://open.bigmodel.cn/api/paas/v4"),
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://open.bigmodel.cn/api/paas/v4/"),
            "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        )

    def test_nested_prefix_preserves_explicit_path_without_forcing_v1(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("http://localhost:9000/proxy"),
            "http://localhost:9000/proxy/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://example.com/custom/openai/"),
            "https://example.com/custom/openai/chat/completions",
        )

    def test_already_chat_completions(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.example.com/v1/chat/completions/"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("https://api.example.com/custom/chat/completions"),
            "https://api.example.com/custom/chat/completions",
        )

    def test_gemini_openai_compat_path(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url(
                "https://generativelanguage.googleapis.com/v1beta/openai/"
            ),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_preserves_query_string(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url(
                "https://example.openai.azure.com/openai/deployments/gpt?api-version=2024-06-01"
            ),
            "https://example.openai.azure.com/openai/deployments/gpt/chat/completions?api-version=2024-06-01",
        )

    def test_invalid_urls_raise_value_error(self) -> None:
        for bad in ("", "   ", "not-a-url", "ftp://example.com/v1", "http://", "https:///v1"):
            with self.assertRaises(ValueError):
                normalize_chat_completions_url(bad)


class TestSystemPromptAndDefaults(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(DEFAULT_TIMEOUT_S, 6.0)
        self.assertEqual(DEFAULT_TEMPERATURE, 0.1)
        self.assertEqual(DEFAULT_REASONING_EFFORT, "none")
        self.assertEqual(DEFAULT_REASONING_DISABLED_MODE, "auto")

    def test_api_key_excluded_from_repr(self) -> None:
        cfg = TranslatorConfig(
            translator_url="https://api.example.com/v1",
            model="openai/gpt-oss-120b",
            api_key="sk-super-secret-value-12345",
        )
        rendered = repr(cfg)
        self.assertNotIn("sk-super-secret-value-12345", rendered)
        self.assertNotIn("api_key=", rendered)
        self.assertEqual(cfg.api_key, "sk-super-secret-value-12345")

    def test_system_prompt_invariants(self) -> None:
        prompt = build_system_prompt("ru")
        self.assertIn("ru", prompt)
        self.assertIn("ONLY", prompt)
        self.assertIn("Never answer", prompt)
        self.assertIn("file paths", prompt)
        self.assertIn("CLI commands", prompt)
        self.assertIn("JSON keys", prompt)
        self.assertIn("code blocks", prompt)


class TestTranslatorHttpMock(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    state: _MockServerState
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.state = _MockServerState()
        handler_cls = _make_handler(cls.state)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        host, port = cls.server.server_address
        cls.base_url = f"http://{host}:{port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2.0)

    def setUp(self) -> None:
        self.state.reset()

    def test_normal_translation_and_payload_fields(self) -> None:
        with Translator(
            TranslatorConfig(
                translator_url=f"{self.base_url}/v1/",
                model="openai/gpt-oss-120b",
                api_key="test-secret-key",
                target_language="ru",
            )
        ) as translator:
            source = "Let's check `server.rs` and `C:\\Java\\go\\thinking_to`."
            result = translator.translate(source)

        self.assertIsInstance(result, TranslationResult)
        self.assertFalse(result.fallback)
        self.assertFalse(result.skipped)
        self.assertIsNone(result.error)
        self.assertEqual(result.original_text, source)
        self.assertEqual(result.text, "Проверим `server.rs` и `C:\\Java\\go\\thinking_to`.")
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertEqual(result.model, "openai/gpt-oss-120b")
        self.assertEqual(result.target_language, "ru")

        self.assertEqual(len(self.state.requests), 1)
        req = self.state.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"].get("authorization"), "Bearer test-secret-key")
        self.assertEqual(req["headers"].get("content-type"), "application/json")
        self.assertEqual(req["headers"].get("connection"), "keep-alive")

        body = req["body"]
        self.assertEqual(body["model"], "openai/gpt-oss-120b")
        self.assertEqual(body["temperature"], 0.1)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["reasoning"], {"enabled": False})
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("ru", body["messages"][0]["content"])
        self.assertEqual(body["messages"][1], {"role": "user", "content": source})

    def test_keep_alive_reuses_connection_and_close_cleans_pool(self) -> None:
        translator = Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        )
        try:
            r1 = translator.translate("First chunk.")
            r2 = translator.translate("Second chunk.")
            r3 = translator.translate("Third chunk.")
            self.assertFalse(r1.fallback)
            self.assertFalse(r2.fallback)
            self.assertFalse(r3.fallback)
            self.assertEqual(len(self.state.client_ports), 3)
            # Same TCP client ephemeral port proves HTTP/1.1 keep-alive socket reuse
            self.assertEqual(len(set(self.state.client_ports)), 1)
            self.assertEqual(translator._pool.size(), 1)
        finally:
            translator.close()

        self.assertEqual(translator._pool.size(), 0)

        # After close(), next request opens a fresh connection cleanly
        r4 = translator.translate("Fourth chunk after close.")
        self.assertFalse(r4.fallback)
        self.assertEqual(len(self.state.client_ports), 4)
        translator.close()

    def test_reconnects_after_server_drops_keep_alive_socket(self) -> None:
        call_count = {"n": 0}

        def drop_once_handler(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            call_count["n"] += 1
            body = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": f"OK #{call_count['n']}"}}]}
            ).encode("utf-8")
            _send_json(handler, 200, body)
            if call_count["n"] == 1:
                # Force close the TCP socket after the first response while claiming keep-alive
                handler.close_connection = True

        self.state.reset(drop_once_handler)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            r1 = translator.translate("First request.")
            self.assertFalse(r1.fallback)
            self.assertEqual(r1.text, "OK #1")
            # Second request encounters stale EOF on reused socket and transparently reconnects
            r2 = translator.translate("Second request.")
            self.assertFalse(r2.fallback)
            self.assertEqual(r2.text, "OK #2")
            self.assertEqual(len(self.state.client_ports), 2)
            self.assertNotEqual(self.state.client_ports[0], self.state.client_ports[1])

    def test_http_400_retries_once_without_rejected_reasoning_effort(self) -> None:
        def reject_effort(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning_effort" in rec["body"]:
                err = json.dumps(
                    {"error": {"message": "Unknown parameter: 'reasoning_effort'"}}
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Переведено после retry."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_effort)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            res = translator.translate("Retry test chunk.")

        self.assertFalse(res.fallback)
        self.assertEqual(res.text, "Переведено после retry.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertIn("reasoning_effort", self.state.requests[0]["body"])
        self.assertNotIn("reasoning_effort", self.state.requests[1]["body"])
        self.assertEqual(self.state.requests[1]["body"]["reasoning"], {"enabled": False})

    def test_http_400_retries_once_without_rejected_reasoning_extra_body(self) -> None:
        def reject_reasoning(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                err = json.dumps(
                    {"error": {"message": "Unsupported field 'reasoning'"}}
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK without reasoning."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_reasoning)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            res = translator.translate("Retry test reasoning field.")

        self.assertFalse(res.fallback)
        self.assertEqual(res.text, "OK without reasoning.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertIn("reasoning", self.state.requests[0]["body"])
        self.assertNotIn("reasoning", self.state.requests[1]["body"])
        self.assertIn("reasoning_effort", self.state.requests[1]["body"])

    def test_http_400_generic_extra_inputs_drops_both_and_unrelated_400_does_not_retry(self) -> None:
        def reject_extra(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning_effort" in rec["body"] or "reasoning" in rec["body"]:
                err = json.dumps(
                    {"error": {"message": "Extra inputs are not permitted"}}
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Clean payload ok."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_extra)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            res = translator.translate("Extra inputs test.")
        self.assertFalse(res.fallback)
        self.assertEqual(len(self.state.requests), 2)
        self.assertNotIn("reasoning_effort", self.state.requests[1]["body"])
        self.assertNotIn("reasoning", self.state.requests[1]["body"])

        def bad_model(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            err = json.dumps({"error": {"message": "Invalid model 'missing'"}}).encode("utf-8")
            _send_json(handler, 400, err)

        self.state.reset(bad_model)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="missing",
            preserve_original_on_error=True,
        ) as translator:
            res2 = translator.translate("Unrelated 400 test.")
        self.assertTrue(res2.fallback)
        self.assertEqual(len(self.state.requests), 1)
        self.assertIn("400", res2.error or "")

    def test_http_400_sequential_reasoning_rejections_and_cache(self) -> None:
        """Simulates Groq rejecting `reasoning` first, then `reasoning_effort: 'none'`."""

        def groq_style(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                err = json.dumps(
                    {"error": {"message": "property 'reasoning' is unsupported"}}
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            if rec["body"].get("reasoning_effort") == "none":
                err = json.dumps(
                    {
                        "error": {
                            "message": "`reasoning_effort` must be one of `low`, `medium`, or `high`"
                        }
                    }
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK Groq-style."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(groq_style)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            res1 = translator.translate("First chunk.")
            self.assertFalse(res1.fallback)
            self.assertEqual(res1.text, "OK Groq-style.")
            self.assertEqual(len(self.state.requests), 3)

            res2 = translator.translate("Second chunk.")
            self.assertFalse(res2.fallback)
            self.assertEqual(res2.text, "OK Groq-style.")
            # Cached rejected keys: only 1 request on second chunk
            self.assertEqual(len(self.state.requests), 4)
            self.assertNotIn("reasoning", self.state.requests[3]["body"])
            self.assertNotIn("reasoning_effort", self.state.requests[3]["body"])

    def test_url_without_v1_and_no_api_key(self) -> None:
        with Translator(
            translator_url=self.base_url,
            model="local-qwen",
            api_key="",
        ) as translator:
            result = translator.translate("Checking tests.")
        self.assertFalse(result.fallback)
        self.assertEqual(len(self.state.requests), 1)
        req = self.state.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertNotIn("authorization", req["headers"])

    def test_empty_translator_url_without_llm_client_fails_clearly(self) -> None:
        t_open = Translator(
            translator_url="",
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        )
        res = t_open.translate("Missing URL test.")
        self.assertTrue(res.fallback)
        self.assertEqual(res.text, "Missing URL test.")
        self.assertIn("translator_url", res.error or "")

        t_strict = Translator(
            translator_url="",
            model="openai/gpt-oss-120b",
            preserve_original_on_error=False,
        )
        with self.assertRaises(TranslatorError) as ctx:
            t_strict.translate("Missing URL strict test.")
        self.assertIn("translator_url", str(ctx.exception))

    def test_configurable_reasoning_effort_and_extra_body_modes(self) -> None:
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="low",
        ) as t_custom:
            res1 = t_custom.translate("Checking `config.yaml`.")
            self.assertFalse(res1.fallback)
            body1 = self.state.requests[-1]["body"]
            self.assertEqual(body1["reasoning_effort"], "low")
            self.assertNotIn("reasoning", body1)

        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort=None,
        ) as t_omitted:
            res2 = t_omitted.translate("Checking `config.yaml`.")
            self.assertFalse(res2.fallback)
            body2 = self.state.requests[-1]["body"]
            self.assertNotIn("reasoning_effort", body2)
            self.assertNotIn("reasoning", body2)

        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
            reasoning_disabled_mode="extra_body",
            extra_body={"thinking": {"type": "disabled"}},
        ) as t_extra:
            res3 = t_extra.translate("Checking `config.yaml`.")
            self.assertFalse(res3.fallback)
            body3 = self.state.requests[-1]["body"]
            self.assertNotIn("reasoning_effort", body3)
            self.assertEqual(body3["reasoning"], {"enabled": False})
            self.assertEqual(body3["thinking"], {"type": "disabled"})

    def test_whitespace_input_skips_http_call(self) -> None:
        with Translator(translator_url=self.base_url, model="openai/gpt-oss-120b") as translator:
            result = translator.translate("   \n\t ")
        self.assertFalse(result.fallback)
        self.assertTrue(result.skipped)
        self.assertEqual(result.text, "   \n\t ")
        self.assertEqual(len(self.state.requests), 0)

    def test_timeout_fail_open(self) -> None:
        release = threading.Event()

        def slow_handler(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            release.wait(timeout=1.5)
            try:
                body = json.dumps(
                    {"choices": [{"message": {"content": "Too late"}}]}
                ).encode("utf-8")
                _send_json(handler, 200, body)
            except OSError:
                pass

        self.state.reset(slow_handler)
        translator = Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            timeout_s=0.15,
            preserve_original_on_error=True,
        )
        original = "Wait for `slow_handler` to time out."
        try:
            result = translator.translate(original)
        finally:
            release.set()
            translator.close()

        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertEqual(result.original_text, original)
        self.assertGreater(result.latency_ms, 50.0)
        self.assertIsNotNone(result.error)
        self.assertIn("timed out", result.error.lower())

    def test_http_500_fail_open(self) -> None:
        def error_500(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            _send_json(handler, 500, b'{"error": {"message": "upstream overloaded"}}')

        self.state.reset(error_500)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            original = "Investigating HTTP 500 handling."
            result = translator.translate(original)

        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertEqual(result.original_text, original)
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertIsNotNone(result.error)
        self.assertIn("500", result.error)
        self.assertIn("upstream overloaded", result.error)

    def test_malformed_json_and_empty_choices_fail_open(self) -> None:
        def bad_json(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            _send_json(handler, 200, b"{not-valid-json")

        self.state.reset(bad_json)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            original = "Checking malformed JSON resilience."
            result = translator.translate(original)
            self.assertTrue(result.fallback)
            self.assertEqual(result.text, original)
            self.assertIsNotNone(result.error)

            def empty_choices(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
                _send_json(handler, 200, b'{"choices": []}')

            self.state.reset(empty_choices)
            result2 = translator.translate(original)
            self.assertTrue(result2.fallback)
            self.assertEqual(result2.text, original)
            self.assertIsNotNone(result2.error)
            self.assertIn("choices", result2.error.lower())

    def test_empty_content_string_fail_open(self) -> None:
        def empty_content(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            _send_json(
                handler,
                200,
                b'{"choices": [{"message": {"role": "assistant", "content": "   "}}]}',
            )

        self.state.reset(empty_content)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            original = "Checking empty content string."
            result = translator.translate(original)
        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertIsNotNone(result.error)

    def test_preserve_original_on_error_false_raises(self) -> None:
        def error_502(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            _send_json(handler, 502, b"Bad Gateway")

        self.state.reset(error_502)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=False,
        ) as translator:
            with self.assertRaises(TranslatorError) as ctx:
                translator.translate("Raise on 502.")
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertIn("502", str(ctx.exception))

            def bad_json(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
                _send_json(handler, 200, b"[]")

            self.state.reset(bad_json)
            with self.assertRaises(TranslatorError):
                translator.translate("Raise on invalid root JSON.")

    def test_network_connection_refused_fail_open_and_strict(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]

        closed_url = f"http://127.0.0.1:{unused_port}"
        with Translator(
            translator_url=closed_url,
            model="openai/gpt-oss-120b",
            timeout_s=1.0,
            preserve_original_on_error=True,
        ) as t_open:
            res = t_open.translate("Network error test.")
        self.assertTrue(res.fallback)
        self.assertEqual(res.text, "Network error test.")
        self.assertIsNotNone(res.error)

        with Translator(
            translator_url=closed_url,
            model="openai/gpt-oss-120b",
            timeout_s=1.0,
            preserve_original_on_error=False,
        ) as t_strict:
            with self.assertRaises(TranslatorError):
                t_strict.translate("Network error strict test.")


@dataclass
class _FakeLlmCompleteResult:
    text: str
    provider: str = "custom:current"
    model: str = "openai/gpt-oss-120b"


class _FakeLlmClient:
    def __init__(self, handler: Callable[[list[dict[str, Any]], dict[str, Any]], Any]) -> None:
        self._handler = handler
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append((messages, kwargs))
        return self._handler(messages, kwargs)


class TestTranslatorPluginLlm(unittest.TestCase):
    def test_uses_ctx_llm_when_translator_url_is_empty(self) -> None:
        client = _FakeLlmClient(
            lambda msgs, _kw: _FakeLlmCompleteResult(
                text=f"[RU] {msgs[1]['content']}",
                model="aux-resolved-model",
            )
        )
        translator = Translator(
            TranslatorConfig(
                translator_url="",
                model="openai/gpt-oss-120b",
                target_language="ru",
                timeout_s=4.5,
                llm_client=client,
            )
        )
        res = translator.translate("Inspecting `plugin_llm.py` now.")
        self.assertFalse(res.fallback)
        self.assertFalse(res.skipped)
        self.assertIsNone(res.error)
        self.assertEqual(res.text, "[RU] Inspecting `plugin_llm.py` now.")
        self.assertEqual(res.model, "aux-resolved-model")

        self.assertEqual(len(client.calls), 1)
        messages, kwargs = client.calls[0]
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1], {"role": "user", "content": "Inspecting `plugin_llm.py` now."})
        self.assertEqual(kwargs["task"], DEFAULT_AUXILIARY_TASK)
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["timeout"], 4.5)
        self.assertNotIn("model", kwargs)
        self.assertNotIn("provider", kwargs)

    def test_explicit_translator_url_takes_precedence_over_ctx_llm(self) -> None:
        client = _FakeLlmClient(
            lambda _msgs, _kw: _FakeLlmCompleteResult(text="SHOULD NOT BE CALLED")
        )
        state = _MockServerState()
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with Translator(
                translator_url=f"http://{host}:{port}/v1",
                model="openai/gpt-oss-120b",
                llm_client=client,
            ) as translator:
                res = translator.translate("Checking explicit HTTP precedence.")
            self.assertFalse(res.fallback)
            self.assertEqual(len(state.requests), 1)
            self.assertEqual(len(client.calls), 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_ctx_llm_fail_open_and_strict(self) -> None:
        def failing(_msgs: list[dict[str, Any]], _kw: dict[str, Any]) -> Any:
            raise RuntimeError("auxiliary provider unreachable")

        t_open = Translator(
            translator_url="",
            model="openai/gpt-oss-120b",
            llm_client=_FakeLlmClient(failing),
            preserve_original_on_error=True,
        )
        original = "Testing ctx.llm fail-open recovery."
        res = t_open.translate(original)
        self.assertTrue(res.fallback)
        self.assertEqual(res.text, original)
        self.assertIn("auxiliary provider unreachable", res.error or "")

        t_empty = Translator(
            translator_url="",
            model="openai/gpt-oss-120b",
            llm_client=_FakeLlmClient(lambda _m, _k: _FakeLlmCompleteResult(text="   ")),
            preserve_original_on_error=True,
        )
        res_empty = t_empty.translate(original)
        self.assertTrue(res_empty.fallback)
        self.assertEqual(res_empty.text, original)

        t_strict = Translator(
            translator_url="",
            model="openai/gpt-oss-120b",
            llm_client=_FakeLlmClient(failing),
            preserve_original_on_error=False,
        )
        with self.assertRaises(TranslatorError):
            t_strict.translate(original)


if __name__ == "__main__":
    unittest.main()
