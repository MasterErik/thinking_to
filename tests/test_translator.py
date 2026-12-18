"""Unit tests for thinking_to.translator using a local mock HTTP server."""

from __future__ import annotations

import json
import threading
import time
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from thinking_to.translator import (
    DEFAULT_AUXILIARY_TASK,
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
        self.requests: list[dict[str, Any]] = []
        self.handler: Optional[
            Callable[[BaseHTTPRequestHandler, dict[str, Any]], None]
        ] = None

    def reset(
        self,
        handler: Optional[
            Callable[[BaseHTTPRequestHandler, dict[str, Any]], None]
        ] = None,
    ) -> None:
        self.requests.clear()
        self.handler = handler


def _make_handler(state: _MockServerState) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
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
            }
            state.requests.append(record)

            if state.handler is not None:
                state.handler(self, record)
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
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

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

    def test_nested_prefix_with_and_without_v1(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://openrouter.ai/api/v1/"),
            "https://openrouter.ai/api/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_completions_url("http://localhost:9000/proxy"),
            "http://localhost:9000/proxy/v1/chat/completions",
        )

    def test_already_chat_completions(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url("https://api.example.com/v1/chat/completions/"),
            "https://api.example.com/v1/chat/completions",
        )

    def test_gemini_openai_compat_path(self) -> None:
        self.assertEqual(
            normalize_chat_completions_url(
                "https://generativelanguage.googleapis.com/v1beta/openai/"
            ),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        )

    def test_invalid_urls_raise_value_error(self) -> None:
        for bad in ("", "   ", "not-a-url", "ftp://example.com/v1"):
            with self.assertRaises(ValueError):
                normalize_chat_completions_url(bad)


class TestSystemPromptAndDefaults(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(DEFAULT_TIMEOUT_S, 6.0)
        self.assertEqual(DEFAULT_TEMPERATURE, 0.1)
        self.assertEqual(DEFAULT_REASONING_EFFORT, "none")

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
        translator = Translator(
            TranslatorConfig(
                base_url=f"{self.base_url}/v1/",
                model="deepseek-flash",
                api_key="test-secret-key",
                target_language="ru",
            )
        )
        source = "Let's check `server.rs` and `C:\\Java\\go\\thinking_to`."
        result = translator.translate(source)

        self.assertIsInstance(result, TranslationResult)
        self.assertFalse(result.fallback)
        self.assertFalse(result.skipped)
        self.assertIsNone(result.error)
        self.assertEqual(result.original_text, source)
        self.assertEqual(result.text, "Проверим `server.rs` и `C:\\Java\\go\\thinking_to`.")
        self.assertGreaterEqual(result.latency_ms, 0.0)
        self.assertEqual(result.model, "deepseek-flash")
        self.assertEqual(result.target_language, "ru")

        self.assertEqual(len(self.state.requests), 1)
        req = self.state.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"].get("authorization"), "Bearer test-secret-key")
        self.assertEqual(req["headers"].get("content-type"), "application/json")

        body = req["body"]
        self.assertEqual(body["model"], "deepseek-flash")
        self.assertEqual(body["temperature"], 0.1)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("ru", body["messages"][0]["content"])
        self.assertEqual(body["messages"][1], {"role": "user", "content": source})

    def test_url_without_v1_and_no_api_key(self) -> None:
        translator = Translator(
            base_url=self.base_url,
            model="local-qwen",
            api_key="",
        )
        result = translator.translate("Checking tests.")
        self.assertFalse(result.fallback)
        self.assertEqual(len(self.state.requests), 1)
        req = self.state.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertNotIn("authorization", req["headers"])

    def test_configurable_reasoning_effort_and_gpt_oss_model(self) -> None:
        t_custom = Translator(
            base_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="low",
        )
        res1 = t_custom.translate("Checking `config.yaml`.")
        self.assertFalse(res1.fallback)
        self.assertEqual(self.state.requests[-1]["body"]["model"], "openai/gpt-oss-120b")
        self.assertEqual(self.state.requests[-1]["body"]["reasoning_effort"], "low")

        t_omitted = Translator(
            base_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort=None,
        )
        res2 = t_omitted.translate("Checking `config.yaml`.")
        self.assertFalse(res2.fallback)
        self.assertNotIn("reasoning_effort", self.state.requests[-1]["body"])

    def test_whitespace_input_skips_http_call(self) -> None:
        translator = Translator(base_url=self.base_url, model="deepseek-flash")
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
                handler.send_response(200)
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)
            except OSError:
                pass

        self.state.reset(slow_handler)
        translator = Translator(
            base_url=self.base_url,
            model="deepseek-flash",
            timeout_s=0.15,
            preserve_original_on_error=True,
        )
        original = "Wait for `slow_handler` to time out."
        try:
            result = translator.translate(original)
        finally:
            release.set()

        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertEqual(result.original_text, original)
        self.assertGreater(result.latency_ms, 50.0)
        self.assertIsNotNone(result.error)
        self.assertIn("timed out", result.error.lower())

    def test_http_500_fail_open(self) -> None:
        def error_500(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = b'{"error": {"message": "upstream overloaded"}}'
            handler.send_response(500)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(error_500)
        translator = Translator(
            base_url=self.base_url,
            model="deepseek-flash",
            preserve_original_on_error=True,
        )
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
            body = b"{not-valid-json"
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(bad_json)
        translator = Translator(
            base_url=self.base_url,
            model="deepseek-flash",
            preserve_original_on_error=True,
        )
        original = "Checking malformed JSON resilience."
        result = translator.translate(original)
        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertIsNotNone(result.error)

        def empty_choices(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = b'{"choices": []}'
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(empty_choices)
        result2 = translator.translate(original)
        self.assertTrue(result2.fallback)
        self.assertEqual(result2.text, original)
        self.assertIsNotNone(result2.error)
        self.assertIn("choices", result2.error.lower())

    def test_empty_content_string_fail_open(self) -> None:
        def empty_content(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = b'{"choices": [{"message": {"role": "assistant", "content": "   "}}]}'
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(empty_content)
        translator = Translator(
            base_url=self.base_url,
            model="deepseek-flash",
            preserve_original_on_error=True,
        )
        original = "Checking empty content string."
        result = translator.translate(original)
        self.assertTrue(result.fallback)
        self.assertEqual(result.text, original)
        self.assertIsNotNone(result.error)

    def test_preserve_original_on_error_false_raises(self) -> None:
        def error_502(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = b"Bad Gateway"
            handler.send_response(502)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(error_502)
        translator = Translator(
            base_url=self.base_url,
            model="deepseek-flash",
            preserve_original_on_error=False,
        )
        with self.assertRaises(TranslatorError) as ctx:
            translator.translate("Raise on 502.")
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("502", str(ctx.exception))

        # Malformed JSON with preserve_original_on_error=False
        def bad_json(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = b"[]"
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)

        self.state.reset(bad_json)
        with self.assertRaises(TranslatorError):
            translator.translate("Raise on invalid root JSON.")

    def test_network_connection_refused_fail_open_and_strict(self) -> None:
        # Allocate an unused port by binding and immediately closing a socket
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]

        closed_url = f"http://127.0.0.1:{unused_port}"
        t_open = Translator(
            base_url=closed_url,
            model="deepseek-flash",
            timeout_s=1.0,
            preserve_original_on_error=True,
        )
        res = t_open.translate("Network error test.")
        self.assertTrue(res.fallback)
        self.assertEqual(res.text, "Network error test.")
        self.assertIsNotNone(res.error)

        t_strict = Translator(
            base_url=closed_url,
            model="deepseek-flash",
            timeout_s=1.0,
            preserve_original_on_error=False,
        )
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
    def test_uses_ctx_llm_when_base_url_is_empty(self) -> None:
        client = _FakeLlmClient(
            lambda msgs, _kw: _FakeLlmCompleteResult(
                text=f"[RU] {msgs[1]['content']}",
                model="aux-resolved-model",
            )
        )
        translator = Translator(
            TranslatorConfig(
                base_url="",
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

    def test_explicit_base_url_takes_precedence_over_ctx_llm(self) -> None:
        client = _FakeLlmClient(
            lambda _msgs, _kw: _FakeLlmCompleteResult(text="SHOULD NOT BE CALLED")
        )
        state = _MockServerState()
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        host, port = server.server_address
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            translator = Translator(
                base_url=f"http://{host}:{port}/v1",
                model="deepseek-flash",
                llm_client=client,
            )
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
            base_url="",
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
            base_url="",
            model="openai/gpt-oss-120b",
            llm_client=_FakeLlmClient(lambda _m, _k: _FakeLlmCompleteResult(text="   ")),
            preserve_original_on_error=True,
        )
        res_empty = t_empty.translate(original)
        self.assertTrue(res_empty.fallback)
        self.assertEqual(res_empty.text, original)

        t_strict = Translator(
            base_url="",
            model="openai/gpt-oss-120b",
            llm_client=_FakeLlmClient(failing),
            preserve_original_on_error=False,
        )
        with self.assertRaises(TranslatorError):
            t_strict.translate(original)


if __name__ == "__main__":
    unittest.main()
