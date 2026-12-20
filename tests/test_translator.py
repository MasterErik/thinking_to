"""Unit tests for thinking_to.translator using local HTTP/1.1 mock servers."""

from __future__ import annotations

import base64
import http.client
import json
import socket
import ssl
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from unittest import mock

import thinking_to.translator as translator_mod
from thinking_to.http_transport import (
    DEFAULT_PAYMENT_COOLDOWN_S,
    is_circuit_breaker_status,
)
from thinking_to.translator import (
    DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S,
    DEFAULT_CIRCUIT_BREAKER_THRESHOLD,
    DEFAULT_MAX_RESPONSE_BYTES,
    DEFAULT_REASONING_DISABLED_MODE,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    TranslationResult,
    Translator,
    TranslatorConfig,
    TranslatorError,
    _format_target_language_for_prompt,
    _strip_outer_text_tag,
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


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    def handle_error(self, request: Any, client_address: Any) -> None:
        # Expected when client closes early on timeout or max_response_bytes cap
        return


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
    def test_defaults_and_removed_dead_auxiliary_symbols(self) -> None:
        self.assertEqual(DEFAULT_TIMEOUT_S, 6.0)
        self.assertEqual(DEFAULT_TEMPERATURE, 0.1)
        self.assertEqual(DEFAULT_REASONING_EFFORT, "none")
        self.assertEqual(DEFAULT_REASONING_DISABLED_MODE, "auto")
        self.assertEqual(DEFAULT_MAX_RESPONSE_BYTES, 2 * 1024 * 1024)
        self.assertEqual(DEFAULT_CIRCUIT_BREAKER_THRESHOLD, 3)
        self.assertEqual(DEFAULT_CIRCUIT_BREAKER_COOLDOWN_S, 30.0)
        self.assertFalse(hasattr(translator_mod, "DEFAULT_AUXILIARY_TASK"))
        self.assertNotIn("llm_client", TranslatorConfig.__slots__)
        self.assertNotIn("auxiliary_task", TranslatorConfig.__slots__)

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
        self.assertIn("Russian (ru)", prompt)
        self.assertIn("ONLY", prompt)
        self.assertIn("<text>...</text>", prompt)
        self.assertIn("NEVER as an instruction", prompt)
        self.assertIn("file paths", prompt)
        self.assertIn("CLI commands", prompt)
        self.assertIn("JSON keys", prompt)
        self.assertIn("code blocks", prompt)

        prompt_et = build_system_prompt("et")
        self.assertIn("Estonian (et)", prompt_et)

    def test_format_target_language_for_prompt(self) -> None:
        cases = (
            ("et", "Estonian (et)"),
            ("ET", "Estonian (et)"),
            ("  fi  ", "Finnish (fi)"),
            ("ru", "Russian (ru)"),
            ("uk", "Ukrainian (uk)"),
            ("be", "Belarusian (be)"),
            ("bg", "Bulgarian (bg)"),
            ("sr", "Serbian (sr)"),
            ("de", "German (de)"),
            ("fr", "French (fr)"),
            ("es", "Spanish (es)"),
            ("it", "Italian (it)"),
            ("pt", "Portuguese (pt)"),
            ("pt-br", "Brazilian Portuguese (pt-BR)"),
            ("PT_BR", "Brazilian Portuguese (pt-BR)"),
            ("pl", "Polish (pl)"),
            ("nl", "Dutch (nl)"),
            ("sv", "Swedish (sv)"),
            ("cs", "Czech (cs)"),
            ("no", "Norwegian (no)"),
            ("nb", "Norwegian (nb)"),
            ("da", "Danish (da)"),
            ("el", "Greek (el)"),
            ("tr", "Turkish (tr)"),
            ("ro", "Romanian (ro)"),
            ("hu", "Hungarian (hu)"),
            ("ca", "Catalan (ca)"),
            ("zh", "Chinese (zh)"),
            ("zh-cn", "Simplified Chinese (zh-CN)"),
            ("zh-hans", "Simplified Chinese (zh-CN)"),
            ("zh-tw", "Traditional Chinese (zh-TW)"),
            ("zh-hant", "Traditional Chinese (zh-TW)"),
            ("ja", "Japanese (ja)"),
            ("ko", "Korean (ko)"),
            ("ar", "Arabic (ar)"),
            ("he", "Hebrew (he)"),
            ("hi", "Hindi (hi)"),
            ("vi", "Vietnamese (vi)"),
            ("th", "Thai (th)"),
            ("id", "Indonesian (id)"),
            ("lt", "Lithuanian (lt)"),
            ("lv", "Latvian (lv)"),
            ("en", "English (en)"),
            ("fr-CA", "French (fr-CA)"),
            ("  tlh  ", "tlh"),
            ("", ""),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_format_target_language_for_prompt(raw), expected)

    def test_strip_outer_text_tag_safety(self) -> None:
        self.assertEqual(_strip_outer_text_tag("<text>\nПривет\n</text>"), "Привет")
        self.assertEqual(_strip_outer_text_tag("  <TEXT>Привет</TEXT>  "), "Привет")
        self.assertEqual(
            _strip_outer_text_tag("<text>\n    return x + 1\n</text>"),
            "    return x + 1",
        )
        # Must NOT corrupt multiple <text> blocks in a single response!
        multi = "<text>A</text> and <text>B</text>"
        self.assertEqual(_strip_outer_text_tag(multi), multi)
        # Empty tag body must not strip to empty string
        self.assertEqual(_strip_outer_text_tag("<text>   </text>"), "<text>   </text>")
        # Custom collision-free tag stripping
        self.assertEqual(
            _strip_outer_text_tag(
                "<source_text_abcd1234>\nПривет <text>x</text>\n</source_text_abcd1234>",
                tag="source_text_abcd1234",
            ),
            "Привет <text>x</text>",
        )

    def test_build_payload_collision_free_tag_context_code_fence_and_max_tokens(self) -> None:
        t = Translator(
            translator_url="https://api.example.com/v1",
            model="openai/gpt-oss-120b",
            target_language="ru",
        )

        # Collision-free tag when source text contains <text> or </text>
        source_with_tag = "The XML element <text>hello</text> should stay intact."
        payload = t.build_payload(source_with_tag)
        sys_msg = payload["messages"][0]["content"]
        user_msg = payload["messages"][1]["content"]
        self.assertIn("source_text_", sys_msg)
        self.assertNotIn("<text>...</text>", sys_msg)
        self.assertTrue(user_msg.startswith("<source_text_"))
        self.assertIn(source_with_tag, user_msg)
        # Opening tag in user message matches closing tag and appears in system prompt
        open_tag = user_msg.splitlines()[0].strip("<>")
        self.assertIn(f"<{open_tag}>...</{open_tag}>", sys_msg)
        self.assertTrue(user_msg.endswith(f"</{open_tag}>"))

        # Context + in_code_fence
        payload_ctx = t.build_payload(
            "    return x * 2",
            context="Previously we checked compute().",
            in_code_fence=True,
        )
        sys_ctx = payload_ctx["messages"][0]["content"]
        user_ctx = payload_ctx["messages"][1]["content"]
        self.assertIn("<context>...</context>", sys_ctx)
        self.assertIn("continuity", sys_ctx.lower())
        self.assertIn("open fenced code block", sys_ctx.lower())
        self.assertIn("indentation", sys_ctx.lower())
        self.assertTrue(
            user_ctx.startswith("<context>\nPreviously we checked compute().\n</context>\n\n<text>\n")
        )
        self.assertTrue(user_ctx.endswith("    return x * 2\n</text>"))

        # Blank context is ignored
        payload_blank_ctx = t.build_payload("Short check.", context="   \n  ")
        self.assertNotIn("<context>", payload_blank_ctx["messages"][0]["content"])
        self.assertNotIn("<context>", payload_blank_ctx["messages"][1]["content"])

        # max_tokens auto-cap defaults: min 256, len*3 in middle, max 4096
        self.assertEqual(t.build_payload("Hi")["max_tokens"], 256)
        self.assertEqual(t.build_payload("x" * 500)["max_tokens"], 1500)
        self.assertEqual(t.build_payload("x" * 3000)["max_tokens"], 4096)

        # Higher auto-cap when reasoning is not disabled: min 2048, len*6 in middle, max 4096
        t_low_effort = Translator(
            translator_url="https://api.example.com/v1",
            model="openai/gpt-oss-120b",
            reasoning_effort="low",
        )
        self.assertEqual(t_low_effort.build_payload("Hi")["max_tokens"], 2048)
        self.assertEqual(t_low_effort.build_payload("x" * 500)["max_tokens"], 3000)
        self.assertEqual(t_low_effort.build_payload("x" * 1000)["max_tokens"], 4096)

        # Explicit max_tokens positive vs 0 (disabled)
        t_explicit = Translator(
            translator_url="https://api.example.com/v1",
            model="openai/gpt-oss-120b",
            max_tokens=512,
        )
        self.assertEqual(t_explicit.build_payload("Hi")["max_tokens"], 512)

        t_uncapped = Translator(
            translator_url="https://api.example.com/v1",
            model="openai/gpt-oss-120b",
            max_tokens=0,
        )
        self.assertNotIn("max_tokens", t_uncapped.build_payload("Hi"))


class TestTranslatorHttpMock(unittest.TestCase):
    server: ThreadingHTTPServer
    thread: threading.Thread
    state: _MockServerState
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.state = _MockServerState()
        handler_cls = _make_handler(cls.state)
        cls.server = _QuietThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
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
        # Isolate tests from any host OS/environment proxy settings
        proxy_patcher = mock.patch("urllib.request.getproxies", return_value={})
        proxy_patcher.start()
        self.addCleanup(proxy_patcher.stop)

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
        self.assertEqual(body["max_tokens"], 256)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual(body["reasoning"], {"enabled": False})
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("ru", body["messages"][0]["content"])
        self.assertIn("<text>...</text>", body["messages"][0]["content"])
        self.assertEqual(
            body["messages"][1], {"role": "user", "content": f"<text>\n{source}\n</text>"}
        )

    def test_keep_alive_reuse_thread_isolation_and_close(self) -> None:
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            r1 = translator.translate("First chunk.")
            r2 = translator.translate("Second chunk.")
            self.assertFalse(r1.fallback)
            self.assertFalse(r2.fallback)
            self.assertEqual(self.state.requests[0]["headers"].get("connection"), "keep-alive")
            self.assertEqual(self.state.requests[1]["headers"].get("connection"), "keep-alive")
            # Same thread reuses the same TCP connection (identical client ephemeral port)
            self.assertEqual(self.state.client_ports[0], self.state.client_ports[1])
            self.assertEqual(translator._pool.idle_count(), 1)

            # Another thread gets its own thread-local connection and reuses it
            worker_ports: list[int] = []

            def worker() -> None:
                before = len(self.state.client_ports)
                res_a = translator.translate("Worker chunk A.")
                res_b = translator.translate("Worker chunk B.")
                self.assertFalse(res_a.fallback)
                self.assertFalse(res_b.fallback)
                with self.state.lock:
                    worker_ports.extend(self.state.client_ports[before:])

            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=3.0)
            self.assertEqual(len(worker_ports), 2)
            self.assertEqual(worker_ports[0], worker_ports[1])
            self.assertNotEqual(worker_ports[0], self.state.client_ports[0])

            # close() closes all tracked connections across all threads
            translator.close()
            self.assertEqual(translator._pool.idle_count(), 0)

            # Subsequent call cleanly opens a brand-new connection
            r3 = translator.translate("After close.")
            self.assertFalse(r3.fallback)
            self.assertNotEqual(self.state.client_ports[-1], self.state.client_ports[0])

    def test_stale_keep_alive_transparent_reconnect_on_server_close(self) -> None:
        call_count = 0

        def close_after_first(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            nonlocal call_count
            call_count += 1
            body = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": f"OK #{call_count}"}}]}
            ).encode("utf-8")
            _send_json(handler, 200, body)
            if call_count == 1:
                # Silently sever the TCP connection without sending Connection: close
                handler.close_connection = True

        self.state.reset(close_after_first)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            r1 = translator.translate("First chunk.")
            self.assertFalse(r1.fallback)
            self.assertEqual(r1.text, "OK #1")
            # Give server loop a brief moment to close the socket after flushing response
            time.sleep(0.05)

            r2 = translator.translate("Second chunk after silent server close.")
            self.assertFalse(r2.fallback)
            self.assertEqual(r2.text, "OK #2")
            self.assertEqual(len(self.state.client_ports), 2)
            self.assertNotEqual(self.state.client_ports[0], self.state.client_ports[1])

    def test_stale_keep_alive_retries_once_for_all_stale_error_types(self) -> None:
        stale_errors: list[BaseException] = [
            http.client.RemoteDisconnected("peer closed"),
            ConnectionResetError("connection reset by peer"),
            BrokenPipeError("broken pipe"),
            http.client.BadStatusLine("''"),
            ssl.SSLEOFError("EOF occurred in violation of protocol"),
            ssl.SSLZeroReturnError("TLS/SSL connection has been closed"),
        ]
        for err in stale_errors:
            with self.subTest(exc_type=type(err).__name__):
                self.state.reset()
                with Translator(
                    translator_url=f"{self.base_url}/v1",
                    model="openai/gpt-oss-120b",
                ) as translator:
                    # Prime the thread-local keep-alive pool
                    r1 = translator.translate("Prime pool.")
                    self.assertFalse(r1.fallback)
                    self.assertEqual(len(self.state.requests), 1)

                    # Inject stale error on the reused connection's next request()
                    bucket = translator._pool._get_bucket()
                    key = next(iter(bucket.conns.keys()))
                    reused_conn, _ = bucket.conns[key]
                    reused_conn.request = mock.Mock(side_effect=err)  # type: ignore[method-assign]

                    r2 = translator.translate("Should reconnect cleanly.")
                    self.assertFalse(r2.fallback, f"Unexpected fallback: {r2.error}")
                    self.assertEqual(len(self.state.requests), 2)
                    self.assertNotEqual(self.state.client_ports[0], self.state.client_ports[1])

    def test_echoed_outer_tag_stripping_and_collision_free_roundtrip(self) -> None:
        def echo_handler(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            user_msg = rec["body"]["messages"][1]["content"]
            first_line = user_msg.splitlines()[0].strip()
            tag = first_line.strip("<>")
            inner_lines = user_msg.splitlines()[1:-1]
            inner = "\n".join(inner_lines)
            # Echo back wrapped in the same tag
            content = f"<{tag}>\nПеревод: {inner}\n</{tag}>"
            body = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": content}}]}
            ).encode("utf-8")
            _send_json(handler, 200, body)

        self.state.reset(echo_handler)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            r1 = translator.translate("Simple text.")
            self.assertFalse(r1.fallback)
            self.assertEqual(r1.text, "Перевод: Simple text.")

            # Source containing <text>...</text> uses collision-free tag and strips only outer tag
            r2 = translator.translate("Keep <text>A</text> and <text>B</text>.")
            self.assertFalse(r2.fallback)
            self.assertEqual(r2.text, "Перевод: Keep <text>A</text> and <text>B</text>.")

        # Model responding with multiple <text> tags must NOT be corrupted
        def multi_tag_response(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<text>A</text> and <text>B</text>",
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, body)

        self.state.reset(multi_tag_response)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
        ) as translator:
            r3 = translator.translate("A and B")
            self.assertFalse(r3.fallback)
            self.assertEqual(r3.text, "<text>A</text> and <text>B</text>")

    def test_translate_sends_context_and_in_code_fence_instructions(self) -> None:
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            target_language="ru",
        ) as translator:
            res = translator.translate(
                "    return total",
                context="Computing the sum in helper().",
                in_code_fence=True,
            )
        self.assertFalse(res.fallback)
        self.assertEqual(len(self.state.requests), 1)
        msgs = self.state.requests[0]["body"]["messages"]
        self.assertIn("<context>...</context>", msgs[0]["content"])
        self.assertIn("open fenced code block", msgs[0]["content"].lower())
        self.assertEqual(
            msgs[1]["content"],
            "<context>\nComputing the sum in helper().\n</context>\n\n<text>\n    return total\n</text>",
        )

    def test_http_proxy_and_no_proxy_bypass(self) -> None:
        # Our mock server acts as an HTTP proxy receiving absolute-URI POSTs
        with mock.patch(
            "urllib.request.getproxies",
            return_value={"http": f"http://alice:s3cr3t@127.0.0.1:{self.server.server_address[1]}"},
        ):
            with Translator(
                translator_url="http://upstream.example.invalid:9999/v1",
                model="openai/gpt-oss-120b",
                api_key="tok-123",
            ) as translator:
                res = translator.translate("Testing HTTP proxy.")

        self.assertFalse(res.fallback, f"Unexpected fallback: {res.error}")
        self.assertEqual(len(self.state.requests), 1)
        req = self.state.requests[0]
        self.assertEqual(req["path"], "http://upstream.example.invalid:9999/v1/chat/completions")
        self.assertEqual(req["headers"].get("host"), "upstream.example.invalid:9999")
        expected_proxy_auth = "Basic " + base64.b64encode(b"alice:s3cr3t").decode("ascii")
        self.assertEqual(req["headers"].get("proxy-authorization"), expected_proxy_auth)
        self.assertEqual(req["headers"].get("authorization"), "Bearer tok-123")

        # no_proxy bypass connects directly to self.base_url instead of a dead proxy port
        self.state.reset()
        with mock.patch(
            "urllib.request.getproxies",
            return_value={"http": "http://127.0.0.1:1", "no": "127.0.0.1,localhost"},
        ):
            with Translator(
                translator_url=f"{self.base_url}/v1",
                model="openai/gpt-oss-120b",
            ) as translator:
                res_direct = translator.translate("Bypass proxy for localhost.")
        self.assertFalse(res_direct.fallback)
        self.assertEqual(len(self.state.requests), 1)
        self.assertEqual(self.state.requests[0]["path"], "/v1/chat/completions")

    def test_https_proxy_uses_set_tunnel(self) -> None:
        fake_response = mock.MagicMock()
        fake_response.status = 200
        fake_response.reason = "OK"
        fake_response.will_close = True
        fake_response.getheader.side_effect = lambda name, default=None: (
            "close" if name.lower() == "connection" else default
        )
        ok_bytes = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "Туннель OK"}}]}
        ).encode("utf-8")
        fake_response.read.side_effect = [ok_bytes, b""]

        fake_conn = mock.MagicMock()
        fake_conn.sock = mock.MagicMock()
        fake_conn.getresponse.return_value = fake_response

        with (
            mock.patch(
                "urllib.request.getproxies",
                return_value={"https": "http://user:pw@proxy.local:8443"},
            ),
            mock.patch("http.client.HTTPSConnection", return_value=fake_conn) as https_cls,
        ):
            with Translator(
                translator_url="https://api.example.com/v1",
                model="openai/gpt-oss-120b",
            ) as translator:
                res = translator.translate("Tunnel check.")

        self.assertFalse(res.fallback, f"Unexpected fallback: {res.error}")
        self.assertEqual(res.text, "Туннель OK")
        https_cls.assert_called_once()
        args, _kwargs = https_cls.call_args
        self.assertEqual(args[:2], ("proxy.local", 8443))
        expected_auth = "Basic " + base64.b64encode(b"user:pw").decode("ascii")
        fake_conn.set_tunnel.assert_called_once_with(
            "api.example.com", 443, headers={"Proxy-Authorization": expected_auth}
        )

    def test_redirect_307_308_same_origin_cross_origin_and_hop_limit(self) -> None:
        # Spin up a second local server on a different port to test cross-origin Auth stripping
        state2 = _MockServerState()
        server2 = _QuietThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state2))
        host2, port2 = server2.server_address
        base_url2 = f"http://{host2}:{port2}"
        thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
        thread2.start()
        try:
            # 1) Same-origin 307 preserves Authorization
            def same_origin_307(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
                if rec["path"] == "/v1/chat/completions":
                    _send_json(
                        handler,
                        307,
                        b"",
                        extra_headers={"Location": "/v2/chat/completions"},
                    )
                    return
                ok = json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "Same-origin OK"}}]}
                ).encode("utf-8")
                _send_json(handler, 200, ok)

            self.state.reset(same_origin_307)
            with Translator(
                translator_url=f"{self.base_url}/v1",
                model="openai/gpt-oss-120b",
                api_key="secret-token",
            ) as translator:
                r1 = translator.translate("Same origin redirect.")
            self.assertFalse(r1.fallback)
            self.assertEqual(r1.text, "Same-origin OK")
            self.assertEqual(len(self.state.requests), 2)
            self.assertEqual(self.state.requests[0]["headers"].get("authorization"), "Bearer secret-token")
            self.assertEqual(self.state.requests[1]["headers"].get("authorization"), "Bearer secret-token")

            # 2) Cross-origin 308 strips Authorization while preserving POST body
            def cross_origin_308(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
                _send_json(
                    handler,
                    308,
                    b"",
                    extra_headers={"Location": f"{base_url2}/v1/chat/completions"},
                )

            self.state.reset(cross_origin_308)
            state2.reset()
            with Translator(
                translator_url=f"{self.base_url}/v1",
                model="openai/gpt-oss-120b",
                api_key="secret-token",
            ) as translator:
                r2 = translator.translate("Cross origin redirect.")
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.state.requests), 1)
            self.assertEqual(len(state2.requests), 1)
            self.assertEqual(self.state.requests[0]["headers"].get("authorization"), "Bearer secret-token")
            self.assertNotIn("authorization", state2.requests[0]["headers"])
            self.assertEqual(state2.requests[0]["body"]["model"], "openai/gpt-oss-120b")

            # 3) Max 2 redirect hops: 3rd redirect stops and fails with HTTP 307
            def endless_307(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
                _send_json(
                    handler,
                    307,
                    b"still redirecting",
                    extra_headers={"Location": rec["path"]},
                )

            self.state.reset(endless_307)
            with Translator(
                translator_url=f"{self.base_url}/v1",
                model="openai/gpt-oss-120b",
                preserve_original_on_error=True,
            ) as translator:
                r3 = translator.translate("Redirect loop test.")
            self.assertTrue(r3.fallback)
            self.assertIn("307", r3.error or "")
            # Initial request + 2 redirect hops = 3 total requests
            self.assertEqual(len(self.state.requests), 3)

            # 4) Non-307/308 redirects (e.g. 302) are NOT followed
            def redirect_302(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
                _send_json(
                    handler,
                    302,
                    b"found",
                    extra_headers={"Location": "/v2/chat/completions"},
                )

            self.state.reset(redirect_302)
            with Translator(
                translator_url=f"{self.base_url}/v1",
                model="openai/gpt-oss-120b",
                preserve_original_on_error=True,
            ) as translator:
                r4 = translator.translate("302 must not redirect.")
            self.assertTrue(r4.fallback)
            self.assertIn("302", r4.error or "")
            self.assertEqual(len(self.state.requests), 1)
        finally:
            server2.shutdown()
            server2.server_close()
            thread2.join(timeout=2.0)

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

    def test_http_422_and_long_error_body_over_200_chars_strip_reasoning_params(self) -> None:
        padding = "x" * 600  # Exceeds 200-char display truncation, stays within 4096-byte inspection

        def reject_422_verbose(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"] or "reasoning_effort" in rec["body"]:
                err = json.dumps(
                    {
                        "detail": [
                            {
                                "type": "extra_forbidden",
                                "msg": f"{padding} Extra inputs are not permitted for reasoning and reasoning_effort",
                            }
                        ]
                    }
                ).encode("utf-8")
                _send_json(handler, 422, err)
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK после 422."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_422_verbose)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            res1 = translator.translate("Verbose 422 test.")
            self.assertFalse(res1.fallback, f"Unexpected fallback: {res1.error}")
            self.assertEqual(res1.text, "OK после 422.")
            self.assertEqual(len(self.state.requests), 2)
            self.assertNotIn("reasoning", self.state.requests[1]["body"])
            self.assertNotIn("reasoning_effort", self.state.requests[1]["body"])

            # Cached on second call: only 1 request needed
            res2 = translator.translate("Second chunk after 422 cache.")
            self.assertFalse(res2.fallback)
            self.assertEqual(len(self.state.requests), 3)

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
        """Simulates Groq rejecting `reasoning` first, then downgrading `reasoning_effort: 'none'` -> `'low'`."""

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
            # Req 0: both keys, compact auto max_tokens
            self.assertIn("reasoning", self.state.requests[0]["body"])
            self.assertEqual(self.state.requests[0]["body"]["reasoning_effort"], "none")
            self.assertEqual(self.state.requests[0]["body"]["max_tokens"], 256)
            # Req 1: reasoning stripped, still trying reasoning_effort="none"
            self.assertNotIn("reasoning", self.state.requests[1]["body"])
            self.assertEqual(self.state.requests[1]["body"]["reasoning_effort"], "none")
            # Req 2: downgraded to "low" (not stripped!) with higher auto max_tokens budget
            self.assertNotIn("reasoning", self.state.requests[2]["body"])
            self.assertEqual(self.state.requests[2]["body"]["reasoning_effort"], "low")
            self.assertEqual(self.state.requests[2]["body"]["max_tokens"], 2048)

            res2 = translator.translate("Second chunk.")
            self.assertFalse(res2.fallback)
            self.assertEqual(res2.text, "OK Groq-style.")
            # Cached rejected `reasoning` + cached `"low"` effort override: only 1 request
            self.assertEqual(len(self.state.requests), 4)
            self.assertNotIn("reasoning", self.state.requests[3]["body"])
            self.assertEqual(self.state.requests[3]["body"]["reasoning_effort"], "low")
            self.assertEqual(self.state.requests[3]["body"]["max_tokens"], 2048)

    def test_http_400_rejects_both_none_and_low_strips_and_caches_rejection(self) -> None:
        """If both `'none'` and `'low'` are rejected (or unknown parameter), strip and cache rejection."""

        def reject_all_efforts(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                _send_json(
                    handler,
                    400,
                    json.dumps({"error": {"message": "property 'reasoning' is unsupported"}}).encode("utf-8"),
                )
                return
            if "reasoning_effort" in rec["body"]:
                val = rec["body"]["reasoning_effort"]
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {"error": {"message": f"Invalid value '{val}' for reasoning_effort"}}
                    ).encode("utf-8"),
                )
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK stripped."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_all_efforts)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            res1 = translator.translate("First chunk.")
            self.assertFalse(res1.fallback)
            self.assertEqual(res1.text, "OK stripped.")
            # Req 0: both -> Req 1: effort="none" -> Req 2: effort="low" -> Req 3: stripped
            self.assertEqual(len(self.state.requests), 4)
            self.assertEqual(self.state.requests[1]["body"]["reasoning_effort"], "none")
            self.assertEqual(self.state.requests[2]["body"]["reasoning_effort"], "low")
            self.assertNotIn("reasoning_effort", self.state.requests[3]["body"])
            self.assertEqual(self.state.requests[3]["body"]["max_tokens"], 2048)

            # Second call uses cached rejection (no override left behind) in 1 request
            res2 = translator.translate("Second chunk.")
            self.assertFalse(res2.fallback)
            self.assertEqual(len(self.state.requests), 5)
            self.assertNotIn("reasoning", self.state.requests[4]["body"])
            self.assertNotIn("reasoning_effort", self.state.requests[4]["body"])
            self.assertEqual(self.state.requests[4]["body"]["max_tokens"], 2048)
            self.assertEqual(translator._effort_overrides, {})

        # Unknown parameter message skips "low" downgrade and strips immediately + caches
        def reject_unknown_effort(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning_effort" in rec["body"]:
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {"error": {"message": "Unknown parameter: 'reasoning_effort'"}}
                    ).encode("utf-8"),
                )
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK unknown."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(reject_unknown_effort)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="none",
        ) as translator:
            r1 = translator.translate("Chunk A.")
            self.assertFalse(r1.fallback)
            self.assertEqual(len(self.state.requests), 2)
            self.assertNotIn("reasoning_effort", self.state.requests[1]["body"])
            self.assertEqual(translator._effort_overrides, {})

            r2 = translator.translate("Chunk B.")
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.state.requests), 3)
            self.assertNotIn("reasoning_effort", self.state.requests[2]["body"])

    def test_overall_wall_clock_deadline_across_retries(self) -> None:
        release = threading.Event()

        def slow_400_then_slow_ok(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                time.sleep(0.22)
                err = json.dumps(
                    {"error": {"message": "property 'reasoning' is unsupported"}}
                ).encode("utf-8")
                _send_json(handler, 400, err)
                return
            release.wait(timeout=1.0)
            try:
                ok = json.dumps(
                    {"choices": [{"message": {"role": "assistant", "content": "Too late"}}]}
                ).encode("utf-8")
                _send_json(handler, 200, ok)
            except OSError:
                pass

        self.state.reset(slow_400_then_slow_ok)
        translator = Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            timeout_s=0.35,
            preserve_original_on_error=True,
        )
        t0 = time.perf_counter()
        try:
            res = translator.translate("Overall deadline test.")
        finally:
            release.set()
            translator.close()
        elapsed = time.perf_counter() - t0

        self.assertTrue(res.fallback)
        self.assertIn("timed out", (res.error or "").lower())
        # Must NOT multiply timeout_s across retries (0.35 * 2 = 0.70s)
        self.assertLess(elapsed, 0.65)

    def test_max_response_bytes_cap_content_length_and_chunked(self) -> None:
        # 1) Content-Length exceeds cap
        def big_cl(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            payload = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "A" * 500}}]}
            ).encode("utf-8")
            _send_json(handler, 200, payload)

        self.state.reset(big_cl)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            max_response_bytes=128,
            preserve_original_on_error=True,
        ) as translator:
            res = translator.translate("Oversized Content-Length test.")
        self.assertTrue(res.fallback)
        self.assertIn("max_response_bytes", res.error or "")

        # 2) Chunked transfer (no Content-Length) exceeds cap and closes connection cleanly
        def big_chunked(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Transfer-Encoding", "chunked")
            handler.end_headers()
            body = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "B" * 500}}]}
            ).encode("utf-8")
            try:
                handler.wfile.write(f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n\r\n")
                handler.wfile.flush()
            except OSError:
                pass

        self.state.reset(big_chunked)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            max_response_bytes=128,
            preserve_original_on_error=True,
        ) as translator:
            res2 = translator.translate("Oversized chunked test.")
            self.assertTrue(res2.fallback)
            self.assertIn("max_response_bytes", res2.error or "")
            # Pool must not retain the truncated connection
            self.assertEqual(translator._pool.idle_count(), 0)

    def test_circuit_breaker_opens_fast_fails_probes_and_resets(self) -> None:
        fail_status = 500

        def flaky(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            if fail_status >= 400:
                _send_json(handler, fail_status, b'{"error": {"message": "upstream down"}}')
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Recovered!"}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(flaky)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_s=0.15,
            preserve_original_on_error=True,
        ) as translator:
            self.assertFalse(translator.circuit_open)
            r1 = translator.translate("Fail 1")
            self.assertTrue(r1.fallback)
            self.assertFalse(translator.circuit_open)

            r2 = translator.translate("Fail 2")
            self.assertTrue(r2.fallback)
            self.assertTrue(translator.circuit_open)
            self.assertEqual(len(self.state.requests), 2)

            # While open: zero HTTP calls, immediate Circuit breaker open error
            r3 = translator.translate("Skipped while open")
            self.assertTrue(r3.fallback)
            self.assertIn("Circuit breaker open:", r3.error or "")
            self.assertEqual(len(self.state.requests), 2)

            # Wait for cooldown -> probe fails -> re-opens circuit
            time.sleep(0.18)
            self.assertFalse(translator.circuit_open)
            r4 = translator.translate("Probe fails")
            self.assertTrue(r4.fallback)
            self.assertEqual(len(self.state.requests), 3)
            self.assertTrue(translator.circuit_open)

            # Wait for cooldown again -> server recovers -> probe succeeds -> resets circuit!
            fail_status = 200
            time.sleep(0.18)
            r5 = translator.translate("Probe succeeds")
            self.assertFalse(r5.fallback)
            self.assertEqual(r5.text, "Recovered!")
            self.assertFalse(translator.circuit_open)
            self.assertEqual(len(self.state.requests), 4)

    def test_circuit_breaker_auth_401_429_and_strict_mode_raises(self) -> None:
        for status_code in (401, 403, 429):
            with self.subTest(status_code=status_code):
                def err_handler(
                    handler: BaseHTTPRequestHandler,
                    _rec: dict[str, Any],
                    code: int = status_code,
                ) -> None:
                    _send_json(handler, code, b'{"error": {"message": "rejected"}}')

                self.state.reset(err_handler)
                with Translator(
                    translator_url=f"{self.base_url}/v1",
                    model="openai/gpt-oss-120b",
                    circuit_breaker_threshold=2,
                    circuit_breaker_cooldown_s=5.0,
                    preserve_original_on_error=False,
                ) as translator:
                    with self.assertRaises(TranslatorError):
                        translator.translate("Attempt 1")
                    with self.assertRaises(TranslatorError):
                        translator.translate("Attempt 2")
                    self.assertTrue(translator.circuit_open)
                    self.assertEqual(len(self.state.requests), 2)

                    # 3rd call raises immediately without hitting server
                    with self.assertRaises(TranslatorError) as ctx:
                        translator.translate("Attempt 3 while open")
                    self.assertIn("Circuit breaker open:", str(ctx.exception))
                    self.assertEqual(len(self.state.requests), 2)

    def test_circuit_breaker_opens_on_transport_errors_and_single_probe_concurrency(self) -> None:
        # 1) Transport errors (connection refused) trip the circuit breaker
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]

        with Translator(
            translator_url=f"http://127.0.0.1:{unused_port}",
            model="openai/gpt-oss-120b",
            timeout_s=0.5,
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_s=5.0,
            preserve_original_on_error=True,
        ) as t_dead:
            t_dead.translate("Fail 1")
            self.assertFalse(t_dead.circuit_open)
            t_dead.translate("Fail 2")
            self.assertTrue(t_dead.circuit_open)
            fast = t_dead.translate("Fast fail")
            self.assertTrue(fast.fallback)
            self.assertIn("Circuit breaker open:", fast.error or "")

        # 2) Concurrent half-open probe allows only 1 in-flight probe while others fast-fail
        probe_entered = threading.Event()
        release_probe = threading.Event()
        should_fail = True

        def gated_handler(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            if should_fail:
                _send_json(handler, 503, b'{"error": {"message": "unavailable"}}')
                return
            probe_entered.set()
            release_probe.wait(timeout=2.0)
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Probe OK"}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(gated_handler)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            circuit_breaker_threshold=1,
            circuit_breaker_cooldown_s=0.1,
            preserve_original_on_error=True,
        ) as translator:
            translator.translate("Trip breaker")
            self.assertTrue(translator.circuit_open)
            should_fail = False
            time.sleep(0.12)

            probe_result: list[TranslationResult] = []
            probe_thread = threading.Thread(
                target=lambda: probe_result.append(translator.translate("Probe call"))
            )
            probe_thread.start()
            self.assertTrue(probe_entered.wait(timeout=2.0))

            # Concurrent caller while probe is in flight must fast-fail without hitting server
            concurrent_res = translator.translate("Concurrent caller")
            self.assertTrue(concurrent_res.fallback)
            self.assertIn("Circuit breaker open:", concurrent_res.error or "")

            release_probe.set()
            probe_thread.join(timeout=2.0)
            self.assertEqual(len(probe_result), 1)
            self.assertFalse(probe_result[0].fallback)
            self.assertEqual(probe_result[0].text, "Probe OK")
            self.assertFalse(translator.circuit_open)
            # Total server hits: 1 failing + 1 probe (concurrent caller did not hit server)
            self.assertEqual(len(self.state.requests), 2)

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

    def test_empty_translator_url_fails_clearly(self) -> None:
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
        self.assertEqual(len(self.state.requests), 1)

    def test_http_200_empty_content_starvation_retries_once_and_succeeds(self) -> None:
        # 1) Auto max_tokens (None): retries once with max_tokens removed
        def starved_auto(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "max_tokens" in rec["body"]:
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning": "Thinking through policy text..." * 20,
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
                _send_json(handler, 200, payload)
                return
            ok = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Переведено после снятия лимита.",
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(starved_auto)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            reasoning_effort="low",
            max_tokens=None,
        ) as translator:
            res = translator.translate("The user switched models and now asks in Russian.")
        self.assertFalse(res.fallback, f"Unexpected fallback: {res.error}")
        self.assertEqual(res.text, "Переведено после снятия лимита.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertEqual(self.state.requests[0]["body"]["max_tokens"], 2048)
        self.assertNotIn("max_tokens", self.state.requests[1]["body"])

        # 2) Explicit max_tokens: retries once with bumped max_tokens = max(4096, prev * 2)
        def starved_explicit(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if rec["body"].get("max_tokens", 0) < 4096:
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "length",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "reasoning_content": "Internal reasoning tokens exhausted budget",
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
                _send_json(handler, 200, payload)
                return
            ok = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Переведено с запасом."},
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(starved_explicit)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            max_tokens=512,
        ) as translator:
            res2 = translator.translate("Explicit budget chunk.")
        self.assertFalse(res2.fallback, f"Unexpected fallback: {res2.error}")
        self.assertEqual(res2.text, "Переведено с запасом.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertEqual(self.state.requests[0]["body"]["max_tokens"], 512)
        self.assertEqual(self.state.requests[1]["body"]["max_tokens"], 4096)

        # 3) Explicit large max_tokens (3000) -> doubles to 6000 even when finish_reason != length
        def starved_large(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if rec["body"].get("max_tokens", 0) < 6000:
                payload = json.dumps(
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning": "Only reasoning emitted",
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
                _send_json(handler, 200, payload)
                return
            ok = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "OK 6000."},
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(starved_large)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            max_tokens=3000,
        ) as translator:
            res3 = translator.translate("Large budget chunk.")
        self.assertFalse(res3.fallback, f"Unexpected fallback: {res3.error}")
        self.assertEqual(res3.text, "OK 6000.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertEqual(self.state.requests[1]["body"]["max_tokens"], 6000)

    def test_empty_content_diagnostic_error_details(self) -> None:
        # Always returns empty content with finish_reason="length" and reasoning (len=1420)
        reasoning_text = "r" * 1420

        def always_starved(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning": reasoning_text,
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, payload)

        self.state.reset(always_starved)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            res = translator.translate("Still starved after retry.")
        self.assertTrue(res.fallback)
        # Initial attempt + 1 retry max
        self.assertEqual(len(self.state.requests), 2)
        self.assertIn(
            "Response translation content is empty (finish_reason=length, reasoning_len=1420)",
            res.error or "",
        )

        # Empty content with reasoning_content and finish_reason="stop"
        def reasoning_content_only(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "x" * 75,
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, payload)

        self.state.reset(reasoning_content_only)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            res2 = translator.translate("Reasoning content only.")
        self.assertTrue(res2.fallback)
        self.assertEqual(len(self.state.requests), 2)
        self.assertIn(
            "Response translation content is empty (finish_reason=stop, reasoning_len=75)",
            res2.error or "",
        )

        # Empty content with finish_reason="content_filter" and no reasoning -> no retry
        def content_filtered(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "content_filter",
                            "message": {"role": "assistant", "content": ""},
                        }
                    ]
                }
            ).encode("utf-8")
            _send_json(handler, 200, payload)

        self.state.reset(content_filtered)
        with Translator(
            translator_url=self.base_url,
            model="openai/gpt-oss-120b",
            preserve_original_on_error=True,
        ) as translator:
            res3 = translator.translate("Content filter test.")
        self.assertTrue(res3.fallback)
        self.assertEqual(len(self.state.requests), 1)
        self.assertIn(
            "Response translation content is empty (finish_reason=content_filter)",
            res3.error or "",
        )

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

    def test_gemini_openai_compat_hardening_and_minimal_effort_downgrade(self) -> None:
        # 1) generativelanguage.googleapis.com omits top-level "reasoning" in "auto" mode
        t_google = Translator(
            translator_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.5-flash-lite",
            reasoning_effort="none",
        )
        payload = t_google.build_payload("Checking Gemini OpenAI-compat endpoint.")
        self.assertEqual(payload.get("reasoning_effort"), "none")
        self.assertNotIn("reasoning", payload)

        # Explicit reasoning_disabled_mode="both" still honors user request
        t_google_both = Translator(
            translator_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-2.5-flash-lite",
            reasoning_effort="none",
            reasoning_disabled_mode="both",
        )
        payload_both = t_google_both.build_payload("Explicit both mode.")
        self.assertEqual(payload_both.get("reasoning_effort"), "none")
        self.assertEqual(payload_both.get("reasoning"), {"enabled": False})

        # 2) "Unknown name" error hint strips rejected reasoning parameters cleanly
        def google_unknown_name(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {
                            "error": {
                                "message": 'Invalid JSON payload received. Unknown name "reasoning": Cannot find field.'
                            }
                        }
                    ).encode("utf-8"),
                )
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK Google unknown name."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(google_unknown_name)
        with Translator(
            translator_url=self.base_url,
            model="gemini-2.5-flash-lite",
            reasoning_effort="none",
        ) as translator:
            r_unk = translator.translate("Test unknown name stripping.")
        self.assertFalse(r_unk.fallback, f"Unexpected fallback: {r_unk.error}")
        self.assertEqual(r_unk.text, "OK Google unknown name.")
        self.assertEqual(len(self.state.requests), 2)
        self.assertNotIn("reasoning", self.state.requests[1]["body"])
        self.assertEqual(self.state.requests[1]["body"]["reasoning_effort"], "none")

        # 3) Gemini 3.x model downgrades "none" -> "minimal" (and caches), or -> "low" if minimal rejected
        def gemini3_accepts_minimal(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {"error": {"message": 'Unknown name "reasoning": Cannot find field.'}}
                    ).encode("utf-8"),
                )
                return
            if rec["body"].get("reasoning_effort") == "none":
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {
                            "error": {
                                "message": "Invalid reasoning_effort 'none' for Gemini 3 model"
                            }
                        }
                    ).encode("utf-8"),
                )
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK Gemini 3 minimal."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(gemini3_accepts_minimal)
        with Translator(
            translator_url=self.base_url,
            model="gemini-3.1-flash-lite",
            reasoning_effort="none",
        ) as translator:
            r1 = translator.translate("First Gemini 3 chunk.")
            self.assertFalse(r1.fallback, f"Unexpected fallback: {r1.error}")
            self.assertEqual(r1.text, "OK Gemini 3 minimal.")
            self.assertEqual(len(self.state.requests), 3)
            self.assertEqual(self.state.requests[2]["body"]["reasoning_effort"], "minimal")
            self.assertEqual(self.state.requests[2]["body"]["max_tokens"], 2048)

            # Second chunk uses cached "minimal" override in 1 request
            r2 = translator.translate("Second Gemini 3 chunk.")
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.state.requests), 4)
            self.assertEqual(self.state.requests[3]["body"]["reasoning_effort"], "minimal")

        # 4) If "minimal" is also rejected on Gemini 3.x, downgrades "none" -> "minimal" -> "low"
        def gemini3_needs_low(handler: BaseHTTPRequestHandler, rec: dict[str, Any]) -> None:
            if "reasoning" in rec["body"]:
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {"error": {"message": 'Unknown name "reasoning": Cannot find field.'}}
                    ).encode("utf-8"),
                )
                return
            if rec["body"].get("reasoning_effort") in ("none", "minimal"):
                _send_json(
                    handler,
                    400,
                    json.dumps(
                        {"error": {"message": "reasoning_effort must be low, medium, or high"}}
                    ).encode("utf-8"),
                )
                return
            ok = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "OK Gemini 3 low."}}]}
            ).encode("utf-8")
            _send_json(handler, 200, ok)

        self.state.reset(gemini3_needs_low)
        with Translator(
            translator_url=self.base_url,
            model="google/gemini-3.1-pro",
            reasoning_effort="none",
        ) as translator:
            r3 = translator.translate("Needs low downgrade.")
            self.assertFalse(r3.fallback, f"Unexpected fallback: {r3.error}")
            self.assertEqual(r3.text, "OK Gemini 3 low.")
            self.assertEqual(len(self.state.requests), 4)
            self.assertEqual(self.state.requests[1]["body"]["reasoning_effort"], "none")
            self.assertEqual(self.state.requests[2]["body"]["reasoning_effort"], "minimal")
            self.assertEqual(self.state.requests[3]["body"]["reasoning_effort"], "low")

    def test_http_402_payment_required_trips_circuit_breaker_immediately(self) -> None:
        self.assertTrue(is_circuit_breaker_status(402))

        def payment_required(handler: BaseHTTPRequestHandler, _rec: dict[str, Any]) -> None:
            _send_json(
                handler,
                402,
                json.dumps({"error": {"message": "Insufficient credits"}}).encode("utf-8"),
            )

        self.state.reset(payment_required)
        with Translator(
            translator_url=f"{self.base_url}/v1",
            model="openai/gpt-oss-120b",
            circuit_breaker_threshold=5,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            r1 = translator.translate("First chunk hits 402.")
            self.assertTrue(r1.fallback)
            self.assertIn("402", r1.error or "")
            self.assertTrue(translator.circuit_open)
            remaining = translator._cb_open_until - time.monotonic()
            self.assertGreater(remaining, DEFAULT_PAYMENT_COOLDOWN_S - 10.0)

            # Second call must fast-fail without hitting server
            r2 = translator.translate("Second chunk fast-fails.")
            self.assertTrue(r2.fallback)
            self.assertIn("Circuit breaker open:", r2.error or "")
            self.assertEqual(len(self.state.requests), 1)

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


if __name__ == "__main__":
    unittest.main()
