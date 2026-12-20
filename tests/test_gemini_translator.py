"""Unit tests for thinking_to.gemini_translator using local ThreadingHTTPServer."""

from __future__ import annotations

import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from thinking_to.gemini_translator import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_URL,
    GeminiConfig,
    GeminiTranslator,
    normalize_gemini_url,
)
from thinking_to.http_transport import (
    DEFAULT_PAYMENT_COOLDOWN_S,
    is_circuit_breaker_status,
)
from thinking_to.translator import TranslatorError


class _MockGeminiServer:
    """Local HTTP/1.1 keep-alive mock server emulating Gemini :generateContent."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.connection_ids: list[int] = []
        self.custom_handler: Optional[
            Callable[
                [dict[str, Any], str, dict[str, str]],
                tuple[int, bytes, Optional[dict[str, str]]],
            ]
        ] = None
        self.delay_s: float = 0.0
        self.status_code: int = 200
        self.error_body: bytes = b'{"error": {"message": "error"}}'
        state = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                parsed = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                state.requests.append(
                    {
                        "path": self.path,
                        "headers": hdrs,
                        "body": parsed,
                    }
                )
                state.connection_ids.append(id(self.connection))

                if state.delay_s > 0:
                    time.sleep(state.delay_s)

                extra_headers: Optional[dict[str, str]] = None
                if state.custom_handler is not None:
                    code, payload_bytes, extra_headers = state.custom_handler(
                        parsed, self.path, hdrs
                    )
                elif state.status_code != 200:
                    code = state.status_code
                    payload_bytes = state.error_body
                else:
                    code = 200
                    user_text = parsed["contents"][0]["parts"][0]["text"]
                    if "<text>\n" in user_text and user_text.endswith("\n</text>"):
                        inner = user_text.rsplit("<text>\n", 1)[1][: -len("\n</text>")]
                    else:
                        inner = user_text
                    payload_bytes = json.dumps(
                        {
                            "candidates": [
                                {
                                    "finishReason": "STOP",
                                    "content": {
                                        "role": "model",
                                        "parts": [{"text": f"[GEMINI] {inner}"}],
                                    },
                                }
                            ],
                            "usageMetadata": {
                                "promptTokenCount": 20,
                                "candidatesTokenCount": 12,
                                "totalTokenCount": 32,
                            },
                        }
                    ).encode("utf-8")

                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload_bytes)))
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self.v1beta_url = f"http://{host}:{port}/v1beta"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reset(self) -> None:
        self.requests.clear()
        self.connection_ids.clear()
        self.custom_handler = None
        self.delay_s = 0.0
        self.status_code = 200
        self.error_body = b'{"error": {"message": "error"}}'

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestGeminiHelpers(unittest.TestCase):
    def test_defaults_and_normalize_gemini_url(self) -> None:
        self.assertEqual(
            DEFAULT_GEMINI_URL, "https://generativelanguage.googleapis.com/v1beta"
        )
        self.assertEqual(DEFAULT_GEMINI_MODEL, "gemini-3.1-flash-lite")

        # Empty URL -> DEFAULT_GEMINI_URL + /models/{model}:generateContent
        self.assertEqual(
            normalize_gemini_url("", "gemini-3.1-flash-lite"),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent",
        )
        # Leading models/ prefix stripped
        self.assertEqual(
            normalize_gemini_url("", "models/gemini-2.5-flash-lite"),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        )
        # Versioned base URLs
        self.assertEqual(
            normalize_gemini_url(
                "https://generativelanguage.googleapis.com/v1beta/",
                "gemini-2.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        )
        self.assertEqual(
            normalize_gemini_url(
                "https://generativelanguage.googleapis.com/v1",
                "gemini-2.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash-lite:generateContent",
        )
        # Bare host appends /v1beta
        self.assertEqual(
            normalize_gemini_url(
                "https://generativelanguage.googleapis.com",
                "gemini-2.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        )
        self.assertEqual(
            normalize_gemini_url(
                "https://generativelanguage.googleapis.com/",
                "gemini-2.5-flash-lite",
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        )
        # Custom proxy base
        self.assertEqual(
            normalize_gemini_url(
                "https://proxy.example.com/gemini",
                "gemini-2.5-flash-lite",
            ),
            "https://proxy.example.com/gemini/models/gemini-2.5-flash-lite:generateContent",
        )
        # Path ending with /models
        self.assertEqual(
            normalize_gemini_url(
                "https://proxy.example.com/v1beta/models",
                "gemini-2.5-flash-lite",
            ),
            "https://proxy.example.com/v1beta/models/gemini-2.5-flash-lite:generateContent",
        )
        # Full :generateContent URL kept as-is
        full_url = "https://proxy.example.com/custom/models/gemini-2.5-flash-lite:generateContent"
        self.assertEqual(
            normalize_gemini_url(full_url, "gemini-2.5-flash-lite"),
            full_url,
        )

        # Empty model or models/ only raises ValueError
        for bad_model in ("", "   ", "models/", "models/   "):
            with self.assertRaises(ValueError):
                normalize_gemini_url(DEFAULT_GEMINI_URL, bad_model)

        # Invalid URLs raise ValueError
        for bad_url in ("ftp://generativelanguage.googleapis.com/v1beta", "not-a-url", "https://"):
            with self.assertRaises(ValueError):
                normalize_gemini_url(bad_url, "gemini-2.5-flash-lite")

    def test_config_hides_api_key_in_repr(self) -> None:
        secret = "AIzaSySuperSecretGeminiKey12345"
        cfg = GeminiConfig(
            translator_url=DEFAULT_GEMINI_URL,
            model=DEFAULT_GEMINI_MODEL,
            api_key=secret,
            target_language="ru",
        )
        self.assertNotIn(secret, repr(cfg))
        self.assertEqual(cfg.model, DEFAULT_GEMINI_MODEL)
        self.assertEqual(cfg.temperature, 0.1)
        self.assertEqual(cfg.reasoning_effort, "none")


class TestGeminiTranslator(unittest.TestCase):
    server: _MockGeminiServer

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockGeminiServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def setUp(self) -> None:
        self.server.reset()

    def test_native_generate_content_header_auth_and_thinking_budget_zero(self) -> None:
        api_key = "AIzaTestKey-25-FlashLite"
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key=api_key,
            target_language="ru",
        ) as translator:
            res = translator.translate(
                "Inspecting `settings.py` now.",
                context="Previous reasoning step.",
                in_code_fence=True,
            )

        self.assertFalse(res.fallback)
        self.assertFalse(res.skipped)
        self.assertEqual(res.text, "[GEMINI] Inspecting `settings.py` now.")
        self.assertEqual(res.model, "gemini-2.5-flash-lite")
        self.assertEqual(res.target_language, "ru")

        self.assertEqual(len(self.server.requests), 1)
        req = self.server.requests[0]
        self.assertEqual(
            req["path"], "/v1beta/models/gemini-2.5-flash-lite:generateContent"
        )
        # Strictly header auth; never ?key= in URL
        self.assertNotIn("key=", req["path"])
        self.assertEqual(req["headers"].get("x-goog-api-key"), api_key)
        self.assertNotIn("authorization", req["headers"])

        body = req["body"]
        sys_text = body["systemInstruction"]["parts"][0]["text"]
        user_text = body["contents"][0]["parts"][0]["text"]
        self.assertEqual(body["contents"][0]["role"], "user")
        self.assertIn("<context>", sys_text)
        self.assertIn("open fenced code block", sys_text)
        self.assertIn("<context>\nPrevious reasoning step.\n</context>", user_text)
        self.assertIn("<text>\nInspecting `settings.py` now.\n</text>", user_text)

        gen_cfg = body["generationConfig"]
        self.assertEqual(gen_cfg["temperature"], 0.1)
        self.assertEqual(gen_cfg["thinkingConfig"], {"thinkingBudget": 0})
        self.assertNotIn("thinkingLevel", gen_cfg["thinkingConfig"])
        # Compact auto maxOutputTokens when thinkingBudget == 0
        self.assertEqual(gen_cfg["maxOutputTokens"], 256)

    def test_gemini_3_uses_thinking_level_minimal_and_older_models_omit_thinking_config(
        self,
    ) -> None:
        # Gemini 3.1 Flash-Lite -> thinkingLevel: "MINIMAL", NEVER thinkingBudget
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key="AIzaTestKey-31",
            target_language="ru",
            reasoning_effort="none",
        ) as t3:
            res = t3.translate("Checking Gemini 3.1 thinkingLevel.")
        self.assertFalse(res.fallback)
        gen3 = self.server.requests[-1]["body"]["generationConfig"]
        self.assertEqual(gen3["thinkingConfig"], {"thinkingLevel": "MINIMAL"})
        self.assertNotIn("thinkingBudget", gen3["thinkingConfig"])
        # Thinking is active on 3.x (cannot be disabled to 0) -> larger auto maxOutputTokens
        self.assertEqual(gen3["maxOutputTokens"], 2048)

        # Gemini 3.x with explicit effort levels
        for effort, expected_level in (
            ("low", "LOW"),
            ("medium", "MEDIUM"),
            ("high", "HIGH"),
        ):
            payload = GeminiTranslator(
                model="gemini-3.1-flash-lite",
                reasoning_effort=effort,
                target_language="ru",
            ).build_payload("Sample text")
            self.assertEqual(
                payload["generationConfig"]["thinkingConfig"],
                {"thinkingLevel": expected_level},
            )

        # Older non-thinking models omit thinkingConfig
        for old_model in (
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-2.0-flash-latest",
            "gemini-1.5-pro-latest",
        ):
            payload = GeminiTranslator(
                model=old_model,
                reasoning_effort="none",
                target_language="ru",
            ).build_payload("Sample text")
            self.assertNotIn("thinkingConfig", payload["generationConfig"])
            self.assertEqual(payload["generationConfig"]["maxOutputTokens"], 256)

        # -latest aliases (e.g. gemini-flash-lite-latest) use thinkingLevel: "MINIMAL"
        for alias_model in (
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
            "gemini-pro-latest",
            "models/gemini-flash-lite-latest",
        ):
            with self.subTest(alias_model=alias_model):
                payload_alias = GeminiTranslator(
                    model=alias_model,
                    reasoning_effort="none",
                    target_language="et",
                ).build_payload("Sample text for latest alias.")
                self.assertEqual(
                    payload_alias["generationConfig"]["thinkingConfig"],
                    {"thinkingLevel": "MINIMAL"},
                )
                self.assertEqual(
                    payload_alias["generationConfig"]["maxOutputTokens"], 2048
                )
                sys_prompt = payload_alias["systemInstruction"]["parts"][0]["text"]
                self.assertIn("Estonian (et)", sys_prompt)

        # max_tokens == 0 omits maxOutputTokens
        payload_no_cap = GeminiTranslator(
            model="gemini-2.5-flash-lite",
            max_tokens=0,
            target_language="ru",
        ).build_payload("Sample text")
        self.assertNotIn("maxOutputTokens", payload_no_cap["generationConfig"])

    def test_skips_thought_parts_and_strips_echoed_outer_text_tag(self) -> None:
        def with_thought_parts(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            resp = json.dumps(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "Internal hidden chain of thought", "thought": True},
                                    {"text": "<text>\nПервая часть. "},
                                    {"text": "More hidden thought", "thought": True},
                                    {"text": "Вторая часть.\n</text>"},
                                ],
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            return 200, resp, None

        self.server.custom_handler = with_thought_parts
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key="AIzaKey-Thoughts",
            target_language="ru",
        ) as translator:
            res = translator.translate("First part. Second part.")

        self.assertFalse(res.fallback)
        self.assertEqual(res.text, "Первая часть. Вторая часть.")
        self.assertNotIn("Internal hidden", res.text)
        self.assertNotIn("More hidden", res.text)

    def test_http_400_thinking_config_rejected_retries_once_and_caches(self) -> None:
        def reject_thinking_budget_zero(
            body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            gen = body.get("generationConfig", {})
            if "thinkingConfig" in gen:
                err = json.dumps(
                    {
                        "error": {
                            "code": 400,
                            "message": "Budget 0 is invalid. This model only works in thinking mode.",
                            "status": "INVALID_ARGUMENT",
                        }
                    }
                ).encode("utf-8")
                return 400, err, None
            ok = json.dumps(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Перевод без thinkingConfig."}],
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            return 200, ok, None

        self.server.custom_handler = reject_thinking_budget_zero
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-pro",
            api_key="AIzaKey-Pro",
            target_language="ru",
        ) as translator:
            # First call: 400 on thinkingConfig -> retries without thinkingConfig & expands auto maxOutputTokens
            r1 = translator.translate("First chunk for 2.5-pro.")
            self.assertFalse(r1.fallback, f"Unexpected error: {r1.error}")
            self.assertEqual(r1.text, "Перевод без thinkingConfig.")
            self.assertEqual(len(self.server.requests), 2)
            self.assertIn("thinkingConfig", self.server.requests[0]["body"]["generationConfig"])
            self.assertEqual(
                self.server.requests[0]["body"]["generationConfig"]["maxOutputTokens"], 256
            )
            self.assertNotIn("thinkingConfig", self.server.requests[1]["body"]["generationConfig"])
            self.assertEqual(
                self.server.requests[1]["body"]["generationConfig"]["maxOutputTokens"], 2048
            )

            # Second call: cached per (endpoint, model) -> only 1 HTTP request!
            r2 = translator.translate("Second chunk uses cache.")
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.server.requests), 3)
            self.assertNotIn("thinkingConfig", self.server.requests[2]["body"]["generationConfig"])
            self.assertFalse(translator.circuit_open)

    def test_max_tokens_empty_content_retries_once_and_logs_diagnostics_if_still_empty(
        self,
    ) -> None:
        # Case 1: starved on first attempt (MAX_TOKENS + thoughtsTokenCount), succeeds on retry with maxOutputTokens removed
        def starved_then_ok(
            body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            if "maxOutputTokens" in body.get("generationConfig", {}):
                starved = json.dumps(
                    {
                        "candidates": [
                            {
                                "finishReason": "MAX_TOKENS",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "thinking...", "thought": True}],
                                },
                            }
                        ],
                        "usageMetadata": {"thoughtsTokenCount": 512},
                    }
                ).encode("utf-8")
                return 200, starved, None
            ok = json.dumps(
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Успешный перевод после retry."}],
                            },
                        }
                    ]
                }
            ).encode("utf-8")
            return 200, ok, None

        self.server.custom_handler = starved_then_ok
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key="AIzaKey-Starved",
            target_language="ru",
        ) as translator:
            r1 = translator.translate("Short starved chunk.")
        self.assertFalse(r1.fallback, f"Unexpected fallback: {r1.error}")
        self.assertEqual(r1.text, "Успешный перевод после retry.")
        self.assertEqual(len(self.server.requests), 2)
        self.assertIn("maxOutputTokens", self.server.requests[0]["body"]["generationConfig"])
        self.assertNotIn("maxOutputTokens", self.server.requests[1]["body"]["generationConfig"])

        # Case 2: still empty after retry -> fails open with finishReason & thoughtsTokenCount, no CB trip
        self.server.reset()

        def always_starved(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            starved = json.dumps(
                {
                    "candidates": [
                        {
                            "finishReason": "MAX_TOKENS",
                            "content": {
                                "role": "model",
                                "parts": [{"text": "still thinking", "thought": True}],
                            },
                        }
                    ],
                    "usageMetadata": {"thoughtsTokenCount": 1024},
                }
            ).encode("utf-8")
            return 200, starved, None

        self.server.custom_handler = always_starved
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key="AIzaKey-AlwaysStarved",
            target_language="ru",
            circuit_breaker_threshold=1,
        ) as translator:
            r2 = translator.translate("Always starved.")
            self.assertTrue(r2.fallback)
            self.assertEqual(r2.text, "Always starved.")
            self.assertEqual(len(self.server.requests), 2)
            self.assertIn("finishReason=MAX_TOKENS", r2.error or "")
            self.assertIn("thoughtsTokenCount=1024", r2.error or "")
            self.assertFalse(translator.circuit_open)

    def test_prompt_feedback_block_and_safety_finish_fail_open_without_circuit_trip(
        self,
    ) -> None:
        # 1) promptFeedback.blockReason with empty candidates
        def blocked_prompt(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            return (
                200,
                json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode("utf-8"),
                None,
            )

        self.server.custom_handler = blocked_prompt
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key="AIzaKey-Block",
            target_language="ru",
            circuit_breaker_threshold=1,
        ) as translator:
            r1 = translator.translate("Blocked prompt text.")
            self.assertTrue(r1.fallback)
            self.assertEqual(r1.text, "Blocked prompt text.")
            self.assertIn("blockReason=SAFETY", r1.error or "")
            self.assertFalse(translator.circuit_open)
            self.assertEqual(len(self.server.requests), 1)

        # 2) candidate finishReason=SAFETY with no text
        self.server.reset()

        def safety_candidate(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            return (
                200,
                json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode("utf-8"),
                None,
            )

        self.server.custom_handler = safety_candidate
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key="AIzaKey-Safety",
            target_language="ru",
            circuit_breaker_threshold=1,
        ) as translator:
            r2 = translator.translate("Safety filtered text.")
            self.assertTrue(r2.fallback)
            self.assertIn("finishReason=SAFETY", r2.error or "")
            self.assertFalse(translator.circuit_open)
            self.assertEqual(len(self.server.requests), 1)

        # 3) Unrelated HTTP 400 fails open without tripping circuit breaker
        self.server.reset()
        self.server.status_code = 400
        self.server.error_body = b'{"error": {"message": "Invalid argument: bad field"}}'
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.0-flash",
            api_key="AIzaKey-400",
            target_language="ru",
            circuit_breaker_threshold=1,
        ) as translator:
            r3 = translator.translate("Bad request.")
            self.assertTrue(r3.fallback)
            self.assertIn("400", r3.error or "")
            self.assertFalse(translator.circuit_open)

    def test_half_open_probe_released_on_http_400_and_safety_block(self) -> None:
        # 1) Half-open probe hitting HTTP 400 releases probe slot so next request succeeds
        call_count = 0

        def fail_503_then_400_then_200(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return 503, b'{"error": {"message": "Service unavailable"}}', None
            if call_count == 2:
                return 400, b'{"error": {"message": "Invalid argument: bad field"}}', None
            return (
                200,
                json.dumps(
                    {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "Восстановлено после 400."}],
                                },
                            }
                        ]
                    }
                ).encode("utf-8"),
                None,
            )

        self.server.custom_handler = fail_503_then_400_then_200
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.0-flash",
            api_key="AIzaProbe400",
            target_language="ru",
            circuit_breaker_threshold=1,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            # Trip breaker via 503
            r1 = translator.translate("Trip breaker.")
            self.assertTrue(r1.fallback)
            self.assertTrue(translator.circuit_open)

            # Expire cooldown so next request runs as half-open probe
            translator._cb_open_until = time.monotonic() - 1.0
            r2 = translator.translate("Half-open probe hits 400.")
            self.assertTrue(r2.fallback)
            self.assertIn("400", r2.error or "")
            self.assertFalse(translator._circuit_breaker._probe_in_flight)

            # Next request must NOT be stuck with "probe in progress" and succeeds
            r3 = translator.translate("Recovered after 400 probe.")
            self.assertFalse(r3.fallback, f"Unexpected fallback: {r3.error}")
            self.assertEqual(r3.text, "Восстановлено после 400.")
            self.assertFalse(translator.circuit_open)
            self.assertEqual(len(self.server.requests), 3)

        # 2) Half-open probe hitting safety block releases probe slot so next request succeeds
        self.server.reset()
        safety_calls = 0

        def fail_503_then_safety_then_200(
            _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
        ) -> tuple[int, bytes, Optional[dict[str, str]]]:
            nonlocal safety_calls
            safety_calls += 1
            if safety_calls == 1:
                return 503, b'{"error": {"message": "Service unavailable"}}', None
            if safety_calls == 2:
                return (
                    200,
                    json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode(
                        "utf-8"
                    ),
                    None,
                )
            return (
                200,
                json.dumps(
                    {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "Восстановлено после SAFETY."}],
                                },
                            }
                        ]
                    }
                ).encode("utf-8"),
                None,
            )

        self.server.custom_handler = fail_503_then_safety_then_200
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key="AIzaProbeSafety",
            target_language="ru",
            circuit_breaker_threshold=1,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            r1 = translator.translate("Trip breaker.")
            self.assertTrue(r1.fallback)
            self.assertTrue(translator.circuit_open)

            translator._cb_open_until = time.monotonic() - 1.0
            r2 = translator.translate("Half-open probe hits safety block.")
            self.assertTrue(r2.fallback)
            self.assertIn("blockReason=SAFETY", r2.error or "")
            self.assertFalse(translator._circuit_breaker._probe_in_flight)

            r3 = translator.translate("Recovered after safety probe.")
            self.assertFalse(r3.fallback, f"Unexpected fallback: {r3.error}")
            self.assertEqual(r3.text, "Восстановлено после SAFETY.")
            self.assertFalse(translator.circuit_open)
            self.assertEqual(len(self.server.requests), 3)

    def test_http_402_payment_required_trips_circuit_breaker_immediately(self) -> None:
        self.assertTrue(is_circuit_breaker_status(402))
        secret = "AIzaDepletedCreditsKey402"
        self.server.status_code = 402
        self.server.error_body = (
            f'{{"error": {{"message": "Credits depleted for {secret}"}}}}'.encode("utf-8")
        )
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-3.1-flash-lite",
            api_key=secret,
            target_language="ru",
            circuit_breaker_threshold=5,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            r1 = translator.translate("First 402 trips immediately.")
            self.assertTrue(r1.fallback)
            self.assertIn("402", r1.error or "")
            self.assertNotIn(secret, r1.error or "")
            self.assertIn("***", r1.error or "")
            self.assertTrue(translator.circuit_open)
            remaining = translator._cb_open_until - time.monotonic()
            self.assertGreater(remaining, DEFAULT_PAYMENT_COOLDOWN_S - 10.0)

            # Second request fast-fails without hitting server
            r2 = translator.translate("Fast fail after 402.")
            self.assertTrue(r2.fallback)
            self.assertIn("Circuit breaker open:", r2.error or "")
            self.assertEqual(len(self.server.requests), 1)

    def test_cross_origin_redirect_strips_x_goog_api_key_header(self) -> None:
        server2 = _MockGeminiServer()
        try:
            def redirect_cross_origin(
                _body: dict[str, Any], _path: str, _hdrs: dict[str, str]
            ) -> tuple[int, bytes, Optional[dict[str, str]]]:
                return (
                    308,
                    b"",
                    {
                        "Location": f"{server2.v1beta_url}/models/gemini-2.5-flash-lite:generateContent"
                    },
                )

            self.server.custom_handler = redirect_cross_origin
            with GeminiTranslator(
                translator_url=self.server.v1beta_url,
                model="gemini-2.5-flash-lite",
                api_key="AIzaSecretCrossOriginKey",
                target_language="ru",
            ) as translator:
                res = translator.translate("Cross-origin redirect test.")

            self.assertFalse(res.fallback, f"Unexpected error: {res.error}")
            self.assertEqual(len(self.server.requests), 1)
            self.assertEqual(len(server2.requests), 1)
            self.assertEqual(
                self.server.requests[0]["headers"].get("x-goog-api-key"),
                "AIzaSecretCrossOriginKey",
            )
            self.assertNotIn("x-goog-api-key", server2.requests[0]["headers"])
        finally:
            server2.close()

    def test_api_key_scrubbed_from_errors_and_circuit_breaker_trips_on_auth_and_5xx(
        self,
    ) -> None:
        secret = "AIzaVerySensitiveSecret999"
        self.server.status_code = 403
        self.server.error_body = f'{{"error": {{"message": "Key {secret} is invalid"}}}}'.encode(
            "utf-8"
        )
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key=secret,
            target_language="ru",
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            r1 = translator.translate("First 403.")
            self.assertTrue(r1.fallback)
            self.assertNotIn(secret, r1.error or "")
            self.assertIn("***", r1.error or "")
            self.assertFalse(translator.circuit_open)

            r2 = translator.translate("Second 403 trips breaker.")
            self.assertTrue(r2.fallback)
            self.assertNotIn(secret, r2.error or "")
            self.assertTrue(translator.circuit_open)

            # Fast-fails while open without hitting server
            r3 = translator.translate("Fast fail while open.")
            self.assertTrue(r3.fallback)
            self.assertIn("Circuit breaker open:", r3.error or "")
            self.assertNotIn(secret, r3.error or "")
            self.assertEqual(len(self.server.requests), 2)

        # Missing API key fails open or raises cleanly
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key="",
            target_language="ru",
            preserve_original_on_error=False,
        ) as strict_no_key:
            with self.assertRaises(TranslatorError) as ctx:
                strict_no_key.translate("Missing key test.")
            self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_keep_alive_connection_reuse_and_blank_skip(self) -> None:
        with GeminiTranslator(
            translator_url=self.server.v1beta_url,
            model="gemini-2.5-flash-lite",
            api_key="AIzaKeepAliveKey",
            target_language="ru",
        ) as translator:
            blank = translator.translate("   \n\t ")
            self.assertTrue(blank.skipped)
            self.assertFalse(blank.fallback)
            self.assertEqual(len(self.server.requests), 0)

            r1 = translator.translate("First keep-alive chunk.")
            r2 = translator.translate("Second keep-alive chunk.")
            self.assertFalse(r1.fallback)
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.server.requests), 2)
            self.assertEqual(
                self.server.connection_ids[0],
                self.server.connection_ids[1],
                "Keep-alive should reuse the same HTTP/1.1 connection",
            )
            self.assertEqual(translator._pool.idle_count(), 1)
        self.assertEqual(translator._pool.idle_count(), 0)

    def test_timeout_and_transport_error_trip_circuit_breaker(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            unused_port = sock.getsockname()[1]

        with GeminiTranslator(
            translator_url=f"http://127.0.0.1:{unused_port}/v1beta",
            model="gemini-2.5-flash-lite",
            api_key="AIzaClosedPortKey",
            target_language="ru",
            timeout_s=0.5,
            circuit_breaker_threshold=1,
            circuit_breaker_cooldown_s=30.0,
        ) as translator:
            res = translator.translate("Closed port test.")
            self.assertTrue(res.fallback)
            self.assertTrue(translator.circuit_open)


if __name__ == "__main__":
    unittest.main()
