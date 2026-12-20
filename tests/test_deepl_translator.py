"""Unit tests for thinking_to.deepl_translator using local ThreadingHTTPServer."""

from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional
from unittest import mock

from thinking_to.code_mask import KEEP_TAG
from thinking_to.deepl_translator import (
    DEFAULT_DEEPL_FREE_URL,
    DEFAULT_DEEPL_PRO_URL,
    DEFAULT_DEEPL_QUOTA_COOLDOWN_S,
    DeepLConfig,
    DeepLTranslator,
    is_deepl_free_key,
    normalize_deepl_target_lang,
    normalize_deepl_url,
)
from thinking_to.http_transport import (
    DEFAULT_PAYMENT_COOLDOWN_S,
    HttpResponse,
    is_circuit_breaker_status,
)
from thinking_to.translator import TranslatorError


class _MockDeepLServer:
    """Local HTTP/1.1 keep-alive mock server emulating DeepL /v2/translate."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.connection_ids: list[int] = []
        self.custom_handler: Optional[
            Callable[[dict[str, Any], str, dict[str, str]], tuple[int, bytes]]
        ] = None
        self.delay_s: float = 0.0
        self.status_code: int = 200
        self.error_body: bytes = b'{"message": "error"}'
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

                if state.custom_handler is not None:
                    code, payload_bytes = state.custom_handler(parsed, self.path, hdrs)
                elif state.status_code != 200:
                    code = state.status_code
                    payload_bytes = state.error_body
                else:
                    code = 200
                    src = parsed["text"][0]
                    target_lang = parsed["target_lang"]
                    # Preserve <keep>K#</keep> tags and prefix prose to simulate translation
                    translated = f"[{target_lang}] {src}"
                    payload_bytes = json.dumps(
                        {"translations": [{"detected_source_language": "EN", "text": translated}]}
                    ).encode("utf-8")

                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}"
        self.v2_url = f"http://{host}:{port}/v2"
        self.translate_url = f"http://{host}:{port}/v2/translate"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def reset(self) -> None:
        self.requests.clear()
        self.connection_ids.clear()
        self.custom_handler = None
        self.delay_s = 0.0
        self.status_code = 200
        self.error_body = b'{"message": "error"}'

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestDeepLHelpers(unittest.TestCase):
    def test_is_deepl_free_key(self) -> None:
        self.assertTrue(is_deepl_free_key("12345678-abcd-ef00:fx"))
        self.assertTrue(is_deepl_free_key("  abc:fx  "))
        self.assertFalse(is_deepl_free_key("12345678-abcd-ef00"))
        self.assertFalse(is_deepl_free_key(""))

    def test_normalize_deepl_url_free_pro_and_paths(self) -> None:
        # Empty URL auto-selects Free vs Pro from api_key
        self.assertEqual(normalize_deepl_url("", api_key=""), DEFAULT_DEEPL_FREE_URL)
        self.assertEqual(
            normalize_deepl_url("", api_key="abc-123:fx"),
            DEFAULT_DEEPL_FREE_URL,
        )
        self.assertEqual(
            normalize_deepl_url("", api_key="abc-123-pro"),
            DEFAULT_DEEPL_PRO_URL,
        )

        # Path normalization rules
        self.assertEqual(
            normalize_deepl_url("https://api-free.deepl.com"),
            "https://api-free.deepl.com/v2/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://api-free.deepl.com/"),
            "https://api-free.deepl.com/v2/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://api.deepl.com/v2"),
            "https://api.deepl.com/v2/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://api.deepl.com/v2/"),
            "https://api.deepl.com/v2/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://api.deepl.com/v3"),
            "https://api.deepl.com/v3/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://api.deepl.com/v2/translate"),
            "https://api.deepl.com/v2/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://proxy.example.com/deepl/translate"),
            "https://proxy.example.com/deepl/translate",
        )
        self.assertEqual(
            normalize_deepl_url("https://proxy.example.com/deepl/custom"),
            "https://proxy.example.com/deepl/custom/translate",
        )

        # Invalid URLs raise ValueError
        for bad in ("ftp://api.deepl.com/v2", "not-a-url", "https://"):
            with self.assertRaises(ValueError):
                normalize_deepl_url(bad)

    def test_normalize_deepl_target_lang(self) -> None:
        cases = {
            "en": "EN-US",
            "en-US": "EN-US",
            "en_us": "EN-US",
            "en-GB": "EN-GB",
            "en_gb": "EN-GB",
            "pt": "PT-PT",
            "pt-PT": "PT-PT",
            "pt-BR": "PT-BR",
            "pt_br": "PT-BR",
            "zh": "ZH-HANS",
            "zh-CN": "ZH-HANS",
            "zh-Hans": "ZH-HANS",
            "zh-TW": "ZH-HANT",
            "zh-HK": "ZH-HANT",
            "zh-Hant": "ZH-HANT",
            "no": "NB",
            "nb": "NB",
            "ru": "RU",
            "ru-RU": "RU",
            "et": "ET",
            "fi": "FI",
            "uk": "UK",
            "de": "DE",
            "fr": "FR",
            "es": "ES",
            "it": "IT",
            "pl": "PL",
            "nl": "NL",
            "ja": "JA",
            "ko": "KO",
            "bg": "BG",
            "cs": "CS",
            "da": "DA",
            "el": "EL",
            "hu": "HU",
            "id": "ID",
            "lt": "LT",
            "lv": "LV",
            "ro": "RO",
            "sk": "SK",
            "sl": "SL",
            "sv": "SV",
            "tr": "TR",
            "ar": "AR",
            "he": "HE",
        }
        for raw, expected in cases.items():
            self.assertEqual(
                normalize_deepl_target_lang(raw),
                expected,
                f"Failed mapping for {raw!r}",
            )

        with self.assertRaises(ValueError):
            normalize_deepl_target_lang("")

    def test_config_hides_api_key_in_repr(self) -> None:
        secret = "super-secret-deepl-token:fx"
        cfg = DeepLConfig(
            translator_url=DEFAULT_DEEPL_FREE_URL,
            api_key=secret,
            target_language="ru",
        )
        self.assertNotIn(secret, repr(cfg))
        self.assertEqual(cfg.quota_cooldown_s, DEFAULT_DEEPL_QUOTA_COOLDOWN_S)


class TestDeepLTranslator(unittest.TestCase):
    server: _MockDeepLServer

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockDeepLServer()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def setUp(self) -> None:
        self.server.reset()

    def test_auth_header_model_labels_and_basic_translation(self) -> None:
        free_key = "test-free-key:fx"
        with DeepLTranslator(
            translator_url=self.server.base_url,
            api_key=free_key,
            target_language="ru",
        ) as tr:
            res = tr.translate("Check the parser status.")
            self.assertFalse(res.fallback)
            self.assertFalse(res.skipped)
            self.assertEqual(res.model, "deepl-free")
            self.assertEqual(res.target_language, "ru")
            self.assertEqual(res.text, "[RU] Check the parser status.")

        self.assertEqual(len(self.server.requests), 1)
        req = self.server.requests[0]
        self.assertEqual(req["path"], "/v2/translate")
        self.assertEqual(req["headers"]["authorization"], f"DeepL-Auth-Key {free_key}")
        self.assertEqual(req["headers"]["content-type"], "application/json")
        self.assertEqual(req["headers"]["accept"], "application/json")
        self.assertTrue(req["headers"]["user-agent"].startswith("thinking-to/"))
        self.assertEqual(req["body"]["target_lang"], "RU")
        self.assertEqual(req["body"]["tag_handling"], "xml")
        self.assertEqual(req["body"]["ignore_tags"], [KEEP_TAG])
        self.assertTrue(req["body"]["preserve_formatting"])

        # Pro key uses model label "deepl"
        self.server.reset()
        with DeepLTranslator(
            translator_url=self.server.v2_url,
            api_key="pro-key-without-suffix",
            target_language="et",
        ) as tr_pro:
            res_pro = tr_pro.translate("Checking Estonian translation.")
            self.assertEqual(res_pro.model, "deepl")
            self.assertEqual(res_pro.text, "[ET] Checking Estonian translation.")
            self.assertEqual(self.server.requests[0]["body"]["target_lang"], "ET")

    def test_xml_code_masking_round_trip_and_zero_ms_skip(self) -> None:
        bt = chr(96)
        fence = bt * 3
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="fi",
        ) as tr:
            # 1) Mixed prose + inline code + fenced code + URL + Windows/POSIX paths + & < >
            mixed = (
                f"Compare a < b & c > d using {bt}parse_xml(x < 1){bt}, "
                f"see https://example.com/a?x=1&y=2, C:\\Users\\dev\\app.py and "
                f"/etc/hosts or thinking_to/code_mask.py:\n"
                f"{fence}python\nif x < 10 and y > 0:\n    print('a & b')\n{fence}\n"
                "Done checking."
            )
            res = tr.translate(mixed)
            self.assertFalse(res.fallback)
            self.assertFalse(res.skipped)
            self.assertEqual(res.text, f"[FI] {mixed}")

            sent_xml = self.server.requests[0]["body"]["text"][0]
            self.assertIn(f"<{KEEP_TAG}>K0</{KEEP_TAG}>", sent_xml)
            self.assertNotIn("parse_xml", sent_xml)
            self.assertNotIn("https://example.com", sent_xml)
            self.assertNotIn("C:\\Users\\dev\\app.py", sent_xml)
            self.assertNotIn("/etc/hosts", sent_xml)
            self.assertNotIn("print('a & b')", sent_xml)
            self.assertIn("&lt;", sent_xml)
            self.assertIn("&amp;", sent_xml)
            self.assertIn("&gt;", sent_xml)

            # 2) starts_in_code_fence=True protects leading code until closing fence
            self.server.reset()
            continued = f"x = 1 < 2\n{fence}\nNow explain the result."
            res_fence = tr.translate(continued, in_code_fence=True)
            self.assertFalse(res_fence.fallback)
            self.assertEqual(res_fence.text, f"[FI] {continued}")
            sent_fence_xml = self.server.requests[0]["body"]["text"][0]
            self.assertTrue(sent_fence_xml.startswith(f"<{KEEP_TAG}>K0</{KEEP_TAG}>"))
            self.assertNotIn("x = 1 < 2", sent_fence_xml)

            # 3) Blank text skips in 0ms without HTTP call
            self.server.reset()
            blank_res = tr.translate("   \n\t  ")
            self.assertTrue(blank_res.skipped)
            self.assertEqual(blank_res.latency_ms, 0.0)
            self.assertEqual(len(self.server.requests), 0)

            # 4) Code / URL / path only (no translatable prose) skips in 0ms without HTTP call
            for no_prose in (
                f"{bt}foo_bar(1, 2){bt}",
                "https://docs.python.org/3/library/http.client.html",
                "C:\\Java\\go\\thinking_to\\settings.py",
                f"{fence}python\nx = 42\n{fence}\n",
            ):
                skip_res = tr.translate(no_prose)
                self.assertTrue(skip_res.skipped, f"Expected skip for {no_prose!r}")
                self.assertEqual(skip_res.text, no_prose)
                self.assertEqual(skip_res.latency_ms, 0.0)
            self.assertEqual(len(self.server.requests), 0)

    def test_native_context_forwarding_strips_keep_tags(self) -> None:
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="uk",
        ) as tr:
            res = tr.translate(
                "Next we validate the schema.",
                context="Previous step checked <keep>K0</keep> config loading.",
            )
            self.assertFalse(res.fallback)
            body = self.server.requests[0]["body"]
            self.assertEqual(
                body["context"],
                "Previous step checked K0 config loading.",
            )

            # Blank context is omitted
            self.server.reset()
            tr.translate("Another sentence.", context="   ")
            self.assertNotIn("context", self.server.requests[0]["body"])

    def test_missing_api_key_fails_open_or_raises(self) -> None:
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="",
            target_language="ru",
            preserve_original_on_error=True,
        ) as tr:
            res = tr.translate("Hello world.")
            self.assertTrue(res.fallback)
            self.assertEqual(res.text, "Hello world.")
            self.assertIn("api_key is missing", res.error or "")
            self.assertFalse(tr.circuit_open)
            self.assertEqual(len(self.server.requests), 0)

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="",
            target_language="ru",
            preserve_original_on_error=False,
        ) as tr_strict:
            with self.assertRaises(TranslatorError) as ctx:
                tr_strict.translate("Hello world.")
            self.assertIn("api_key is missing", str(ctx.exception))

    def test_http_456_quota_exceeded_trips_circuit_immediately(self) -> None:
        self.server.status_code = 456
        self.server.error_body = b'{"message": "Quota exceeded"}'

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="ru",
            circuit_breaker_threshold=5,
            quota_cooldown_s=120.0,
        ) as tr:
            res1 = tr.translate("First sentence hits quota.")
            self.assertTrue(res1.fallback)
            self.assertEqual(res1.text, "First sentence hits quota.")
            self.assertIn("DeepL quota exceeded (HTTP 456)", res1.error or "")
            self.assertIn("monthly character limit reached", res1.error or "")
            self.assertTrue(tr.circuit_open)
            self.assertEqual(len(self.server.requests), 1)

            # Second request short-circuits immediately without hitting HTTP server
            res2 = tr.translate("Second sentence blocked by circuit breaker.")
            self.assertTrue(res2.fallback)
            self.assertIn("Circuit breaker open", res2.error or "")
            self.assertEqual(len(self.server.requests), 1)

    def test_http_403_free_pro_endpoint_mismatch_hints(self) -> None:
        self.server.status_code = 403
        self.server.error_body = b'{"message": "Authorization failure"}'

        # Free key (:fx) against non-api-free endpoint -> Free endpoint hint
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="secret-free-key:fx",
            target_language="ru",
            circuit_breaker_threshold=2,
        ) as tr_free:
            res = tr_free.translate("Auth check one.")
            self.assertTrue(res.fallback)
            self.assertIn("403", res.error or "")
            self.assertIn("api-free.deepl.com", res.error or "")
            self.assertNotIn("secret-free-key:fx", res.error or "")
            self.assertFalse(tr_free.circuit_open)

            # Second 403 trips circuit breaker (threshold=2)
            tr_free.translate("Auth check two.")
            self.assertTrue(tr_free.circuit_open)

        # Pro key (without :fx) against api-free.deepl.com -> Pro endpoint hint
        with DeepLTranslator(
            translator_url=DEFAULT_DEEPL_FREE_URL,
            api_key="secret-pro-key-999",
            target_language="ru",
        ) as tr_pro:
            fake_resp = HttpResponse(
                status=403,
                reason="Forbidden",
                headers={},
                body=b'{"message": "Wrong endpoint"}',
                final_url=DEFAULT_DEEPL_FREE_URL,
            )
            with mock.patch.object(tr_pro._http, "post", return_value=fake_resp):
                res_pro = tr_pro.translate("Pro key on Free endpoint.")
            self.assertTrue(res_pro.fallback)
            self.assertIn("api.deepl.com", res_pro.error or "")
            self.assertNotIn("secret-pro-key-999", res_pro.error or "")

    def test_http_402_payment_required_trips_circuit_breaker_immediately(self) -> None:
        self.assertTrue(is_circuit_breaker_status(402))
        secret = "deepl-402-secret-key:fx"
        self.server.status_code = 402
        self.server.error_body = f'{{"message": "Payment required for {secret}"}}'.encode(
            "utf-8"
        )

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key=secret,
            target_language="ru",
            circuit_breaker_threshold=5,
            circuit_breaker_cooldown_s=30.0,
        ) as tr:
            r1 = tr.translate("Payment required chunk.")
            self.assertTrue(r1.fallback)
            self.assertIn("402", r1.error or "")
            self.assertNotIn(secret, r1.error or "")
            self.assertTrue(tr.circuit_open)
            remaining = tr._cb_open_until - time.monotonic()
            self.assertGreater(remaining, DEFAULT_PAYMENT_COOLDOWN_S - 10.0)

            r2 = tr.translate("Fast fail after 402.")
            self.assertTrue(r2.fallback)
            self.assertIn("Circuit breaker open:", r2.error or "")
            self.assertEqual(len(self.server.requests), 1)

    def test_http_429_529_500_and_timeout_fail_open_and_trip_breaker(self) -> None:
        for status_code in (429, 529, 500):
            self.server.reset()
            self.server.status_code = status_code
            self.server.error_body = b'{"message": "transient upstream error"}'

            with DeepLTranslator(
                translator_url=self.server.translate_url,
                api_key="free-key:fx",
                target_language="ru",
                circuit_breaker_threshold=2,
            ) as tr:
                r1 = tr.translate("Attempt 1")
                self.assertTrue(r1.fallback)
                self.assertIn(f"HTTP {status_code}", r1.error or "")
                self.assertFalse(tr.circuit_open)

                r2 = tr.translate("Attempt 2")
                self.assertTrue(r2.fallback)
                self.assertTrue(tr.circuit_open)

        # Timeout trips circuit breaker and fails open
        self.server.reset()
        self.server.delay_s = 0.25
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="ru",
            timeout_s=0.05,
            circuit_breaker_threshold=1,
        ) as tr_to:
            r_to = tr_to.translate("Slow server test.")
            self.assertTrue(r_to.fallback)
            self.assertIn("timed out", (r_to.error or "").lower())
            self.assertTrue(tr_to.circuit_open)

    def test_http_400_unsupported_target_lang_does_not_trip_circuit_breaker(self) -> None:
        self.server.status_code = 400
        self.server.error_body = b'{"message": "Value for \'target_lang\' not supported."}'

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="be",
            circuit_breaker_threshold=1,
        ) as tr:
            for idx in range(3):
                res = tr.translate(f"Unsupported language attempt {idx}.")
                self.assertTrue(res.fallback)
                self.assertIn("HTTP 400", res.error or "")
                self.assertFalse(tr.circuit_open)
            self.assertEqual(len(self.server.requests), 3)

    def test_corrupted_keep_placeholder_fails_open_without_tripping_breaker(self) -> None:
        bt = chr(96)

        def corrupt_handler(_body: dict[str, Any], _path: str, _hdrs: dict[str, str]) -> tuple[int, bytes]:
            # Drop K0 placeholder so restore_from_xml raises ValueError
            payload = json.dumps(
                {"translations": [{"text": "Corrupted output with <keep>K99</keep>"}]}
            ).encode("utf-8")
            return 200, payload

        self.server.custom_handler = corrupt_handler

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="ru",
            circuit_breaker_threshold=1,
        ) as tr:
            src = f"Inspect {bt}foo(){bt} now."
            with self.assertLogs("thinking_to", level="WARNING") as logs:
                res = tr.translate(src)
            self.assertTrue(res.fallback)
            self.assertEqual(res.text, src)
            self.assertNotIn("<keep>", res.text)
            self.assertFalse(tr.circuit_open)
            self.assertTrue(
                any("placeholder restoration failed" in m for m in logs.output)
            )

        # preserve_original_on_error=False raises TranslatorError
        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="ru",
            preserve_original_on_error=False,
        ) as tr_strict:
            with self.assertLogs("thinking_to", level="WARNING"):
                with self.assertRaises(TranslatorError):
                    tr_strict.translate(f"Inspect {bt}bar(){bt} now.")

    def test_preserve_original_on_error_false_raises_translator_error(self) -> None:
        self.server.status_code = 500
        self.server.error_body = b'{"message": "boom"}'

        with DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="ru",
            preserve_original_on_error=False,
        ) as tr:
            with self.assertRaises(TranslatorError) as ctx:
                tr.translate("Will raise.")
            self.assertEqual(ctx.exception.status_code, 500)

    def test_keep_alive_connection_reuse_and_close(self) -> None:
        tr = DeepLTranslator(
            translator_url=self.server.translate_url,
            api_key="free-key:fx",
            target_language="de",
        )
        try:
            r1 = tr.translate("First keep-alive request.")
            r2 = tr.translate("Second keep-alive request.")
            self.assertFalse(r1.fallback)
            self.assertFalse(r2.fallback)
            self.assertEqual(len(self.server.connection_ids), 2)
            self.assertEqual(self.server.connection_ids[0], self.server.connection_ids[1])
            self.assertGreaterEqual(tr._http.idle_count(), 1)
        finally:
            tr.close()
        self.assertEqual(tr._http.idle_count(), 0)


if __name__ == "__main__":
    unittest.main()
