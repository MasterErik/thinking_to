"""Integration tests for the root Hermes plugin entry point (__init__.py)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional
from unittest import mock

from thinking_to.store import ThoughtStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_plugin_module(module_name: str = "thinking_to_root_plugin_test") -> Any:
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(REPO_ROOT / "__init__.py"),
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _MockPluginContext:
    def __init__(self, settings: Optional[dict[str, Any]] = None) -> None:
        self.plugin_id = "thinking-to"
        self.settings: dict[str, Any] = dict(settings or {})
        self.hooks: dict[str, Callable[..., Any]] = {}
        self.tools: dict[str, dict[str, Any]] = {}
        self.commands: dict[str, dict[str, Any]] = {}
        self.auxiliary_tasks: dict[str, dict[str, Any]] = {}
        self.unload_callbacks: list[Callable[[], None]] = []
        self.get_config_calls: list[str] = []
        self.set_config_calls: list[tuple[str, Any]] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        self.get_config_calls.append(key)
        return self.settings.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        self.set_config_calls.append((key, value))
        self.settings[key] = value

    def register_auxiliary_task(
        self,
        key: str,
        *,
        display_name: str,
        description: str,
        defaults: Optional[dict[str, Any]] = None,
        inherit_from: Optional[str] = None,
    ) -> None:
        self.auxiliary_tasks[key] = {
            "display_name": display_name,
            "description": description,
            "defaults": dict(defaults or {}),
            "inherit_from": inherit_from,
        }

    def register_hook(
        self,
        hook_name: str,
        callback: Callable[..., Any],
        *,
        hold_stream: bool = False,
    ) -> None:
        del hold_stream
        self.hooks[hook_name] = callback

    def register_tool(
        self,
        name: str,
        toolset: str,
        schema: dict[str, Any],
        handler: Callable[..., Any],
        description: str = "",
        **kwargs: Any,
    ) -> None:
        self.tools[name] = {
            "toolset": toolset,
            "schema": schema,
            "handler": handler,
            "description": description,
            "kwargs": kwargs,
        }

    def register_command(
        self,
        name: str,
        handler: Callable[..., Any],
        description: str = "",
        args_hint: str = "",
        argument_mode: Optional[str] = None,
        busy_policy: Optional[str] = None,
    ) -> None:
        self.commands[name] = {
            "handler": handler,
            "description": description,
            "args_hint": args_hint,
            "argument_mode": argument_mode,
            "busy_policy": busy_policy,
        }

    def on_unload(self, callback: Callable[[], None]) -> None:
        self.unload_callbacks.append(callback)

    def trigger_unload(self) -> None:
        for cb in list(self.unload_callbacks):
            cb()


class _MockTranslatorServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_mode = False
        self.delay_s = 0.0
        state = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                state.requests.append(body)

                if state.delay_s > 0:
                    time.sleep(state.delay_s)

                if state.fail_mode:
                    err = b'{"error": {"message": "simulated failure"}}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                user_text = body["messages"][1]["content"]
                if user_text.startswith("<text>\n") and user_text.endswith("\n</text>"):
                    user_text = user_text[len("<text>\n") : -len("\n</text>")]
                translated = f"[RU] {user_text}"
                resp = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": translated,
                                }
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        host, port = self._server.server_address
        self.base_url = f"http://{host}:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


class TestPluginEntryPoint(unittest.TestCase):
    server: _MockTranslatorServer
    plugin_mod: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = _MockTranslatorServer()
        cls.plugin_mod = _load_plugin_module()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.close()

    def setUp(self) -> None:
        self.server.requests.clear()
        self.server.fail_mode = False
        self.server.delay_s = 0.0
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.ctx: Optional[_MockPluginContext] = None
        existing = self.plugin_mod._RUNTIME_SLOT.peek()
        if existing is not None:
            existing.pipeline.shutdown(wait=True)
            self.plugin_mod._RUNTIME_SLOT.reset()

    def tearDown(self) -> None:
        if self.ctx is not None:
            self.ctx.trigger_unload()
        existing = self.plugin_mod._RUNTIME_SLOT.peek()
        if existing is not None:
            existing.pipeline.shutdown(wait=True)
            self.plugin_mod._RUNTIME_SLOT.reset()
        self._tmpdir.cleanup()

    def _register_with_temp_store(
        self,
        settings: Optional[dict[str, Any]] = None,
        *,
        include_translator_url: bool = True,
    ) -> _MockPluginContext:
        cfg: dict[str, Any] = {
            "translator_model": "openai/gpt-oss-120b",
            "target_language": "ru",
            "buffer_min_chars": 20,
            "buffer_max_chars": 120,
            "flush_idle_ms": 0,
            "write_live_log": True,
        }
        if include_translator_url:
            cfg["translator_url"] = self.server.base_url
        if settings:
            cfg.update(settings)
        ctx = _MockPluginContext(cfg)
        self.ctx = ctx
        self.plugin_mod.register(ctx)

        runtime = self.plugin_mod._RUNTIME_SLOT.peek()
        assert runtime is not None
        temp_store = ThoughtStore(
            keep_history_count=runtime.pipeline.settings.keep_history_count,
            write_live_log=runtime.pipeline.settings.write_live_log,
            data_dir=self.tmp_path,
        )
        runtime.pipeline._store = temp_store
        runtime.pipeline._owns_store = True
        return ctx

    def _wait_for_records(
        self,
        expected: int,
        *,
        session_id: Optional[str] = None,
        timeout_s: float = 3.0,
    ) -> list[Any]:
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            records = rt.pipeline.store.get_last(limit=50, session_id=session_id)
            if len(records) >= expected:
                return records
            time.sleep(0.02)
        return rt.pipeline.store.get_last(limit=50, session_id=session_id)

    def test_register_hooks_tool_command_and_unload(self) -> None:
        ctx = self._register_with_temp_store()
        expected_hooks = {
            "on_stream_start",
            "on_stream_delta",
            "on_stream_end",
            "on_session_end",
            "pre_llm_call",
        }
        self.assertEqual(set(ctx.hooks.keys()), expected_hooks)
        self.assertNotIn("transform_reasoning_display", ctx.hooks)
        self.assertEqual(ctx.auxiliary_tasks, {})

        # Reserved key "model" must never be read or written via ctx config APIs
        self.assertNotIn("model", ctx.get_config_calls)
        self.assertIn("translator_model", ctx.get_config_calls)
        self.assertIn("translator_url", ctx.get_config_calls)
        self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))

        for name, fn in ctx.hooks.items():
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self.assertTrue(has_var_kw, f"Hook {name} must accept **kwargs")

        self.assertIn("set_thinking_language", ctx.tools)
        tool = ctx.tools["set_thinking_language"]
        self.assertEqual(tool["toolset"], "thinking_to")
        self.assertEqual(tool["schema"]["name"], "set_thinking_language")
        self.assertIn("language", tool["schema"]["parameters"]["properties"])
        self.assertEqual(tool["schema"]["parameters"]["required"], ["language"])

        self.assertIn("thinking-to", ctx.commands)
        self.assertEqual(ctx.commands["thinking-to"]["busy_policy"], "dispatch")
        self.assertEqual(len(ctx.unload_callbacks), 1)
        self.assertIsNotNone(self.plugin_mod._RUNTIME_SLOT.peek())

        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        with mock.patch.object(rt.pipeline, "shutdown", wraps=rt.pipeline.shutdown) as spy:
            ctx.trigger_unload()
            spy.assert_called_once_with(wait=True)
        self.assertIsNone(self.plugin_mod._RUNTIME_SLOT.peek())

    def test_missing_translator_url_warns_status_and_skips_requests(self) -> None:
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx = self._register_with_temp_store(include_translator_url=False)

        self.assertTrue(
            any("translator_url" in msg for msg in logs.output),
            f"Expected translator_url warning, got {logs.output}",
        )

        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("translator_url=<missing>", status_out)
        self.assertIn("plugins.entries.thinking-to.settings.translator_url", status_out)

        on_out = ctx.commands["thinking-to"]["handler"]("on")
        self.assertIn("translator_url", on_out)

        ctx.hooks["on_stream_start"](session_id="s-missing", turn_id="t1")
        ctx.hooks["on_stream_delta"](
            session_id="s-missing",
            turn_id="t1",
            kind="reasoning",
            delta="Should not make HTTP call without translator_url.",
        )
        ctx.hooks["on_stream_end"](session_id="s-missing", turn_id="t1")
        self.assertEqual(len(self.server.requests), 0)

    def test_observer_mode_flow_ignores_text_deltas_and_fail_open(self) -> None:
        ctx = self._register_with_temp_store({"mode": "observer"})

        ctx.hooks["on_stream_start"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            surface="cli",
        )
        # Normal text delta must be ignored (M7: zero requests when no reasoning)
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            kind="text",
            delta="Regular user answer should not be translated.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-obs", turn_id="turn-1", iteration=0)
        self.assertEqual(len(self.server.requests), 0)

        # Reasoning delta should be buffered & translated
        ctx.hooks["on_stream_start"](
            session_id="sess-obs",
            turn_id="turn-2",
            iteration=0,
        )
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-2",
            iteration=0,
            kind="reasoning",
            delta="Let us inspect `main.py` before making edits. ",
        )
        ctx.hooks["on_stream_end"](
            session_id="sess-obs",
            turn_id="turn-2",
            iteration=0,
            finished=True,
        )

        records = self._wait_for_records(1, session_id="sess-obs")
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].translated_text.startswith("[RU] "))
        self.assertIn("`main.py`", records[0].translated_text)
        live_log = self.tmp_path / "live.log"
        deadline = time.monotonic() + 2.0
        while not live_log.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(live_log.exists())

        # Fail-open when HTTP endpoint returns 500
        self.server.fail_mode = True
        ctx.hooks["on_stream_start"](session_id="sess-err", turn_id="t3")
        ctx.hooks["on_stream_delta"](
            session_id="sess-err",
            turn_id="t3",
            kind="reasoning",
            delta="Fallback preserves original reasoning text.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-err", turn_id="t3")

        err_records = self._wait_for_records(1, session_id="sess-err")
        self.assertEqual(len(err_records), 1)
        self.assertEqual(
            err_records[0].translated_text,
            "Fallback preserves original reasoning text.",
        )
        self.assertTrue(err_records[0].fallback)

    def test_set_thinking_language_tool(self) -> None:
        ctx = self._register_with_temp_store()
        handler = ctx.tools["set_thinking_language"]["handler"]
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        res = json.loads(handler({"language": "Ukrainian"}))
        self.assertTrue(res["ok"])
        self.assertEqual(res["target_language"], "uk")
        self.assertEqual(rt.pipeline.settings.target_language, "uk")
        self.assertEqual(ctx.settings["target_language"], "uk")
        self.assertIn(("target_language", "uk"), ctx.set_config_calls)

        res_name = json.loads(handler({"language": "русский"}))
        self.assertTrue(res_name["ok"])
        self.assertEqual(res_name["target_language"], "ru")

        res_region = json.loads(handler({"language": "pt_BR"}))
        self.assertTrue(res_region["ok"])
        self.assertEqual(res_region["target_language"], "pt-br")

        bad = json.loads(handler({"language": "not valid lang!"}))
        self.assertFalse(bad["ok"])
        self.assertIn("error", bad)

        empty = json.loads(handler({}))
        self.assertFalse(empty["ok"])

    def test_pre_llm_call_auto_detects_language_and_ignores_ambiguous(self) -> None:
        ctx = self._register_with_temp_store({"target_language": "ru"})
        hook = ctx.hooks["pre_llm_call"]
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        # Short / ambiguous / code-only / URL / path messages must NOT flip language
        for msg in (
            "",
            "ok",
            "yes",
            "12345",
            "https://example.com/some/very/long/path",
            "C:\\Users\\test\\project\\main.py",
            "`def explain_how_the_parser_works(value): return value`",
            "```python\ndef foo(x):\n    return x + 1\n```\nfix",
            "fix bug",
        ):
            ret = hook(session_id="s-lang", user_message=msg)
            self.assertIsNone(ret)
            self.assertEqual(
                rt.pipeline.settings.target_language,
                "ru",
                f"Should not flip on {msg!r}",
            )

        # Clear English switch (transient runtime update; config.yaml untouched)
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Please explain how this function works and check the tests.",
            )
        )
        self.assertEqual(rt.pipeline.settings.target_language, "en")
        self.assertEqual(ctx.settings["target_language"], "ru")

        # Clear Russian switch
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Исправь, пожалуйста, ошибку в этом файле `app.py`.",
            )
        )
        self.assertEqual(rt.pipeline.settings.target_language, "ru")

        # Clear Ukrainian switch
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Перевір, будь ласка, цей файл і поясни що потрібно змінити.",
            )
        )
        self.assertEqual(rt.pipeline.settings.target_language, "uk")

        # Clear German switch
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Bitte erkläre mir, wie diese Funktion funktioniert.",
            )
        )
        self.assertEqual(rt.pipeline.settings.target_language, "de")

        # Multimodal message content list
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message=[
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "text", "text": "What is the difference between these two views?"},
                ],
            )
        )
        self.assertEqual(rt.pipeline.settings.target_language, "en")

        # Preserve region tag when detected primary matches
        rt.pipeline.update_settings(target_language="zh-cn")
        self.assertIsNone(hook(session_id="s-lang", user_message="请解释一下这个函数是如何工作的。"))
        self.assertEqual(rt.pipeline.settings.target_language, "zh-cn")

        # Japanese & Korean detection
        self.assertIsNone(hook(session_id="s-lang", user_message="この関数がどのように動作するか説明してください。"))
        self.assertEqual(rt.pipeline.settings.target_language, "ja")
        self.assertIsNone(hook(session_id="s-lang", user_message="이 함수가 어떻게 작동하는지 설명해 주세요."))
        self.assertEqual(rt.pipeline.settings.target_language, "ko")

        # Disabled plugin skips auto-detection
        rt.pipeline.update_settings(enabled=False, target_language="ru")
        self.assertIsNone(
            hook(session_id="s-lang", user_message="Please explain how this parser works.")
        )
        self.assertEqual(rt.pipeline.settings.target_language, "ru")

    def test_stream_seq_separation_and_non_blocking_end(self) -> None:
        ctx = self._register_with_temp_store()
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        with (
            mock.patch.object(rt.pipeline, "start_stream", wraps=rt.pipeline.start_stream) as spy_start,
            mock.patch.object(rt.pipeline, "push_delta", wraps=rt.pipeline.push_delta) as spy_push,
            mock.patch.object(rt.pipeline, "end_stream", wraps=rt.pipeline.end_stream) as spy_end,
            mock.patch.object(rt.pipeline, "end_session", wraps=rt.pipeline.end_session) as spy_sess_end,
        ):
            # Turn 1 without stream_id or turn_id
            ctx.hooks["on_stream_start"](session_id="sess-seq")
            ctx.hooks["on_stream_delta"](
                session_id="sess-seq",
                kind="reasoning",
                delta="First turn without explicit stream id.",
            )
            ctx.hooks["on_stream_end"](session_id="sess-seq")

            # Turn 2 without stream_id or turn_id
            ctx.hooks["on_stream_start"](session_id="sess-seq")
            ctx.hooks["on_stream_delta"](
                session_id="sess-seq",
                kind="reasoning",
                delta="Second turn without explicit stream id.",
            )
            ctx.hooks["on_stream_end"](session_id="sess-seq")

            ctx.hooks["on_session_end"](session_id="sess-seq")

            self.assertEqual(spy_start.call_args_list[0].args, ("sess-seq", "seq-1"))
            self.assertEqual(spy_start.call_args_list[1].args, ("sess-seq", "seq-2"))
            self.assertEqual(spy_push.call_args_list[0].kwargs["stream_id"], "seq-1")
            self.assertEqual(spy_push.call_args_list[1].kwargs["stream_id"], "seq-2")
            self.assertEqual(spy_end.call_args_list[0].args, ("sess-seq", "seq-1"))
            self.assertFalse(spy_end.call_args_list[0].kwargs["wait"])
            self.assertEqual(spy_end.call_args_list[1].args, ("sess-seq", "seq-2"))
            self.assertFalse(spy_end.call_args_list[1].kwargs["wait"])
            self.assertFalse(spy_sess_end.call_args_list[0].kwargs["wait"])

        records = self._wait_for_records(2, session_id="sess-seq")
        self.assertEqual({r.stream_id for r in records}, {"seq-1", "seq-2"})

    def test_slash_command_subcommands_and_session_filter(self) -> None:
        ctx = self._register_with_temp_store()
        cmd = ctx.commands["thinking-to"]["handler"]

        empty_last = cmd("last")
        self.assertIn("no translated reasoning", empty_last.lower())

        ctx.hooks["on_stream_delta"](
            session_id="sess-a",
            turn_id="t1",
            kind="reasoning",
            delta="First thought for session alpha.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-a", turn_id="t1")
        self._wait_for_records(1, session_id="sess-a")

        ctx.hooks["on_stream_delta"](
            session_id="sess-b",
            turn_id="t2",
            kind="reasoning",
            delta="Second thought for session beta.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-b", turn_id="t2")
        self._wait_for_records(1, session_id="sess-b")

        status_out = cmd("status")
        self.assertIn("thinking-to: on", status_out)
        self.assertIn("mode=observer", status_out)
        self.assertIn("translator_model=openai/gpt-oss-120b", status_out)
        self.assertIn(f"translator_url={self.server.base_url}", status_out)
        self.assertIn("translated=2", status_out)

        last_a = cmd("last 5 sess-a")
        self.assertIn("session=sess-a", last_a)
        self.assertIn("First thought for session alpha.", last_a)
        self.assertNotIn("session beta", last_a)

        empty_c = cmd("last 5 sess-c")
        self.assertIn("sess-c", empty_c)

        self.assertIn("positive integer", cmd("last 0"))

        off_out = cmd("off")
        self.assertIn("disabled", off_out)
        self.assertEqual(ctx.settings["enabled"], False)
        self.assertIn(("enabled", False), ctx.set_config_calls)

        ctx.hooks["on_stream_delta"](
            session_id="sess-a",
            turn_id="t3",
            kind="reasoning",
            delta="Should be ignored while disabled.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-a", turn_id="t3")
        self.assertEqual(len(self.server.requests), 2)

        on_out = cmd("on")
        self.assertIn("enabled", on_out)
        self.assertEqual(ctx.settings["enabled"], True)

        lang_out = cmd("lang uk")
        self.assertIn("'uk'", lang_out)
        self.assertEqual(ctx.settings["target_language"], "uk")
        self.assertIn(("target_language", "uk"), ctx.set_config_calls)
        self.assertIn("invalid language", cmd("lang ???").lower())
        self.assertIn("Usage:", cmd("lang"))
        self.assertIn("Usage:", cmd("unknown-subcommand"))
        self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))


if __name__ == "__main__":
    unittest.main()
