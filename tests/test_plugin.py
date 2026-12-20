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
        self.posted_messages: list[str] = []

    def post_message(self, text: str) -> Any:
        self.posted_messages.append(text)
        return type("MockHandle", (), {"ok": True, "error": None})()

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
                if "<text>\n" in user_text and user_text.endswith("\n</text>"):
                    user_text = user_text.rsplit("<text>\n", 1)[1][: -len("\n</text>")]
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
        self._cli_show_reasoning = False
        self._stream_deltas_enabled = True

        self._patch_show = mock.patch.object(
            self.plugin_mod,
            "resolve_cli_show_reasoning",
            side_effect=lambda *_a, **_kw: self._cli_show_reasoning,
        )
        self._patch_deltas = mock.patch.object(
            self.plugin_mod,
            "resolve_stream_reasoning_deltas",
            side_effect=lambda *_a, **_kw: self._stream_deltas_enabled,
        )
        self._patch_show.start()
        self._patch_deltas.start()
        self.addCleanup(self._patch_show.stop)
        self.addCleanup(self._patch_deltas.stop)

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

    def _attach_temp_store(self) -> None:
        runtime = self.plugin_mod._RUNTIME_SLOT.peek()
        if runtime is not None:
            temp_store = ThoughtStore(
                keep_history_count=runtime.pipeline.settings.keep_history_count,
                write_live_log=runtime.pipeline.settings.write_live_log,
                data_dir=self.tmp_path,
            )
            runtime.pipeline._store = temp_store
            runtime.pipeline._owns_store = True

    def _register_with_temp_store(
        self,
        settings: Optional[dict[str, Any]] = None,
        *,
        include_translator_url: bool = True,
        include_target_language: bool = True,
        cli_show_reasoning: bool = False,
        stream_deltas_enabled: bool = True,
    ) -> _MockPluginContext:
        cfg: dict[str, Any] = {
            "translator_model": "openai/gpt-oss-120b",
            "buffer_min_chars": 20,
            "buffer_max_chars": 120,
            "flush_idle_ms": 0,
            "write_live_log": True,
        }
        if include_target_language:
            cfg["target_language"] = "ru"
        if include_translator_url:
            cfg["translator_url"] = self.server.base_url
        if settings:
            cfg.update(settings)
        self._cli_show_reasoning = cli_show_reasoning
        self._stream_deltas_enabled = stream_deltas_enabled
        ctx = _MockPluginContext(cfg)
        self.ctx = ctx
        self.plugin_mod.register(ctx)
        self._attach_temp_store()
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

    def test_dynamic_show_reasoning_gate_registers_all_and_activates_seamlessly(self) -> None:
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx = self._register_with_temp_store(cli_show_reasoning=True)

        self.assertTrue(any("show_reasoning" in msg for msg in logs.output))
        # All manifest-declared hooks, tool, command, and unload MUST be registered
        # so `hermes plugins validate` and `doctor` pass with 0 warnings.
        self.assertEqual(
            set(ctx.hooks.keys()),
            {
                "on_stream_start",
                "on_stream_delta",
                "on_stream_end",
                "on_session_end",
                "pre_llm_call",
            },
        )
        self.assertIn("set_thinking_language", ctx.tools)
        self.assertIn("thinking-to", ctx.commands)
        self.assertEqual(len(ctx.unload_callbacks), 1)
        self.assertIsNone(self.plugin_mod._RUNTIME_SLOT.peek())

        # While show_reasoning is True, hooks no-op, tool returns error, status shows inactive
        ctx.hooks["pre_llm_call"](
            session_id="s-gate",
            user_message="Please explain how this function works clearly.",
        )
        ctx.hooks["on_stream_start"](session_id="s-gate", turn_id="t1")
        ctx.hooks["on_stream_delta"](
            session_id="s-gate",
            turn_id="t1",
            kind="reasoning",
            delta="Should not translate while CLI show_reasoning is true.",
        )
        ctx.hooks["on_stream_end"](session_id="s-gate", turn_id="t1")
        self.assertEqual(len(self.server.requests), 0)
        self.assertIsNone(self.plugin_mod._RUNTIME_SLOT.peek())

        tool_res = json.loads(
            ctx.tools["set_thinking_language"]["handler"]({"language": "uk"})
        )
        self.assertFalse(tool_res["ok"])
        self.assertIn("show_reasoning", tool_res["error"])

        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("thinking-to: inactive", status_out)
        self.assertIn("display.platforms.cli.show_reasoning false", status_out)
        self.assertIn("show_reasoning", ctx.commands["thinking-to"]["handler"]("on"))

        # Flip show_reasoning to False dynamically WITHOUT restart -> activates seamlessly!
        self._cli_show_reasoning = False
        status_active = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("thinking-to: on", status_active)
        self._attach_temp_store()

        ctx.hooks["on_stream_start"](session_id="s-gate", turn_id="t2")
        ctx.hooks["on_stream_delta"](
            session_id="s-gate",
            turn_id="t2",
            kind="reasoning",
            delta="Now translating after dynamic activation.",
        )
        ctx.hooks["on_stream_end"](session_id="s-gate", turn_id="t2")
        records = self._wait_for_records(1, session_id="s-gate")
        self.assertEqual(len(records), 1)
        self.assertIn("Now translating", records[0].translated_text)

        tool_ok = json.loads(
            ctx.tools["set_thinking_language"]["handler"]({"language": "uk"})
        )
        self.assertTrue(tool_ok["ok"])
        self.assertEqual(tool_ok["target_language"], "uk")

    def test_gate_blocked_session_caches_check_across_deltas_and_unblocks_immediately(
        self,
    ) -> None:
        ctx = self._register_with_temp_store(cli_show_reasoning=True)
        # Reset call count on the patched resolve_cli_show_reasoning mock after register()
        self.plugin_mod.resolve_cli_show_reasoning.reset_mock()

        # 1) With on_stream_start + 10 reasoning deltas while show_reasoning=True:
        # resolve_cli_show_reasoning must be called ONCE (on start), NOT per delta!
        ctx.hooks["on_stream_start"](session_id="s-cached", turn_id="t1")
        for idx in range(10):
            ctx.hooks["on_stream_delta"](
                session_id="s-cached",
                turn_id="t1",
                kind="reasoning",
                delta=f"token {idx} ",
            )
        self.assertEqual(self.plugin_mod.resolve_cli_show_reasoning.call_count, 1)
        ctx.hooks["on_stream_end"](session_id="s-cached", turn_id="t1")

        # 2) Without on_stream_start + 10 reasoning deltas while show_reasoning=True:
        # resolve_cli_show_reasoning must be called ONCE (on first delta), NOT 10 times!
        self.plugin_mod.resolve_cli_show_reasoning.reset_mock()
        for idx in range(10):
            ctx.hooks["on_stream_delta"](
                session_id="s-cached-2",
                turn_id="t2",
                kind="reasoning",
                delta=f"token {idx} ",
            )
        self.assertEqual(self.plugin_mod.resolve_cli_show_reasoning.call_count, 1)

        # 3) Flipping show_reasoning=False and invoking /thinking-to status (or pre_llm_call)
        # clears blocked sessions and activates immediately without restart!
        self._cli_show_reasoning = False
        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("thinking-to: on", status_out)
        self._attach_temp_store()

        ctx.hooks["on_stream_delta"](
            session_id="s-cached-2",
            turn_id="t3",
            kind="reasoning",
            delta="Immediate activation after flipping show_reasoning off.",
        )
        ctx.hooks["on_stream_end"](session_id="s-cached-2", turn_id="t3")
        recs = self._wait_for_records(1, session_id="s-cached-2")
        self.assertEqual(len(recs), 1)
        self.assertIn("Immediate activation", recs[0].translated_text)

    def test_warns_when_stream_reasoning_deltas_is_disabled(self) -> None:
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx = self._register_with_temp_store(stream_deltas_enabled=False)

        self.assertTrue(any("stream_reasoning_deltas" in msg for msg in logs.output))
        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("stream_reasoning_deltas", status_out)

    def test_status_displays_new_options_api_key_warning_and_circuit_open(self) -> None:
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx = self._register_with_temp_store(
                {
                    "api_key_env": "NONEXISTENT_THINKING_TO_SECRET",
                    "auto_detect_language": False,
                    "adaptive_chunking": False,
                    "max_concurrency": 3,
                    "drain_on_stream_end_ms": 1500,
                }
            )
        self.assertTrue(
            any("NONEXISTENT_THINKING_TO_SECRET" in m for m in logs.output),
            f"Expected api_key_missing_warning at startup, got {logs.output}",
        )

        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("auto_detect_language=false", status_out)
        self.assertIn("adaptive_chunking=false", status_out)
        self.assertIn("max_concurrency=3", status_out)
        self.assertIn("drain_on_stream_end_ms=1500", status_out)
        self.assertIn("NONEXISTENT_THINKING_TO_SECRET", status_out)
        self.assertIn("circuit_open=false", status_out)

        # Simulate tripped circuit breaker on the active translator
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None
        tr = rt.pipeline._get_config().translator
        tr._cb_open_until = time.monotonic() + 60.0
        status_open = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("circuit_open=true", status_open)
        self.assertIn("circuit breaker is open", status_open.lower())

    def test_missing_required_config_warns_status_and_skips_requests(self) -> None:
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx = self._register_with_temp_store(
                include_translator_url=False,
                include_target_language=False,
            )

        self.assertTrue(
            any("translator_url" in msg and "target_language" in msg for msg in logs.output),
            f"Expected required config warning, got {logs.output}",
        )

        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("translator_url=<missing>", status_out)
        self.assertIn("target_language=<missing>", status_out)
        self.assertIn("plugins.entries.thinking-to.settings.translator_url", status_out)
        self.assertIn("plugins.entries.thinking-to.settings.target_language", status_out)

        on_out = ctx.commands["thinking-to"]["handler"]("on")
        self.assertIn("translator_url", on_out)
        self.assertIn("target_language", on_out)

        ctx.hooks["on_stream_start"](session_id="s-missing", turn_id="t1")
        ctx.hooks["on_stream_delta"](
            session_id="s-missing",
            turn_id="t1",
            kind="reasoning",
            delta="Should not make HTTP call without required settings.",
        )
        ctx.hooks["on_stream_end"](session_id="s-missing", turn_id="t1")
        self.assertEqual(len(self.server.requests), 0)

    def test_flow_flushes_on_text_delta_and_fail_open(self) -> None:
        ctx = self._register_with_temp_store()
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None
        screen_chunks: list[str] = []
        rt.pipeline._output_writer = screen_chunks.append

        ctx.hooks["on_stream_start"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            surface="cli",
        )
        # Normal text delta must be ignored (zero requests when no reasoning)
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            kind="text",
            delta="Regular user answer should not be translated.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-obs", turn_id="turn-1", iteration=0)
        self.assertEqual(len(self.server.requests), 0)

        # Reasoning delta should be buffered, translated, and flushed on text delta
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
            delta="Short thought",
        )
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-2",
            iteration=0,
            kind="text",
            delta="Answer begins.",
        )
        records = self._wait_for_records(1, session_id="sess-obs")
        ctx.hooks["on_stream_end"](
            session_id="sess-obs",
            turn_id="turn-2",
            iteration=0,
            finished=True,
        )

        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].translated_text.startswith("[RU] "))
        self.assertIn("Short thought", "".join(screen_chunks))
        live_log = self.tmp_path / "live.log"
        deadline = time.monotonic() + 2.0
        while not live_log.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(live_log.exists())

        # Fail-open when HTTP endpoint returns 500 (logs warning)
        self.server.fail_mode = True
        with self.assertLogs("thinking_to", level="WARNING") as logs:
            ctx.hooks["on_stream_start"](session_id="sess-err", turn_id="t3")
            ctx.hooks["on_stream_delta"](
                session_id="sess-err",
                turn_id="t3",
                kind="reasoning",
                delta="Fallback preserves original reasoning text.",
            )
            ctx.hooks["on_stream_end"](session_id="sess-err", turn_id="t3")
            err_records = self._wait_for_records(1, session_id="sess-err")

        self.assertTrue(any("HTTP 500" in msg for msg in logs.output))
        self.assertEqual(len(err_records), 1)
        self.assertEqual(
            err_records[0].translated_text,
            "Fallback preserves original reasoning text.",
        )
        self.assertTrue(err_records[0].fallback)

    def test_text_delta_fast_path_does_not_allocate_seq_when_no_pending_reasoning(self) -> None:
        ctx = self._register_with_temp_store()
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        for i in range(5):
            ctx.hooks["on_stream_delta"](
                session_id="s-text-only",
                kind="text",
                delta=f"token {i}",
            )

        self.assertEqual(rt._sessions, {})
        self.assertEqual(len(self.server.requests), 0)

    def test_turn_id_vs_turn_id_iteration_mismatch_handled_on_stream_end(self) -> None:
        ctx = self._register_with_temp_store({"buffer_min_chars": 200})

        # Opened with turn_id + iteration=0, closed with only turn_id (no iteration)
        ctx.hooks["on_stream_start"](session_id="s-mis", turn_id="t-1", iteration=0)
        ctx.hooks["on_stream_delta"](
            session_id="s-mis",
            turn_id="t-1",
            iteration=0,
            kind="reasoning",
            delta="Tail buffered under turn_id:0",
        )
        ctx.hooks["on_stream_end"](session_id="s-mis", turn_id="t-1")
        recs1 = self._wait_for_records(1, session_id="s-mis")
        self.assertEqual(len(recs1), 1)
        self.assertEqual(recs1[0].stream_id, "t-1:0")
        self.assertIn("Tail buffered under turn_id:0", recs1[0].translated_text)

        # Opened with only turn_id, closed with turn_id + iteration=0
        ctx.hooks["on_stream_start"](session_id="s-mis2", turn_id="t-2")
        ctx.hooks["on_stream_delta"](
            session_id="s-mis2",
            turn_id="t-2",
            kind="reasoning",
            delta="Tail buffered under bare turn_id",
        )
        ctx.hooks["on_stream_end"](session_id="s-mis2", turn_id="t-2", iteration=0)
        recs2 = self._wait_for_records(1, session_id="s-mis2")
        self.assertEqual(len(recs2), 1)
        self.assertEqual(recs2[0].stream_id, "t-2")

    def test_drain_on_stream_end_ms_honors_bounded_wait(self) -> None:
        ctx = self._register_with_temp_store({"drain_on_stream_end_ms": 1500})
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None
        self.server.delay_s = 0.08

        with mock.patch.object(
            rt.pipeline, "end_stream", wraps=rt.pipeline.end_stream
        ) as spy_end:
            ctx.hooks["on_stream_start"](session_id="s-drain", turn_id="t1")
            ctx.hooks["on_stream_delta"](
                session_id="s-drain",
                turn_id="t1",
                kind="reasoning",
                delta="Short thought drained before return.",
            )
            ctx.hooks["on_stream_end"](session_id="s-drain", turn_id="t1")

            spy_end.assert_called_once()
            self.assertTrue(spy_end.call_args.kwargs["wait"])
            self.assertAlmostEqual(spy_end.call_args.kwargs["timeout_s"], 1.5, places=3)

        # Because drain waited, the translated record is ALREADY stored immediately!
        records = rt.pipeline.store.get_last(limit=5, session_id="s-drain")
        self.assertEqual(len(records), 1)
        self.assertIn("Short thought drained", records[0].translated_text)

    def test_post_message_routes_output_and_logs_error_once(self) -> None:
        ctx = self._register_with_temp_store()
        ctx.hooks["on_stream_start"](session_id="sess-pm", turn_id="t1")
        ctx.hooks["on_stream_delta"](
            session_id="sess-pm",
            turn_id="t1",
            kind="reasoning",
            delta="First chunk for post_message.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-pm", turn_id="t1")
        self._wait_for_records(1, session_id="sess-pm")
        self.assertTrue(ctx.posted_messages)
        self.assertTrue(ctx.posted_messages[0].startswith("[thinking]\n"))
        self.assertIn("First chunk for post_message.", ctx.posted_messages[0])

        def _fail_post(_text: str) -> Any:
            return type("MockHandle", (), {"ok": False, "error": "no_conversation"})()

        with mock.patch.object(ctx, "post_message", side_effect=_fail_post):
            with self.assertLogs("thinking_to", level="WARNING") as logs:
                ctx.hooks["on_stream_start"](session_id="sess-pm2", turn_id="t2")
                ctx.hooks["on_stream_delta"](
                    session_id="sess-pm2",
                    turn_id="t2",
                    kind="reasoning",
                    delta="Second chunk triggers refused post.",
                )
                ctx.hooks["on_stream_end"](session_id="sess-pm2", turn_id="t2")
                self._wait_for_records(1, session_id="sess-pm2")
                ctx.hooks["on_stream_start"](session_id="sess-pm2", turn_id="t3")
                ctx.hooks["on_stream_delta"](
                    session_id="sess-pm2",
                    turn_id="t3",
                    kind="reasoning",
                    delta="Third chunk deduplicates same warning.",
                )
                ctx.hooks["on_stream_end"](session_id="sess-pm2", turn_id="t3")
                self._wait_for_records(2, session_id="sess-pm2")

        post_warns = [m for m in logs.output if "ctx.post_message failed" in m]
        self.assertEqual(len(post_warns), 1)
        self.assertIn("no_conversation", post_warns[0])

    def test_set_thinking_language_tool_clears_session_overrides(self) -> None:
        ctx = self._register_with_temp_store()
        handler = ctx.tools["set_thinking_language"]["handler"]
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        # Set a per-session override first, then verify tool clears it
        rt.pipeline.set_session_language("sess-override", "de")
        self.assertEqual(rt.pipeline.get_session_language("sess-override"), "de")

        res = json.loads(handler({"language": "Ukrainian"}))
        self.assertTrue(res["ok"])
        self.assertEqual(res["target_language"], "uk")
        self.assertEqual(rt.pipeline.settings.target_language, "uk")
        self.assertIsNone(rt.pipeline.get_session_language("sess-override"))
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

    def test_pre_llm_call_sets_per_session_language_and_respects_auto_detect_false(self) -> None:
        ctx = self._register_with_temp_store({"target_language": "ru"})
        hook = ctx.hooks["pre_llm_call"]
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        # Short / ambiguous / code-only / URL / path messages must NOT set override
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
            self.assertIsNone(
                rt.pipeline.get_session_language("s-lang"),
                f"Should not flip on {msg!r}",
            )

        # Clear English switch sets per-session override; global & other sessions untouched!
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Please explain how this function works and check the tests.",
            )
        )
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "en")
        self.assertIsNone(rt.pipeline.get_session_language("s-other"))
        self.assertEqual(rt.pipeline.settings.target_language, "ru")
        self.assertEqual(ctx.settings["target_language"], "ru")

        # Switching back to configured language ("ru") clears session override cleanly
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Исправь, пожалуйста, ошибку в этом файле `app.py`.",
            )
        )
        self.assertIsNone(rt.pipeline.get_session_language("s-lang"))

        # Clear Ukrainian switch
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Перевір, будь ласка, цей файл і поясни що потрібно змінити.",
            )
        )
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "uk")

        # Clear German switch
        self.assertIsNone(
            hook(
                session_id="s-lang",
                user_message="Bitte erkläre mir, wie diese Funktion funktioniert.",
            )
        )
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "de")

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
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "en")

        # Preserve region tag when detected primary matches global target_language
        rt.pipeline.update_settings(target_language="zh-cn")
        rt.pipeline.clear_session_language()
        self.assertIsNone(hook(session_id="s-lang", user_message="请解释一下这个函数是如何工作的。"))
        self.assertIsNone(rt.pipeline.get_session_language("s-lang"))
        self.assertEqual(rt.pipeline.settings.target_language, "zh-cn")

        # Japanese & Korean detection
        self.assertIsNone(
            hook(session_id="s-lang", user_message="この関数がどのように動作するか説明してください。")
        )
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "ja")
        self.assertIsNone(
            hook(session_id="s-lang", user_message="이 함수가 어떻게 작동하는지 설명해 주세요.")
        )
        self.assertEqual(rt.pipeline.get_session_language("s-lang"), "ko")

        # auto_detect_language=False disables pre_llm_call switching completely
        rt.pipeline.update_settings(auto_detect_language=False, target_language="ru")
        rt.pipeline.clear_session_language()
        self.assertIsNone(
            hook(session_id="s-lang", user_message="Please explain how this parser works.")
        )
        self.assertIsNone(rt.pipeline.get_session_language("s-lang"))

        # Disabled plugin skips auto-detection
        rt.pipeline.update_settings(auto_detect_language=True, enabled=False, target_language="ru")
        self.assertIsNone(
            hook(session_id="s-lang", user_message="Please explain how this parser works.")
        )
        self.assertIsNone(rt.pipeline.get_session_language("s-lang"))

    def test_stream_seq_separation_non_blocking_end_and_session_pruning(self) -> None:
        ctx = self._register_with_temp_store()
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        with (
            mock.patch.object(rt.pipeline, "start_stream", wraps=rt.pipeline.start_stream) as spy_start,
            mock.patch.object(rt.pipeline, "push_delta", wraps=rt.pipeline.push_delta) as spy_push,
            mock.patch.object(rt.pipeline, "end_stream", wraps=rt.pipeline.end_stream) as spy_end,
            mock.patch.object(rt.pipeline, "end_session", wraps=rt.pipeline.end_session) as spy_sess_end,
        ):
            # Set a session override to verify on_session_end clears it too
            rt.pipeline.set_session_language("sess-seq", "de")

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

        # All per-session runtime state and language overrides must be pruned atomically
        self.assertEqual(rt._sessions, {})
        self.assertIsNone(rt.pipeline.get_session_language("sess-seq"))

        records = self._wait_for_records(2, session_id="sess-seq")
        self.assertEqual({r.stream_id for r in records}, {"seq-1", "seq-2"})

    def test_slash_command_subcommands_and_session_filter(self) -> None:
        ctx = self._register_with_temp_store()
        cmd = ctx.commands["thinking-to"]["handler"]
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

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
        self.assertNotIn("mode=", status_out)
        self.assertIn("adaptive_chunking=true", status_out)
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

        # /thinking-to lang <code> clears per-session overrides too
        rt.pipeline.set_session_language("sess-a", "de")
        lang_out = cmd("lang uk")
        self.assertIn("'uk'", lang_out)
        self.assertEqual(ctx.settings["target_language"], "uk")
        self.assertIsNone(rt.pipeline.get_session_language("sess-a"))
        self.assertIn(("target_language", "uk"), ctx.set_config_calls)
        self.assertIn("invalid language", cmd("lang ???").lower())
        self.assertIn("Usage:", cmd("lang"))
        self.assertIn("Usage:", cmd("unknown-subcommand"))
        self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))

    def test_session_state_dataclass_and_multi_session_isolation(self) -> None:
        SessionState = self.plugin_mod.SessionState
        st = SessionState()
        self.assertFalse(hasattr(st, "__dict__"))  # @dataclass(slots=True)
        self.assertTrue(st.is_idle())

        # Direct helper verification
        self.assertEqual(st.next_stream_id(), "seq-1")
        st.mark_pending_reasoning("seq-1", turn_id="t-1")
        self.assertFalse(st.is_idle())
        self.assertEqual(st.pop_pending_for_text(), ["seq-1"])
        self.assertEqual(st.pending_reasoning, set())
        self.assertEqual(st.resolve_end_streams(turn_id="t-1"), ["seq-1"])
        self.assertTrue(st.is_idle())
        self.assertEqual(st.stream_seq, 1)

        # Multi-session isolation via hooks (same turn_id across two sessions & two homes)
        ctx = self._register_with_temp_store({"buffer_min_chars": 200})
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None
        delivered_keys: list[tuple[str, str, str]] = []
        delivered_lock = threading.Lock()
        delivered_done = threading.Event()

        def _on_delivered(key: tuple[str, str, str], _res: Any) -> None:
            with delivered_lock:
                delivered_keys.append(key)
                if len(delivered_keys) >= 3:
                    delivered_done.set()

        rt.pipeline._on_chunk_delivered = _on_delivered

        ctx.hooks["on_stream_start"](
            hermes_home_key="home-1", session_id="s-shared", turn_id="t-same", iteration=0
        )
        ctx.hooks["on_stream_delta"](
            hermes_home_key="home-1",
            session_id="s-shared",
            turn_id="t-same",
            iteration=0,
            kind="reasoning",
            delta="Home 1 thought.",
        )
        ctx.hooks["on_stream_start"](
            hermes_home_key="home-2", session_id="s-shared", turn_id="t-same", iteration=0
        )
        ctx.hooks["on_stream_delta"](
            hermes_home_key="home-2",
            session_id="s-shared",
            turn_id="t-same",
            iteration=0,
            kind="reasoning",
            delta="Home 2 thought.",
        )
        ctx.hooks["on_stream_start"](hermes_home_key="home-1", session_id="s-other")
        ctx.hooks["on_stream_delta"](
            hermes_home_key="home-1",
            session_id="s-other",
            kind="reasoning",
            delta="Other session seq thought.",
        )

        self.assertEqual(
            set(rt._sessions.keys()),
            {("home-1", "s-shared"), ("home-2", "s-shared"), ("home-1", "s-other")},
        )
        s1 = rt._sessions[("home-1", "s-shared")]
        s2 = rt._sessions[("home-2", "s-shared")]
        s_other = rt._sessions[("home-1", "s-other")]
        self.assertEqual(s1.turn_streams, {"t-same": ["t-same:0"]})
        self.assertEqual(s2.turn_streams, {"t-same": ["t-same:0"]})
        self.assertEqual(s_other.stream_seq, 1)
        self.assertEqual(s_other.active_stream_id, "seq-1")

        # Ending home-1/s-shared leaves home-2/s-shared and home-1/s-other untouched
        ctx.hooks["on_stream_end"](
            hermes_home_key="home-1", session_id="s-shared", turn_id="t-same", iteration=0
        )
        self.assertNotIn(("home-1", "s-shared"), rt._sessions)
        self.assertIn(("home-2", "s-shared"), rt._sessions)
        self.assertEqual(
            rt._sessions[("home-2", "s-shared")].turn_streams,
            {"t-same": ["t-same:0"]},
        )
        self.assertEqual(rt._sessions[("home-1", "s-other")].active_stream_id, "seq-1")

        # Atomic cleanup of home-1/s-other on on_session_end leaves home-2/s-shared intact
        ctx.hooks["on_session_end"](hermes_home_key="home-1", session_id="s-other")
        self.assertEqual(set(rt._sessions.keys()), {("home-2", "s-shared")})

        # Closing home-2/s-shared leaves zero leaked entries in rt._sessions
        ctx.hooks["on_stream_end"](
            hermes_home_key="home-2", session_id="s-shared", turn_id="t-same"
        )
        self.assertEqual(rt._sessions, {})

        # Wait for all 3 non-blocking worker deliveries before tearDown cleans up temp DB
        self.assertTrue(delivered_done.wait(timeout=3.0))
        records = self._wait_for_records(3)
        self.assertEqual(len(records), 3)
        self.assertEqual(
            set(delivered_keys),
            {
                ("home-1", "s-shared", "t-same:0"),
                ("home-2", "s-shared", "t-same:0"),
                ("home-1", "s-other", "seq-1"),
            },
        )
        self.assertEqual(
            {(r.hermes_home_key, r.session_id, r.stream_id) for r in records},
            {
                ("home-1", "s-shared", "t-same:0"),
                ("home-2", "s-shared", "t-same:0"),
                ("home-1", "s-other", "seq-1"),
            },
        )

    def test_session_state_turn_id_cleanup_and_explicit_stream_id(self) -> None:
        ctx = self._register_with_temp_store({"buffer_min_chars": 200})
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        assert rt is not None

        # Multiple iterations under same turn_id plus explicit stream_id under another turn
        ctx.hooks["on_stream_start"](
            hermes_home_key="h1", session_id="s1", turn_id="t-multi", iteration=0
        )
        ctx.hooks["on_stream_start"](
            hermes_home_key="h1", session_id="s1", turn_id="t-multi", iteration=1
        )
        ctx.hooks["on_stream_start"](
            hermes_home_key="h1", session_id="s1", stream_id="custom-sid", turn_id="t-custom"
        )
        state = rt._sessions[("h1", "s1")]
        self.assertEqual(state.turn_streams["t-multi"], ["t-multi:0", "t-multi:1"])
        self.assertEqual(state.turn_streams["t-custom"], ["custom-sid"])

        # Closing explicit stream_id removes only its turn_streams entry inside this session
        ctx.hooks["on_stream_end"](
            hermes_home_key="h1", session_id="s1", stream_id="custom-sid"
        )
        self.assertNotIn("t-custom", state.turn_streams)
        self.assertEqual(state.turn_streams["t-multi"], ["t-multi:0", "t-multi:1"])
        self.assertIn(("h1", "s1"), rt._sessions)

        # Closing iteration 0 leaves iteration 1 tracked
        ctx.hooks["on_stream_end"](
            hermes_home_key="h1", session_id="s1", turn_id="t-multi", iteration=0
        )
        self.assertEqual(state.turn_streams["t-multi"], ["t-multi:1"])
        self.assertIn(("h1", "s1"), rt._sessions)

        # Closing iteration 1 makes state idle (stream_seq == 0) -> auto-pruned from _sessions
        ctx.hooks["on_stream_end"](
            hermes_home_key="h1", session_id="s1", turn_id="t-multi", iteration=1
        )
        self.assertEqual(rt._sessions, {})

        # Calling on_stream_end for an untracked session never leaks into rt._sessions
        ctx.hooks["on_stream_end"](
            hermes_home_key="h1", session_id="s-never-started", turn_id="t-ghost", iteration=0
        )
        self.assertEqual(rt._sessions, {})

    def test_deepl_backend_full_plugin_lifecycle_status_code_masking_and_456(
        self,
    ) -> None:
        bt = chr(96)
        deepl_requests: list[dict[str, Any]] = []
        deepl_state: dict[str, Any] = {"status": 200}

        class _DeepLHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                deepl_requests.append(
                    {"path": self.path, "headers": hdrs, "body": body}
                )
                if deepl_state["status"] != 200:
                    err = b'{"message": "Quota exceeded"}'
                    self.send_response(deepl_state["status"])
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                src = body["text"][0]
                lang = body["target_lang"]
                payload = json.dumps(
                    {"translations": [{"text": f"[DEEPL:{lang}] {src}"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        deepl_srv = ThreadingHTTPServer(("127.0.0.1", 0), _DeepLHandler)
        d_host, d_port = deepl_srv.server_address
        deepl_url = f"http://{d_host}:{d_port}/v2"
        d_thread = threading.Thread(target=deepl_srv.serve_forever, daemon=True)
        d_thread.start()

        try:
            with mock.patch(
                "thinking_to.settings._default_get_secret",
                side_effect=lambda name, default=None: (
                    "plugin-free-secret:fx" if name == "DEEPL_API_KEY" else default
                ),
            ):
                ctx = self._register_with_temp_store(
                    {
                        "translator_backend": "deepl",
                        "translator_url": deepl_url,
                        "api_key_env": "DEEPL_API_KEY",
                        "target_language": "et",
                        "buffer_min_chars": 20,
                        "buffer_max_chars": 200,
                    }
                )

            cmd = ctx.commands["thinking-to"]["handler"]
            status_out = cmd("status")
            self.assertIn("thinking-to: on", status_out)
            self.assertIn("backend=deepl", status_out)
            self.assertIn("target_language=et", status_out)
            self.assertIn(f"translator_url={deepl_url}", status_out)
            self.assertNotIn("translator_model=", status_out)
            self.assertIn("circuit_open=false", status_out)

            # 1) Translate reasoning with inline code + POSIX path into Estonian ("ET")
            ctx.hooks["on_stream_start"](session_id="s-deepl", turn_id="t1")
            ctx.hooks["on_stream_delta"](
                session_id="s-deepl",
                turn_id="t1",
                kind="reasoning",
                delta=f"Inspect {bt}load_settings(){bt} inside thinking_to/settings.py first.",
            )
            ctx.hooks["on_stream_end"](session_id="s-deepl", turn_id="t1")
            recs = self._wait_for_records(1, session_id="s-deepl")
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].model, "deepl-free")
            self.assertIn("[DEEPL:ET]", recs[0].translated_text)
            self.assertIn(f"{bt}load_settings(){bt}", recs[0].translated_text)
            self.assertIn("thinking_to/settings.py", recs[0].translated_text)
            self.assertTrue(
                any(
                    f"{bt}load_settings(){bt}" in msg and "[DEEPL:ET]" in msg
                    for msg in ctx.posted_messages
                )
            )

            self.assertEqual(len(deepl_requests), 1)
            self.assertEqual(
                deepl_requests[0]["headers"]["authorization"],
                "DeepL-Auth-Key plugin-free-secret:fx",
            )
            self.assertEqual(deepl_requests[0]["body"]["target_lang"], "ET")
            self.assertEqual(deepl_requests[0]["body"]["tag_handling"], "xml")
            self.assertNotIn("load_settings()", deepl_requests[0]["body"]["text"][0])

            # 2) Auto-detect Finnish user message -> per-session switch to FI
            ctx.hooks["pre_llm_call"](
                session_id="s-deepl",
                user_message="Voisitko selittää miten tämä funktio toimii ja tarkistaa testit?",
            )
            ctx.hooks["on_stream_start"](session_id="s-deepl", turn_id="t2")
            ctx.hooks["on_stream_delta"](
                session_id="s-deepl",
                turn_id="t2",
                kind="reasoning",
                delta="Reviewing the Finnish explanation details carefully.",
            )
            ctx.hooks["on_stream_end"](session_id="s-deepl", turn_id="t2")
            recs2 = self._wait_for_records(2, session_id="s-deepl")
            self.assertEqual(len(recs2), 2)
            self.assertEqual(deepl_requests[-1]["body"]["target_lang"], "FI")

            # 3) HTTP 456 quota exceeded -> logs warning, fails open, status shows circuit_open=true
            deepl_state["status"] = 456
            with self.assertLogs("thinking_to", level="WARNING") as logs:
                ctx.hooks["on_stream_start"](session_id="s-quota", turn_id="t3")
                ctx.hooks["on_stream_delta"](
                    session_id="s-quota",
                    turn_id="t3",
                    kind="reasoning",
                    delta="Quota limit hit during translation.",
                )
                ctx.hooks["on_stream_end"](session_id="s-quota", turn_id="t3")
                q_recs = self._wait_for_records(1, session_id="s-quota")

            self.assertTrue(any("HTTP 456" in m for m in logs.output))
            self.assertEqual(len(q_recs), 1)
            self.assertTrue(q_recs[0].fallback)
            self.assertEqual(
                q_recs[0].translated_text,
                "Quota limit hit during translation.",
            )
            status_open = cmd("status")
            self.assertIn("circuit_open=true", status_open)
            self.assertIn("circuit breaker is open", status_open.lower())
        finally:
            deepl_srv.shutdown()
            deepl_srv.server_close()
            d_thread.join(timeout=2.0)

    def test_deepl_status_shows_auto_resolved_free_url_when_translator_url_omitted(
        self,
    ) -> None:
        with mock.patch(
            "thinking_to.settings._default_get_secret",
            side_effect=lambda name, default=None: (
                "auto-free-key:fx" if name == "DEEPL_API_KEY" else default
            ),
        ):
            ctx = self._register_with_temp_store(
                {
                    "translator_backend": "deepl",
                    "api_key_env": "DEEPL_API_KEY",
                    "target_language": "ru",
                },
                include_translator_url=False,
            )

        status_out = ctx.commands["thinking-to"]["handler"]("status")
        self.assertIn("backend=deepl", status_out)
        self.assertIn(
            "translator_url=https://api-free.deepl.com/v2/translate",
            status_out,
        )
        self.assertNotIn("translator_model=", status_out)
        self.assertNotIn("warning:", status_out)

    def test_gemini_backend_end_to_end_and_runtime_backend_model_switching(
        self,
    ) -> None:
        gemini_requests: list[dict[str, Any]] = []

        class _GeminiHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                gemini_requests.append(
                    {"path": self.path, "headers": hdrs, "body": body}
                )
                user_text = body["contents"][0]["parts"][0]["text"]
                if "<text>\n" in user_text and user_text.endswith("\n</text>"):
                    inner = user_text.rsplit("<text>\n", 1)[1][: -len("\n</text>")]
                else:
                    inner = user_text
                payload = json.dumps(
                    {
                        "candidates": [
                            {
                                "finishReason": "STOP",
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": f"[GEMINI-E2E] {inner}"}],
                                },
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        gem_srv = ThreadingHTTPServer(("127.0.0.1", 0), _GeminiHandler)
        g_host, g_port = gem_srv.server_address
        gem_url = f"http://{g_host}:{g_port}/v1beta"
        g_thread = threading.Thread(target=gem_srv.serve_forever, daemon=True)
        g_thread.start()

        try:
            # 1) Start on Gemini backend with omitted translator_model -> defaults to gemini-2.5-flash-lite
            with mock.patch(
                "thinking_to.settings._default_get_secret",
                side_effect=lambda name, default=None: (
                    "AIzaPluginTestKey" if name == "GEMINI_API_KEY" else default
                ),
            ):
                ctx = _MockPluginContext(
                    {
                        "translator_backend": "gemini",
                        "translator_url": gem_url,
                        "api_key_env": "GEMINI_API_KEY",
                        "target_language": "ru",
                        "buffer_min_chars": 20,
                        "buffer_max_chars": 200,
                        "flush_idle_ms": 0,
                    }
                )
                self.ctx = ctx
                self.plugin_mod.register(ctx)
                self._attach_temp_store()

            cmd = ctx.commands["thinking-to"]["handler"]
            self.assertIn("backend", ctx.commands["thinking-to"]["args_hint"])
            self.assertIn("model", ctx.commands["thinking-to"]["args_hint"])

            status_out = cmd("status")
            self.assertIn("thinking-to: on", status_out)
            self.assertIn("backend=gemini", status_out)
            self.assertIn("translator_model=gemini-2.5-flash-lite", status_out)
            self.assertIn(f"translator_url={gem_url}", status_out)
            self.assertNotIn("warning:", status_out)

            # End-to-end reasoning translation on Gemini 2.5 Flash-Lite
            ctx.hooks["on_stream_start"](session_id="s-gem", turn_id="t1")
            ctx.hooks["on_stream_delta"](
                session_id="s-gem",
                turn_id="t1",
                kind="reasoning",
                delta="Analyzing native Gemini plugin stream.",
            )
            ctx.hooks["on_stream_end"](session_id="s-gem", turn_id="t1")
            recs = self._wait_for_records(1, session_id="s-gem")
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].model, "gemini-2.5-flash-lite")
            self.assertIn("[GEMINI-E2E]", recs[0].translated_text)
            self.assertEqual(
                gemini_requests[0]["headers"]["x-goog-api-key"],
                "AIzaPluginTestKey",
            )
            self.assertEqual(
                gemini_requests[0]["body"]["generationConfig"]["thinkingConfig"],
                {"thinkingBudget": 0},
            )

            # 2) /thinking-to model <model_id> switches model at runtime & persists translator_model (never "model")
            self.assertIn("Usage:", cmd("model"))
            m_out = cmd("model gemini-3.1-flash-lite")
            self.assertIn("gemini-3.1-flash-lite", m_out)
            self.assertEqual(ctx.settings["translator_model"], "gemini-3.1-flash-lite")
            self.assertIn(("translator_model", "gemini-3.1-flash-lite"), ctx.set_config_calls)

            ctx.hooks["on_stream_start"](session_id="s-gem", turn_id="t2")
            ctx.hooks["on_stream_delta"](
                session_id="s-gem",
                turn_id="t2",
                kind="reasoning",
                delta="Testing switched Gemini 3.1 Flash-Lite model.",
            )
            ctx.hooks["on_stream_end"](session_id="s-gem", turn_id="t2")
            recs2 = self._wait_for_records(2, session_id="s-gem")
            self.assertEqual(len(recs2), 2)
            self.assertEqual(
                gemini_requests[-1]["path"],
                "/v1beta/models/gemini-3.1-flash-lite:generateContent",
            )
            self.assertEqual(
                gemini_requests[-1]["body"]["generationConfig"]["thinkingConfig"],
                {"thinkingLevel": "MINIMAL"},
            )

            # 3) /thinking-to backend validation & preserving custom model vs switching default model
            self.assertIn("Usage:", cmd("backend"))
            self.assertIn("invalid backend", cmd("backend unsupported").lower())

            # Custom model ("gemini-3.1-flash-lite") is preserved when switching backend
            b_openai = cmd("backend openai")
            self.assertIn("'openai'", b_openai)
            self.assertEqual(ctx.settings["translator_backend"], "openai")
            self.assertEqual(ctx.settings["translator_model"], "gemini-3.1-flash-lite")

            # Set openai default model, then switch to gemini -> auto-switches to gemini-2.5-flash-lite & re-resolves secret
            cmd("model openai/gpt-oss-120b")
            with mock.patch(
                "thinking_to.settings._default_get_secret",
                side_effect=lambda name, default=None: (
                    "AIzaRefreshedKey" if name == "GEMINI_API_KEY" else default
                ),
            ):
                b_gem = cmd("backend gemini")
            self.assertIn("'gemini'", b_gem)
            self.assertIn("gemini-2.5-flash-lite", b_gem)
            self.assertEqual(ctx.settings["translator_backend"], "gemini")
            self.assertEqual(ctx.settings["translator_model"], "gemini-2.5-flash-lite")
            rt = self.plugin_mod._RUNTIME_SLOT.peek()
            assert rt is not None
            self.assertEqual(rt.pipeline.settings.api_key, "AIzaRefreshedKey")

            # Switch from gemini (on its default) back to openai -> switches back to openai/gpt-oss-120b
            b_back = cmd("backend openai")
            self.assertIn("openai/gpt-oss-120b", b_back)
            self.assertEqual(ctx.settings["translator_model"], "openai/gpt-oss-120b")

            # Reserved key "model" must NEVER be written
            self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))
            self.assertNotIn("model", ctx.settings)
        finally:
            gem_srv.shutdown()
            gem_srv.server_close()
            g_thread.join(timeout=2.0)

    def test_runtime_backend_switch_surfaces_missing_config_and_secret_warnings(
        self,
    ) -> None:
        # Start on openai without api_key_env -> switching to gemini surfaces missing api_key_env warning
        ctx = self._register_with_temp_store({"target_language": "ru"})
        cmd = ctx.commands["thinking-to"]["handler"]

        out = cmd("backend gemini")
        self.assertIn("'gemini'", out)
        self.assertIn("warning:", out)
        self.assertIn("api_key_env", out)

        # Start with api_key_env set but unresolved -> switching to gemini surfaces Gemini secret warning
        ctx.trigger_unload()
        ctx2 = self._register_with_temp_store(
            {"target_language": "ru", "api_key_env": "GEMINI_API_KEY"},
            include_translator_url=False,
        )
        cmd2 = ctx2.commands["thinking-to"]["handler"]
        with mock.patch(
            "thinking_to.settings._default_get_secret",
            return_value=None,
        ):
            out2 = cmd2("backend gemini")
        self.assertIn("GEMINI_API_KEY", out2)
        self.assertIn("Gemini", out2)
        self.assertIn("https://generativelanguage.googleapis.com/v1beta", out2)


if __name__ == "__main__":
    unittest.main()
