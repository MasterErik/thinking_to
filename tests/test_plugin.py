"""Integration tests for the root Hermes plugin entry point (__init__.py)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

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
        self.commands: dict[str, dict[str, Any]] = {}
        self.unload_callbacks: list[Callable[[], None]] = []
        self.set_config_calls: list[tuple[str, Any]] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        self.set_config_calls.append((key, value))
        self.settings[key] = value

    def register_hook(
        self,
        hook_name: str,
        callback: Callable[..., Any],
        *,
        hold_stream: bool = False,
    ) -> None:
        del hold_stream
        self.hooks[hook_name] = callback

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
        state = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                state.requests.append(body)

                if state.fail_mode:
                    err = b'{"error": {"message": "simulated failure"}}'
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                user_text = body["messages"][1]["content"]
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
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.ctx: Optional[_MockPluginContext] = None
        # Ensure clean singleton slot before each test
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
    ) -> _MockPluginContext:
        cfg = {
            "provider_base_url": self.server.base_url,
            "model": "openai/gpt-oss-120b",
            "target_language": "ru",
            "buffer_min_chars": 20,
            "buffer_max_chars": 120,
            "flush_idle_ms": 0,
            "write_live_log": True,
        }
        if settings:
            cfg.update(settings)
        ctx = _MockPluginContext(cfg)
        self.ctx = ctx
        self.plugin_mod.register(ctx)

        runtime = self.plugin_mod._RUNTIME_SLOT.peek()
        assert runtime is not None
        # Redirect ThoughtStore to isolated temp dir so tests never touch user ~/.hermes
        temp_store = ThoughtStore(
            keep_history_count=runtime.pipeline.settings.keep_history_count,
            write_live_log=runtime.pipeline.settings.write_live_log,
            data_dir=self.tmp_path,
        )
        runtime.pipeline._store = temp_store
        runtime.pipeline._owns_store = True
        return ctx

    def test_register_hooks_kwargs_command_and_unload(self) -> None:
        ctx = self._register_with_temp_store()
        expected_hooks = {
            "on_stream_start",
            "on_stream_delta",
            "on_stream_end",
            "on_session_end",
            "transform_reasoning_display",
        }
        self.assertEqual(set(ctx.hooks.keys()), expected_hooks)

        for name, fn in ctx.hooks.items():
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self.assertTrue(has_var_kw, f"Hook {name} must accept **kwargs")

        self.assertIn("thinking-to", ctx.commands)
        self.assertEqual(ctx.commands["thinking-to"]["busy_policy"], "dispatch")
        self.assertEqual(len(ctx.unload_callbacks), 1)
        self.assertIsNotNone(self.plugin_mod._RUNTIME_SLOT.peek())

        ctx.trigger_unload()
        self.assertIsNone(self.plugin_mod._RUNTIME_SLOT.peek())

    def test_observer_mode_flow_and_ignores_text_deltas(self) -> None:
        ctx = self._register_with_temp_store({"mode": "observer"})

        ctx.hooks["on_stream_start"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            surface="cli",
        )
        # Normal text delta must be ignored
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            kind="text",
            delta="Regular user answer should not be translated.",
        )
        # Reasoning delta should be buffered & translated
        ctx.hooks["on_stream_delta"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            kind="reasoning",
            delta="Let us inspect `main.py` before making edits. ",
        )
        ctx.hooks["on_stream_end"](
            session_id="sess-obs",
            turn_id="turn-1",
            iteration=0,
            finished=True,
        )

        self.assertEqual(len(self.server.requests), 1)
        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        records = rt.pipeline.store.get_last(limit=5, session_id="sess-obs")
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0].translated_text.startswith("[RU] "))
        self.assertIn("`main.py`", records[0].translated_text)
        self.assertTrue((self.tmp_path / "live.log").exists())

        # In observer mode, transform_reasoning_display passes delta through untouched
        self.assertEqual(
            ctx.hooks["transform_reasoning_display"](
                session_id="sess-obs",
                text="passthrough",
                phase="delta",
            ),
            "passthrough",
        )
        self.assertEqual(
            ctx.hooks["transform_reasoning_display"](
                session_id="sess-obs",
                text="ignored",
                phase="flush",
            ),
            "",
        )

    def test_display_transform_and_auto_dedup(self) -> None:
        ctx = self._register_with_temp_store({"mode": "auto", "buffer_min_chars": 20})

        # Short delta buffers and returns ""
        out1 = ctx.hooks["transform_reasoning_display"](
            session_id="sess-auto",
            turn_id="t1",
            iteration=0,
            text="Inspecting ",
            phase="delta",
            model="claude",
            provider="anthropic",
        )
        self.assertEqual(out1, "")

        # Queued observer events arriving for the same stream in auto mode must be skipped
        ctx.hooks["on_stream_start"](session_id="sess-auto", turn_id="t1", iteration=0)
        ctx.hooks["on_stream_delta"](
            session_id="sess-auto",
            turn_id="t1",
            iteration=0,
            kind="reasoning",
            delta="Inspecting the repository.",
        )

        # Complete sentence on display transform emits translation
        out2 = ctx.hooks["transform_reasoning_display"](
            session_id="sess-auto",
            turn_id="t1",
            iteration=0,
            text="the repository now. Continuing verification.",
            phase="delta",
        )
        self.assertEqual(out2, "[RU] Inspecting the repository now. ")

        out3 = ctx.hooks["transform_reasoning_display"](
            session_id="sess-auto",
            turn_id="t1",
            iteration=0,
            text="",
            phase="flush",
        )
        self.assertEqual(out3, "[RU] Continuing verification.")

        ctx.hooks["on_stream_end"](session_id="sess-auto", turn_id="t1", iteration=0)
        # Only the 2 transform_reasoning_display chunks hit the translator (observer was skipped)
        self.assertEqual(len(self.server.requests), 2)

        # Subsequent stream using observer-only works normally
        ctx.hooks["on_stream_start"](session_id="sess-auto", turn_id="t2", iteration=0)
        ctx.hooks["on_stream_delta"](
            session_id="sess-auto",
            turn_id="t2",
            iteration=0,
            kind="reasoning",
            delta="Second turn reasoning only via observer.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-auto", turn_id="t2", iteration=0)
        self.assertEqual(len(self.server.requests), 3)

        ctx.hooks["on_session_end"](session_id="sess-auto", completed=True)

    def test_display_transform_fail_open_on_error(self) -> None:
        ctx = self._register_with_temp_store(
            {
                "mode": "display_transform",
                "buffer_min_chars": 15,
                "preserve_original_on_error": False,
            }
        )
        self.server.fail_mode = True
        # Even with preserve_original_on_error=False in settings, the UI hook itself
        # must remain strictly fail-open so stream_delivery never breaks.
        res = ctx.hooks["transform_reasoning_display"](
            session_id="sess-err",
            text="Checking error resilience. ",
            phase="delta",
        )
        self.assertEqual(res, "Checking error resilience. ")

    def test_slash_command_subcommands(self) -> None:
        ctx = self._register_with_temp_store()
        cmd = ctx.commands["thinking-to"]["handler"]

        empty_last = cmd("last")
        self.assertIn("no translated reasoning", empty_last.lower())

        # Record two entries via observer
        ctx.hooks["on_stream_delta"](
            session_id="sess-cmd",
            turn_id="t1",
            kind="reasoning",
            delta="First thought for command test.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-cmd", turn_id="t1")

        status_out = cmd("status")
        self.assertIn("thinking-to: on", status_out)
        self.assertIn("model=openai/gpt-oss-120b", status_out)
        self.assertIn("translated=1", status_out)

        last_out = cmd("last 1")
        self.assertIn("[RU] First thought for command test.", last_out)

        self.assertIn("positive integer", cmd("last 0"))

        off_out = cmd("off")
        self.assertIn("disabled", off_out)
        self.assertEqual(ctx.settings["enabled"], False)
        self.assertIn(("enabled", False), ctx.set_config_calls)

        # Disabled plugin passes transform text unchanged
        self.assertEqual(
            ctx.hooks["transform_reasoning_display"](text="Raw text", phase="delta"),
            "Raw text",
        )

        on_out = cmd("on")
        self.assertIn("enabled", on_out)
        self.assertEqual(ctx.settings["enabled"], True)

        lang_out = cmd("lang uk")
        self.assertIn("'uk'", lang_out)
        self.assertEqual(ctx.settings["target_language"], "uk")
        self.assertIn(("target_language", "uk"), ctx.set_config_calls)

        self.assertIn("Usage:", cmd("lang"))
        self.assertIn("Usage:", cmd("unknown-subcommand"))


if __name__ == "__main__":
    unittest.main()
