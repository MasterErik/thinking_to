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


class _MockPluginLlm:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self.fail_mode = False

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append((messages, kwargs))
        if self.fail_mode:
            raise RuntimeError("simulated ctx.llm failure")
        user_text = messages[1]["content"]
        return type(
            "_Result",
            (),
            {"text": f"[RU] {user_text}", "model": "openai/gpt-oss-120b"},
        )()


class _MockPluginContext:
    def __init__(
        self,
        settings: Optional[dict[str, Any]] = None,
        *,
        llm: Optional[Any] = None,
    ) -> None:
        self.plugin_id = "thinking-to"
        self.settings: dict[str, Any] = dict(settings or {})
        self.hooks: dict[str, Callable[..., Any]] = {}
        self.commands: dict[str, dict[str, Any]] = {}
        self.auxiliary_tasks: dict[str, dict[str, Any]] = {}
        self.unload_callbacks: list[Callable[[], None]] = []
        self.get_config_calls: list[str] = []
        self.set_config_calls: list[tuple[str, Any]] = []
        self.llm = llm if llm is not None else _MockPluginLlm()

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
        *,
        include_base_url: bool = True,
        llm: Optional[Any] = None,
    ) -> _MockPluginContext:
        cfg: dict[str, Any] = {
            "translator_model": "openai/gpt-oss-120b",
            "target_language": "ru",
            "buffer_min_chars": 20,
            "buffer_max_chars": 120,
            "flush_idle_ms": 0,
            "write_live_log": True,
        }
        if include_base_url:
            cfg["provider_base_url"] = self.server.base_url
        if settings:
            cfg.update(settings)
        ctx = _MockPluginContext(cfg, llm=llm)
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

    def test_register_hooks_kwargs_aux_task_command_and_unload(self) -> None:
        ctx = self._register_with_temp_store()
        expected_hooks = {
            "on_stream_start",
            "on_stream_delta",
            "on_stream_end",
            "on_session_end",
        }
        self.assertEqual(set(ctx.hooks.keys()), expected_hooks)
        self.assertNotIn("transform_reasoning_display", ctx.hooks)

        # Reserved key "model" must never be read or written via ctx config APIs
        self.assertNotIn("model", ctx.get_config_calls)
        self.assertIn("translator_model", ctx.get_config_calls)
        self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))

        for name, fn in ctx.hooks.items():
            sig = inspect.signature(fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self.assertTrue(has_var_kw, f"Hook {name} must accept **kwargs")

        self.assertIn("thinking_to", ctx.auxiliary_tasks)
        aux_task = ctx.auxiliary_tasks["thinking_to"]
        self.assertEqual(
            aux_task["defaults"],
            {
                "model": "openai/gpt-oss-120b",
                "reasoning_effort": "none",
                "timeout": 6.0,
                "extra_body": {"reasoning": {"enabled": False}},
            },
        )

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

    def test_ctx_llm_auxiliary_task_flow_and_fail_open(self) -> None:
        llm = _MockPluginLlm()
        ctx = self._register_with_temp_store(include_base_url=False, llm=llm)

        ctx.hooks["on_stream_start"](session_id="sess-llm", turn_id="t1", iteration=0)
        ctx.hooks["on_stream_delta"](
            session_id="sess-llm",
            turn_id="t1",
            iteration=0,
            kind="reasoning",
            delta="Checking `settings.py` through ctx.llm auxiliary task.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-llm", turn_id="t1", iteration=0)

        self.assertEqual(len(self.server.requests), 0)
        self.assertEqual(len(llm.calls), 1)
        _msgs, kwargs = llm.calls[0]
        self.assertEqual(kwargs["task"], "thinking_to")
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["timeout"], 6.0)
        self.assertNotIn("model", kwargs)
        self.assertNotIn("provider", kwargs)

        rt = self.plugin_mod._RUNTIME_SLOT.peek()
        records = rt.pipeline.store.get_last(limit=5, session_id="sess-llm")
        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0].translated_text,
            "[RU] Checking `settings.py` through ctx.llm auxiliary task.",
        )
        self.assertFalse(records[0].fallback)

        # Fail-open when ctx.llm raises
        llm.fail_mode = True
        ctx.hooks["on_stream_start"](session_id="sess-llm-err", turn_id="t2", iteration=0)
        ctx.hooks["on_stream_delta"](
            session_id="sess-llm-err",
            turn_id="t2",
            iteration=0,
            kind="reasoning",
            delta="Fallback preserves original reasoning text.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-llm-err", turn_id="t2", iteration=0)

        err_records = rt.pipeline.store.get_last(limit=5, session_id="sess-llm-err")
        self.assertEqual(len(err_records), 1)
        self.assertEqual(
            err_records[0].translated_text,
            "Fallback preserves original reasoning text.",
        )
        self.assertTrue(err_records[0].fallback)

    def test_slash_command_subcommands(self) -> None:
        ctx = self._register_with_temp_store()
        cmd = ctx.commands["thinking-to"]["handler"]

        empty_last = cmd("last")
        self.assertIn("no translated reasoning", empty_last.lower())

        # Record entry via observer
        ctx.hooks["on_stream_delta"](
            session_id="sess-cmd",
            turn_id="t1",
            kind="reasoning",
            delta="First thought for command test.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-cmd", turn_id="t1")

        status_out = cmd("status")
        self.assertIn("thinking-to: on", status_out)
        self.assertIn("mode=observer", status_out)
        self.assertIn("translator_model=openai/gpt-oss-120b", status_out)
        self.assertIn("translated=1", status_out)

        last_out = cmd("last 1")
        self.assertIn("[RU] First thought for command test.", last_out)

        self.assertIn("positive integer", cmd("last 0"))

        off_out = cmd("off")
        self.assertIn("disabled", off_out)
        self.assertEqual(ctx.settings["enabled"], False)
        self.assertIn(("enabled", False), ctx.set_config_calls)

        # Disabled plugin ignores reasoning deltas
        ctx.hooks["on_stream_delta"](
            session_id="sess-cmd",
            turn_id="t2",
            kind="reasoning",
            delta="Should be ignored while disabled.",
        )
        ctx.hooks["on_stream_end"](session_id="sess-cmd", turn_id="t2")
        self.assertEqual(len(self.server.requests), 1)

        on_out = cmd("on")
        self.assertIn("enabled", on_out)
        self.assertEqual(ctx.settings["enabled"], True)

        lang_out = cmd("lang uk")
        self.assertIn("'uk'", lang_out)
        self.assertEqual(ctx.settings["target_language"], "uk")
        self.assertIn(("target_language", "uk"), ctx.set_config_calls)
        self.assertTrue(all(k != "model" for k, _ in ctx.set_config_calls))

        self.assertIn("Usage:", cmd("lang"))
        self.assertIn("Usage:", cmd("unknown-subcommand"))


if __name__ == "__main__":
    unittest.main()
