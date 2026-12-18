# `thinking-to`

Real-time reasoning translator plugin for **Hermes Agent** (Plugin Manifest v2, Python 3.11+, pure stdlib).

`thinking-to` translates an LLM's internal reasoning stream (`reasoning` / `<think>` / `thinkingConfig`) into a target language (default: `ru`) using a fast translator model (default: `openai/gpt-oss-120b`), while preserving:

- **Provider history & signatures intact:** Only a UI/observer copy is translated. Original `assistant_msg["reasoning"]`, Gemini `thoughtSignature`, Anthropic `thinking`/`signature`, and Bedrock/OpenAI `reasoningContent` sent back to the provider are never modified.
- **Zero-latency skip:** Text already written in the target script (e.g. Cyrillic ratio `>= 0.35` after stripping code blocks, inline code, paths, and URLs) passes through without an LLM call.
- **No recursion:** Translator calls go directly over HTTP (`POST <base_url>/chat/completions`) outside `AIAgent`, with `reasoning_effort: "none"` and no `reasoning_callback`.
- **Fail-open by default:** Network errors, HTTP errors, timeouts, or malformed responses return the original reasoning text instead of blocking the stream.

---

## Installation

Install from the local plugin directory:

```bash
hermes plugins install C:\Java\go\thinking_to
```

Or link/copy the directory into `~/.hermes/plugins/thinking-to` and validate the manifest and Public Plugin API compliance:

```bash
hermes plugins validate C:\Java\go\thinking_to
```

---

## Configuration (`config.yaml`)

Configure under `plugins.entries.thinking-to.settings` in `~/.hermes/config.yaml`.

To receive reasoning stream deltas in **observer** mode on stock Hermes Agent, enable `plugins.stream_reasoning_deltas: true`:

```yaml
plugins:
  stream_reasoning_deltas: true
  # Optional: works in both in_process and host isolation
  isolation: host
  entries:
    thinking-to:
      enabled: true
      settings:
        enabled: true
        target_language: "ru"
        mode: "auto" # auto | observer | display_transform
        provider_base_url: "https://openrouter.ai/api/v1"
        model: "openai/gpt-oss-120b"
        api_key_env: "OPENROUTER_API_KEY"
        reasoning_effort: "none"
        skip_if_target_script_ratio: 0.35
        buffer_min_chars: 120
        buffer_max_chars: 450
        flush_idle_ms: 700
        timeout_s: 6.0
        preserve_original_on_error: true
        keep_history_count: 50
        write_live_log: true

# Optional tip for observer mode: hide raw English reasoning in the main UI
# while tailing live.log or inspecting /thinking-to last:
display:
  show_reasoning: false
```

### Secrets & `auxiliary` Fallback

- **Never put raw API keys in `config.yaml` or `plugin.yaml`.** Set `api_key_env` to the secret name (for example `OPENROUTER_API_KEY`), stored in Hermes's secret store / `.env`, which the plugin reads strictly via `agent.secret_scope.get_secret(...)`.
- If `provider_base_url`, `model`, `api_key_env`, `timeout_s`, or `reasoning_effort` are left empty/unset, `settings.py` falls back to configured blocks in `auxiliary` from `config.yaml` (otherwise `model` defaults to `"openai/gpt-oss-120b"` and `reasoning_effort` defaults to `"none"`).

---

## Integration Modes

- **`observer` (works out of the box on stock Hermes):** Subscribes to `on_stream_start`, `on_stream_delta`, `on_stream_end`, and `on_session_end`. Translates chunks asynchronously in FIFO order per `(hermes_home_key, session_id, stream_id)`, persists entries to SQLite (`plugin_db("thinking-to")`), and optionally appends to `live.log`.
- **`display_transform` (Stage 3 optional core hook):** Registers `transform_reasoning_display` (`phase="delta" | "flush"`) so translated chunks replace the displayed reasoning text in-place before `reasoning_callback` runs in CLI / Desktop / Gateway, without altering stored `assistant_msg` fields or replay signatures.
- **`auto` (default):** Uses `display_transform` when the core hook is active and falls back cleanly to `observer` mode on stock Hermes.

---

## Commands & Live Log

Use the `/thinking-to` slash command inside Hermes:

- `/thinking-to status` — current mode, translator model, and translation/skip/fallback/latency statistics.
- `/thinking-to last [N]` — show the last `N` translated thought entries from SQLite history.
- `/thinking-to on` | `/thinking-to off` — enable or disable translation.
- `/thinking-to lang <code>` — change the target language (e.g. `ru`, `uk`, `en`, `de`).

When `write_live_log: true`, translated reasoning chunks are appended in real time to:

```text
<hermes_home>/plugin-data/thinking-to/live.log
```

On Windows PowerShell, tail it in a second terminal with:

```powershell
Get-Content "$env:USERPROFILE\.hermes\plugin-data\thinking-to\live.log" -Wait -Tail 30
```

---

## Host Isolation Compatibility

`thinking-to` uses only stdlib (`urllib.request`, `sqlite3`, `json`, `re`, `dataclasses`) and Hermes Public Plugin APIs (`ctx.get_config`, `ctx.set_config`, `ctx.register_command`, `ctx.register_hook`, `hermes_cli.config`, `agent.secret_scope.get_secret`, `plugins.plugin_storage`, `agent.memory_provider.spawn_context_thread`, `hermes_constants.hermes_home_key`), so it is compatible with both `plugins.isolation: in_process` and `plugins.isolation: host`.

---

## Development & Tests

Run unit tests (uses local `http.server` mocks and in-memory/temp SQLite, no network calls):

```bash
uv run --with pytest python -m pytest
```
