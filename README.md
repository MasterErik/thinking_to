# `thinking-to`

Real-time reasoning translator plugin for **Hermes Agent** (Plugin Manifest v2, Python 3.11+, pure stdlib).

`thinking-to` translates an LLM's internal reasoning stream (`kind="reasoning"`) into a target language (default: `ru`) using a fast translator model (default: `openai/gpt-oss-120b`), while preserving:

- **Provider history & signatures intact:** Only an observer copy is translated. Original `assistant_msg["reasoning"]`, Gemini `thoughtSignature`, Anthropic `thinking`/`signature`, and Bedrock/OpenAI `reasoningContent` sent back to the provider are never modified.
- **Zero-latency skip when blank or English:** Because reasoning models think in English, chunks are skipped with zero LLM calls (`skipped=True`) when the text is blank or `target_language` is English (`en`). There is no separate script-ratio filter.
- **No recursion:** Calls the configured OpenAI-compatible `translator_url` directly over a per-thread HTTP/1.1 keep-alive pool (`http.client`) outside `AIAgent`, with no `reasoning_callback` and reasoning disabled on the translator request (`reasoning_effort: "none"` and `reasoning: {"enabled": false}` in `auto` mode, with a single soft HTTP 400 retry stripping rejected reasoning parameters).
- **Fail-open by default:** Network errors, HTTP errors, timeouts, or malformed responses return the original reasoning text (`fallback=True`) instead of blocking the stream.
- **Dynamic language switching:** Switch translation language manually via `/thinking-to lang <code>`, programmatically by the model via the `set_thinking_language` tool, or automatically from the user's message language via the `pre_llm_call` observer hook.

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

To receive reasoning stream deltas on stock Hermes Agent (v0.23.6+, **no core patches required**), enable `plugins.stream_reasoning_deltas: true` and set the **required** `translator_url`:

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
        mode: "observer"
        # Required OpenAI-compatible endpoint URL for the translator model
        translator_url: "https://openrouter.ai/api/v1"
        translator_model: "openai/gpt-oss-120b"
        # Name of the secret/env variable resolved via agent.secret_scope.get_secret
        api_key_env: "OPENROUTER_API_KEY"
        reasoning_effort: "none"
        buffer_min_chars: 120
        buffer_max_chars: 450
        flush_idle_ms: 700
        timeout_s: 6.0
        preserve_original_on_error: true
        keep_history_count: 50
        write_live_log: true

# Optional tip: hide raw English reasoning in the main UI
# while tailing live.log or inspecting /thinking-to last:
display:
  show_reasoning: false
```

### Required `translator_url`, URL Normalization & Secrets

- **`translator_url` is required.** There is no silent fallback to unrelated `auxiliary.*` blocks in `config.yaml`. If `translator_url` is missing or invalid when the plugin loads, `thinking-to` logs a warning asking you to set `plugins.entries.thinking-to.settings.translator_url`, displays it in `/thinking-to status` and `/thinking-to on`, and skips stream work until configured.
- **URL normalization:** `normalize_chat_completions_url` keeps paths already ending in `/chat/completions`, appends `/chat/completions` to versioned paths (`/v<N>`, `/v<N>beta/openai`, `/v<N>alpha/openai`, `/api/paas/v<N>`) and other explicit paths, and appends `/v1/chat/completions` only when the path is empty or `/`.
- **Secrets strictly via `secret_scope`:** Never put raw API keys in `config.yaml` or `plugin.yaml`. Set `api_key_env` to the secret name stored in Hermes's secret store / `.env`; `settings.py` reads it strictly via `agent.secret_scope.get_secret(...)` (never via `os.environ` or plaintext `config.yaml` values). `TranslatorConfig.api_key` and `PluginSettings.api_key` use `repr=False` to prevent leaking credentials in logs or tracebacks.
- **HTTP keep-alive:** `Translator` reuses connections per thread via `http.client` (`HTTPConnection` / `HTTPSConnection`), reconnects once on stale/closed sockets, and closes all pooled connections cleanly on `shutdown()`.
- **Main model mode independence:** If no `kind="reasoning"` deltas are emitted by the main model, `thinking-to` does nothing and makes zero translator requests.

---

## Integration Mode (Pure External Observer Plugin)

`thinking-to` runs 100% as an external observer plugin on stock Hermes Agent without any core patches:

- Subscribes to **5 hooks**: `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, and `pre_llm_call` (pure observer returning `None`).
- Registers **1 tool**: `set_thinking_language` (toolset `thinking_to`).
- Translates `kind="reasoning"` chunks asynchronously in strict FIFO order per `(hermes_home_key, session_id, stream_id)` using self-terminating workers and non-blocking `on_stream_end` / `on_session_end` (`wait=False`; `wait=True` on unload).
- Persists entries (including `skipped` and `fallback` flags) to SQLite (`plugin_db("thinking-to")`) and optionally appends to rotating `live.log`. Raw `assistant_msg` history and provider replay signatures are never modified.

---

## Dynamic Language Switching

All three mechanisms work together and accept ISO/BCP-47 codes (e.g. `ru`, `en`, `uk`, `de`, `pt-BR`) or common language names:

1. **Tool (`set_thinking_language`):** Lets the model switch the reasoning translation language when requested or when the conversation shifts language. Updates the active pipeline and persists `target_language` via `ctx.set_config`.
2. **Automatic user-message detection (`pre_llm_call`):** Lightweight stdlib detector (handling Cyrillic `ru`/`uk`, Japanese, Korean, Chinese, Arabic, Hebrew, and Latin `en`/`de`/`fr`/`es`/`it`/`pt`/`pl`/`nl` via stopwords and diacritics). Ignores short, ambiguous, code-only, URL/path-only, and image-only messages. Updates runtime transiently without overwriting saved `config.yaml`.
3. **Slash command (`/thinking-to lang <code>`):** Validates the language, updates the active pipeline, and persists `target_language` via `ctx.set_config`.

---

## Commands & Live Log

Use the `/thinking-to` slash command inside Hermes:

- `/thinking-to status` — enabled state, mode, `target_language`, `translator_model`, `translator_url` (or `<missing>` with guidance), and translation/skip/fallback/error/latency/active-stream statistics.
- `/thinking-to last [N] [session_id]` — show the last `N` entries (default `5`) from SQLite history, optionally filtered by `session_id`, with `[fallback]` / `[skipped]` flags.
- `/thinking-to on` | `/thinking-to off` — enable or disable translation.
- `/thinking-to lang <code>` — change and persist the target language (e.g. `ru`, `uk`, `en`, `de`, `pt-BR`).

When `write_live_log: true`, translated reasoning chunks are appended in real time to:

```text
<hermes_home>/plugin-data/thinking-to/live.log
```

`live.log` rotates automatically to `live.log.1` when exceeding 5 MiB (`DEFAULT_LIVE_LOG_MAX_BYTES`; set `live_log_max_bytes=0` on `ThoughtStore` to disable). On Windows PowerShell, tail it with:

```powershell
Get-Content "$env:USERPROFILE\.hermes\plugin-data\thinking-to\live.log" -Wait -Tail 30
```

---

## Host Isolation Compatibility

`thinking-to` uses only the Python 3.11+ standard library (`http.client`, `sqlite3`, `json`, `re`, `dataclasses`, `urllib.parse`, `contextvars`, `threading`) and Hermes Public Plugin APIs (`ctx.get_config`, `ctx.set_config`, `ctx.register_command`, `ctx.register_hook`, `ctx.register_tool`, `ctx.on_unload`, `agent.secret_scope.get_secret`, `plugins.plugin_storage`, `plugins.plugin_utils.SingletonSlot`, `agent.memory_provider.spawn_context_thread`, `hermes_constants.hermes_home_key`), so it passes `hermes plugins validate` with `host_ready: true` and `0` warnings.

Verify locally with Hermes CLI:

```bash
hermes plugins validate C:\Java\go\thinking_to --json
hermes plugins doctor C:\Java\go\thinking_to --ci
```

---

## Development & Tests

Run unit tests (uses local `http.server` mocks and in-memory/temp SQLite, no external network calls):

```bash
uv run --with pytest python -m pytest -q
```
