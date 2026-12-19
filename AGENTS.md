# AGENTS.md — `thinking_to`

Guide for AI agents and developers working in the `thinking_to` repository.
Documentation: [docs/architecture.md](docs/architecture.md).

## 1. Purpose

`thinking_to` is a standalone external **observer-only** plugin for **Hermes Agent** (Plugin Manifest v2, Python 3.11+, pure stdlib, compatible with `plugins.isolation: in_process` and `host`).
It translates LLM internal reasoning streams (`kind="reasoning"`) into a target language (default: `ru`) in real time using a fast translator model (default: `openai/gpt-oss-120b`) over a required OpenAI-compatible `translator_url`.

## 2. Critical Invariants (Do Not Break)

1. **Unmodified provider history and API signatures:**
   - The plugin operates strictly in `observer` mode (no core patches, no response rewriting).
   - Original message fields (`assistant_msg["reasoning"]`, Gemini `thoughtSignature`, Anthropic `thinking`/`signature`, Bedrock/OpenAI `reasoningContent`) sent back on the next turn are **never modified**.
2. **Recursion protection:**
   - Translator requests run directly via single-shot HTTP POST (`http.client`, `Connection: close`, outside `AIAgent`), with no `reasoning_callback`, wrapping source text in `<text>...</text>`, and disabling translator reasoning (`reasoning_effort: "none"` and `reasoning: {"enabled": False}` in `auto` mode, with sequential HTTP 400 retry and per-`(endpoint, model)` rejected-key cache).
   - When the main model emits no `kind="reasoning"` deltas, the plugin makes zero translator requests.
3. **Required `translator_url` and strict secrets:**
   - `translator_url` is always required; **no** silent fallback to unrelated `auxiliary.*` blocks in `config.yaml`. When missing or invalid, the plugin logs a warning, reports it in `/thinking-to status` / `on`, and skips stream work.
   - Secrets are resolved strictly via `agent.secret_scope.get_secret` (using `api_key_env`). Never store plaintext `api_key` in `config.yaml`/`plugin.yaml`, never read `os.environ` directly, and always keep `repr=False` on `api_key` fields.
4. **Skip without LLM only for blank text and `en`:**
   - There is no separate reasoning language detector module. A chunk is skipped in 0 ms (`skipped=True`) only when blank or when the primary subtag of `target_language` is `"en"`.
5. **Fail-open by default:**
   - Network errors, HTTP errors, timeouts (`timeout_s`), or malformed responses never block the main stream and (when `preserve_original_on_error: true`) return the original text (`fallback=True`).
6. **Preserve code, paths, and identifiers:**
   - The translator system prompt and `chunker.py` (incremental scan, code-fence and inline-backtick awareness) must preserve filenames, Windows/POSIX paths, CLI commands, symbol/variable names, JSON keys, and fenced code blocks ```` ```...``` ````.
7. **Strict FIFO ordering, non-blocking hooks, and thread safety:**
   - Buffers and queues are keyed by `(hermes_home_key, session_id, stream_id)` (a monotonic per-session `stream_seq` is generated when `stream_id`/`turn_id` are absent).
   - Each enqueued chunk captures its `target_language` snapshot at enqueue time (`_QueuedChunk`), and `update_settings()` reuses the existing `Translator` when only `target_language` changes.
   - Workers self-terminate once both queue and pending buffer are empty; `on_stream_end` and `on_session_end` pass `wait=False` (`shutdown(wait=True)` runs only in `_on_unload`).
   - The `(settings, translator)` snapshot is guarded by `self._config_lock`.
   - `ThoughtStore.close()` closes only connections created by `ThoughtStore` itself (or via `db_factory`) and never closes external `db_conn` or `plugin_db()` handles.

## 3. Hermes Plugin SDK Contract & Isolation (`host` / `in_process`)

The plugin must pass `hermes plugins validate` with `ok: true`, `host_ready: true`, and `0 warnings`, and work under `plugins.isolation: host`.

- **Public Plugin API only:**
  - Manifest `plugin.yaml` (`manifest_version: 2`, `name: thinking-to`, 5 `provides_hooks`, 1 `provides_tools`).
  - Config: `ctx.get_config(key, default)` / `ctx.set_config(key, value)` (`plugins.entries.thinking-to.settings.*`).
  - Hooks: `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, `pre_llm_call` (pure observer returning `None`, auto-detects user message language).
  - Tool: `set_thinking_language` (toolset `"thinking_to"`).
  - Command: `/thinking-to <status | last [N] [session_id] | on | off | lang <code>>`.
  - Persistent storage and live logs: `plugins.plugin_storage` (`plugin_data_dir("thinking-to")`, `plugin_db("thinking-to")`). Never write state into the plugin install directory.
  - Secrets: `agent.secret_scope.get_secret(...)`.
  - Worker threads: `agent.memory_provider.spawn_context_thread` (or explicit `contextvars.copy_context()`).
  - Runtime singleton: `plugins.plugin_utils.SingletonSlot`.
- **Dynamic language switching (3 mechanisms):**
  1. Tool `set_thinking_language` (validates, updates runtime, persists via `ctx.set_config`).
  2. Hook `pre_llm_call` (lightweight stdlib detector without raw backtick literals in regexes; updates runtime transiently without overwriting `config.yaml`).
  3. Command `/thinking-to lang <code>` (validates, updates runtime, persists via `ctx.set_config`).

## 4. Project Structure

```text
thinking_to/
├── AGENTS.md                       # repository guidelines
├── plugin.yaml                     # manifest v2 (name: thinking-to, 5 hooks, 1 tool)
├── README.md                       # user setup, config.yaml, commands
├── __init__.py                     # entry point register(ctx), hooks, tool, /thinking-to
├── docs/
│   └── architecture.md             # entry points, invariants, and data flow
├── thinking_to/
│   ├── __init__.py
│   ├── settings.py                 # PluginSettings, translator_url/lang validation, secret_scope
│   ├── chunker.py                  # incremental streaming buffer + code-fence metadata
│   ├── translator.py               # single-shot HTTP client, <text> tags, URL norm, 400 retry cache
│   ├── pipeline.py                 # observer-only FIFO queues, _config_lock, auto-exit worker
│   └── store.py                    # SQLite (skipped migration) and live.log rotation
└── tests/
    ├── conftest.py
    ├── test_chunker.py
    ├── test_translator.py
    ├── test_pipeline.py
    ├── test_settings_store.py
    └── test_plugin.py
```

## 5. Development & Verification

- **Testing:**
  - Cover all changes with unit tests in `tests/` (local mock HTTP servers for `translator.py`, no real network calls).
  - Run tests: `uv run --with pytest python -m pytest -q`.
  - Validate with Hermes: `hermes plugins validate . --json` (expect `ok: true`, `host_ready: true`, `warnings: []`) and `hermes plugins doctor . --ci`.
- **Security & Hermes scanner:**
  - Do not use raw backtick literals inside regexes (use `chr(96)` or character-by-character parsing) to avoid `inline_shell_exec` false positives in the Hermes scanner.
- **Repository hygiene:**
  - Never commit `.env`, API keys, tokens, SQLite databases (`*.db`), logs (`live.log`, `live.log.1`), or caches (`.venv/`, `__pycache__/`, `.pytest_cache/`).
  - Do not copy `hermes-agent` core code into this repository.
  - Keep `README.md`, `AGENTS.md`, and `docs/` in sync when settings, hooks, tools, or module layout change.
