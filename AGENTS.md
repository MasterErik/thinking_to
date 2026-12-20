# AGENTS.md — `thinking_to`

Guide for AI agents and developers working in the `thinking_to` repository.
Documentation: [docs/architecture.md](docs/architecture.md).

## 1. Purpose

`thinking_to` is a standalone external plugin for **Hermes Agent (`hermes-cli`)** (Plugin Manifest v2, Python 3.11+, pure stdlib, no core patches).
It translates LLM internal reasoning streams (`kind="reasoning"`) into a required `target_language` in real time using an OpenAI-compatible translator LLM (`translator_backend: "openai"`, default model `openai/gpt-oss-120b` over a required `translator_url`), the DeepL API v2 Free/Pro backend (`translator_backend: "deepl"`, auto-routing Free `:fx` vs Pro endpoints with XML code masking), or the Google Gemini REST API (`translator_backend: "gemini"`, default model `gemini-3.1-flash-lite` with zero-thinking `thinkingConfig`), and delivers every translated chunk in full to the bound session via `ctx.post_message`.

## 2. Critical Invariants (Do Not Break)

1. **Unmodified provider history and API signatures:**
   - No core patches and no `transform_reasoning_display` hook.
   - Original message fields (`assistant_msg["reasoning"]`, Gemini `thoughtSignature`, Anthropic `thinking`/`signature`, Bedrock/OpenAI `reasoningContent`) sent back on the next turn are **never modified**.
2. **Dynamic CLI `show_reasoning: false` activation gate & 0-warnings manifest contract:**
   - Built for `hermes-cli` (`plugins.isolation: in_process` required for `ctx.post_message`, which routes strictly to the calling session via `bound_session_key()`).
   - `register(ctx)` **always** registers all 5 manifest hooks, `set_thinking_language`, `/thinking-to`, and `on_unload` so `hermes plugins validate` and `hermes plugins doctor` pass with `0 warnings`.
   - `resolve_cli_show_reasoning()` checks `display.platforms.cli.show_reasoning` → `display.show_reasoning` → `True` dynamically at runtime. While `True`, `register(ctx)` logs a startup warning, hooks no-op, the tool returns `{"ok": False, "error": ...}`, and `/thinking-to status` reports `thinking-to: inactive`. Flipping `show_reasoning` to `False` activates the plugin seamlessly without restart.
   - `install.py` configures `display.platforms.cli.show_reasoning=false` and `plugins.stream_reasoning_deltas=true` via `hermes config set`.
3. **Full session-isolated output without disabling flags:**
   - There is no `mode` flag or flag disabling output. When enabled and active, translated chunks (and non-blank skipped/fallback chunks) are sent verbatim inside a `[thinking]` block to the bound session via `ctx.post_message` under `_output_lock` with no truncation.
   - `header_emitted` lives on `_StreamState` and is NOT reset on worker idle self-termination (only dropped when the stream closes), preventing repeated `[thinking]` headers after idle pauses and eliminating `start_stream` collision races.
   - Whitespace-only chunks increment `_skipped_chunks` and notify `on_chunk_delivered`, but are NOT emitted to screen or recorded in `ThoughtStore` / `live.log`.
   - Classic `hermes-cli` renders `ctx.post_message` notices at turn end via `_flush_credit_notices()`. Each chunk is posted once (not via `handle.edit`) because classic `hermes-cli` appends every notice instead of deduplicating by key.
4. **Recursion protection & HTTP hardening:**
   - All three backends share `thinking_to/http_transport.py`: thread-local HTTP/1.1 keep-alive connections (`http.client`, outside `AIAgent`, no `reasoning_callback`) with 1-time stale-socket reconnect+retry, HTTP/HTTPS proxy support, safe `307`/`308` redirect handling (max 2 hops, cross-origin `Authorization`, `Proxy-Authorization`, `X-Goog-Api-Key`, and `Host` stripped), single wall-clock `timeout_s` deadline across retries, response body cap (`2 MiB`), and a thread-safe `CircuitBreaker` (`circuit_open`, plus `trip_immediately` with 120s cooldown for HTTP `402` Payment Required across all backends and DeepL HTTP `456` quota exhaustion).
   - OpenAI backend (`translator.py`): source text is wrapped in collision-free `<text>...</text>` tags (with unambiguous expanded language labels via `_format_target_language_for_prompt`, optional read-only `<context>...</context>` continuity block, and `in_code_fence` preservation guidance), automatic `max_tokens` cap, and translator reasoning disabled (`reasoning_effort: "none"` and `reasoning: {"enabled": False}` in `auto` mode — omitting top-level `reasoning` on `generativelanguage.googleapis.com` — with sequential HTTP `400`/`422` retry inspecting up to 4096 bytes including `"unknown name"` hints that downgrades `reasoning_effort` to `"minimal"` on Gemini 3.x+/`-latest` or `"low"` and caches overrides per `(endpoint, model)` before stripping rejected keys, expands auto `max_tokens` when reasoning stays active, retries once on empty-content length/reasoning starvation, and logs `finish_reason`/`reasoning_len` diagnostics).
   - DeepL backend (`deepl_translator.py` + `code_mask.py`): masks fenced code blocks, inline backtick spans, URLs, and Windows/POSIX paths into `<keep>K{idx}</keep>` XML placeholders (`tag_handling="xml"`, `ignore_tags=["keep"]`, `preserve_formatting=True`), skips chunks with no translatable prose in 0 ms, forwards sanitized plain-text `context`, uses `Authorization: DeepL-Auth-Key <key>`, maps BCP-47/ISO codes to DeepL `target_lang`, trips the circuit breaker immediately on HTTP `402` (`DEFAULT_PAYMENT_COOLDOWN_S=120s`) and HTTP `456` (`quota_cooldown_s=120s`), adds actionable Free/Pro endpoint mismatch hints on HTTP `403`, and fails open without tripping the circuit breaker on HTTP `400` or corrupted placeholder restoration.
   - Gemini backend (`gemini_translator.py`): native REST `:generateContent` client authenticated strictly via `x-goog-api-key` header (never `?key=`, scrubbed from `repr` and error strings), sharing prompt/tag helpers from `translator.py`; sends mutually exclusive `thinkingConfig` (`{"thinkingLevel": "MINIMAL"}` on `gemini-3*`/`4*` and `-latest` aliases such as `gemini-flash-lite-latest`, `{"thinkingBudget": 0}` on `gemini-2.5-*`, omitted on `gemini-2.0-*`/`1.5-*`) with HTTP `400` retry-strip cached per `(endpoint, model)`, skips `thought: true` response parts, retries once on `MAX_TOKENS`/thinking-token starvation, trips the circuit breaker immediately on HTTP `402`, and fails open without tripping the circuit breaker on `promptFeedback.blockReason`, safety `finishReason`, or HTTP `400`.
   - When the main model emits no `kind="reasoning"` deltas, the plugin makes zero translator requests.
5. **Backend-specific required settings (`translator_url`, `api_key_env`, `target_language`) and strict secrets:**
   - `target_language` is always required; `translator_url` is required for `translator_backend="openai"` and optional for `"deepl"` (auto-resolves to Free/Pro DeepL v2 URL) and `"gemini"` (auto-resolves to `https://generativelanguage.googleapis.com/v1beta`); `api_key_env` (or resolved `api_key`) is required for `"deepl"` and `"gemini"`. `load_settings()` defaults `translator_model` backend-aware (`"gemini-3.1-flash-lite"` for `"gemini"`, `"openai/gpt-oss-120b"` otherwise). **No** default language and **no** silent fallback to unrelated `auxiliary.*` blocks in `config.yaml` (dead `llm_client` / `auxiliary_task` paths are removed). When required settings are missing or invalid, the plugin logs a warning, reports it in `/thinking-to status` / `on` / `backend`, and skips stream work.
   - Secrets are resolved strictly via `agent.secret_scope.get_secret` (using `api_key_env`). Never store plaintext `api_key` in `config.yaml`/`plugin.yaml`, never read `os.environ` directly, and always keep `repr=False` on `api_key` fields. `api_key_missing_warning()` surfaces unset secrets at startup and in `/thinking-to status`.
6. **Zero-LLM skip rules:**
   - A chunk is skipped in 0 ms (`skipped=True`) when blank, when `ChunkSlice.is_pure_code` is `True` (pure fenced code block), or when the primary subtag of effective `target_language` is `"en"`.
   - `thinking_to/lang_detect.py` detects **user message** language in `pre_llm_call` (not reasoning chunks) when `auto_detect_language: true`, storing per-session overrides (`set_session_language`) isolated from other sessions.
7. **Fail-open with explicit error logging:**
   - Network errors, HTTP errors, timeouts (`timeout_s`), circuit-breaker open state, or malformed responses never block the main stream and (when `preserve_original_on_error: true`) return the original text (`fallback=True`).
   - Every fallback, worker exception (`preserve_original_on_error=False`), and `ThoughtStore` / `live.log` failure logs `logger.warning(...)` so errors (e.g. Groq HTTP `429`) are visible in `errors.log`.
8. **Preserve code, paths, and identifiers:**
   - The translator system prompt and `chunker.py` (incremental scan, bounded `_hard_split_index`, CJK/quote sentence boundaries, `ChunkSlice` code-fence and `is_pure_code` metadata, default `buffer_max_chars=600`, and Layer 2 adaptive `effective_min_chars` combining windowed EWMA arrival rate + progressive ramp + Little's Law while keeping Chunk 0 at `buffer_min_chars` and ignoring idle gaps `> 2000ms`) must preserve filenames, Windows/POSIX paths, CLI commands, symbol/variable names, JSON keys, and fenced code blocks ```` ```...``` ````.
9. **Strict FIFO ordering, bounded concurrency, context isolation, and thread safety:**
   - Buffers and queues are keyed by `(hermes_home_key, session_id, stream_id)` (a monotonic per-session `seq-N` is generated when `stream_id`/`turn_id` are absent; `on_stream_delta(kind="text")` fast-paths without allocating `seq-N` when no reasoning is pending; `on_stream_end` handles `turn_id` vs `turn_id:iteration` mismatches; per-session runtime tracking is consolidated in `SessionState` and atomically pruned on `on_session_end` alongside language overrides).
   - `_StreamState` captures `contextvars.copy_context()` at creation and runs its worker and any concurrent translation futures inside copies of that captured context so `evict_expired()` / `end_session()` / `shutdown()` never leak `bound_session_key()` across concurrent sessions.
   - Per-stream bounded concurrent translation (`max_concurrency`, clamped `1..4`) runs inline when `1` and delivers strictly in FIFO order when `> 1`. When `adaptive_chunking: true` (default), Layer 1 Nagle pacing dispatches immediately when `in_flight == 0` (0ms TTFC), holds subsequent concurrent slots until `state.closed`, a skip chunk, `nagle_threshold`, or a barrier seal (code/blank/language/size cap), greedily coalesces compatible queued runs up to `buffer_max_chars` (`_pop_coalesced_locked`), and feeds EWMA translator latency (`alpha=0.25`) back into `chunker.push_slices(...)`.
   - Each enqueued chunk captures its `target_language`, `starts_in_code_fence`, `is_pure_code`, and read-only source `context` snapshot at enqueue time (`_QueuedChunk`). `update_settings()` reuses the existing `Translator` for all non-transport setting changes (`target_language`, `auto_detect_language`, `adaptive_chunking`, `max_concurrency`, `drain_on_stream_end_ms`, `enabled`, `write_live_log`, `keep_history_count`).
   - `flush_idle_ms == 0` disables idle flushing consistently everywhere. `evict_expired()` inside `push_delta` is throttled (30 s), and sub-threshold deltas do not spuriously wake an already-running idle worker.
   - `on_stream_end` honors `drain_on_stream_end_ms` (`wait=True, timeout_s=ms/1000` when `> 0`, `wait=False` when `0`); `on_session_end` passes `wait=False`; `shutdown(wait=True)` runs in `_on_unload`.
   - The `(settings, translator)` snapshot is guarded by `self._config_lock`.
   - `ThoughtStore` skips SQLite writes when `keep_history_count == 0`, sets `WAL` + `busy_timeout=5000` on owned connections, handles Windows `live.log` rotation `PermissionError` gracefully, and never closes external `db_conn` or `plugin_db()` handles.

## 3. Hermes Plugin SDK Contract

The plugin must pass `hermes plugins validate` with `ok: true` and `0 warnings`, and `hermes plugins doctor . --ci` with `0 WARN`.

- **Manifest `plugin.yaml`:** `manifest_version: 2`, `name: thinking-to`, `version: "0.2.0"`, 5 `provides_hooks`, 1 `provides_tools`.
- **Config:** `ctx.get_config(key, default)` / `ctx.set_config(key, value)` (`plugins.entries.thinking-to.settings.*`), plus read-only check of `display.platforms.cli.show_reasoning`, `display.show_reasoning`, and `plugins.stream_reasoning_deltas`.
- **Hooks:** `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, `pre_llm_call` (pure observer returning `None`, per-session user language auto-detection).
- **Tool:** `set_thinking_language` (toolset `"thinking_to"`).
- **Command:** `/thinking-to <status | last [N] [session_id] | on | off | lang <code> | backend <openai|deepl|gemini> | model <model_id>>`.
- **Persistent storage and live logs:** `plugins.plugin_storage` (`plugin_data_dir("thinking-to")`, `plugin_db("thinking-to")`). Never write state into the plugin install directory.
- **Secrets:** `agent.secret_scope.get_secret(...)`.
- **Worker threads:** `agent.memory_provider.spawn_context_thread` (or explicit `contextvars.copy_context()`).
- **Runtime singleton:** `plugins.plugin_utils.SingletonSlot`.

## 4. Project Structure

```text
thinking_to/
├── AGENTS.md                       # repository guidelines
├── install.py                      # helper setting CLI show_reasoning=false & stream_reasoning_deltas=true
├── plugin.yaml                     # manifest v2 (name: thinking-to, 0.2.0, 5 hooks, 1 tool)
├── README.md                       # user setup, config.yaml, commands
├── __init__.py                     # entry point register(ctx), dynamic gate, hooks, tool, /thinking-to
├── docs/
│   └── architecture.md             # entry points, invariants, and data flow
├── thinking_to/
│   ├── __init__.py                 # package version (0.2.0)
│   ├── settings.py                 # PluginSettings, backend/URL/lang validation, DeepL URL routing, API key warning
│   ├── lang_detect.py              # language alias normalization & user-message language detection
│   ├── chunker.py                  # incremental streaming buffer + adaptive sizing + ChunkSlice meta
│   ├── http_transport.py           # shared HTTP/1.1 keep-alive pool, proxy/redirect, bounded reads, CircuitBreaker
│   ├── code_mask.py                # pure-stdlib XML code/URL/path protection (<keep>) for DeepL
│   ├── translator.py               # OpenAI-compatible HTTP client, 400/422 reasoning retry cache
│   ├── deepl_translator.py         # DeepL API v2 Free/Pro client with XML code masking & HTTP 456 quota breaker
│   ├── gemini_translator.py        # Google Gemini REST API client (Flash-Lite, zero-thinking config)
│   ├── pipeline.py                 # per-session lang, contextvars isolation, Nagle coalescing, FIFO concurrency
│   └── store.py                    # SQLite (WAL, skipped migration, keep=0 skip) & resilient live.log rotation
└── tests/
    ├── conftest.py
    ├── test_chunker.py
    ├── test_code_mask.py
    ├── test_deepl_translator.py
    ├── test_gemini_translator.py
    ├── test_lang_detect.py
    ├── test_translator.py
    ├── test_pipeline.py
    ├── test_settings_store.py
    └── test_plugin.py
```

## 5. Development & Verification

- **Testing:**
  - Cover all changes with unit tests in `tests/` (local mock HTTP servers for `translator.py`, no real network calls).
  - Run tests: `uv run --with pytest python -m pytest -q`.
  - Validate with Hermes: `hermes plugins validate . --json` and `hermes plugins doctor . --ci`.
- **Security & Hermes scanner:**
  - Do not use raw backtick literals inside regexes (use `chr(96)` or character-by-character parsing) to avoid `inline_shell_exec` false positives in the Hermes scanner.
- **Repository hygiene:**
  - Never commit `.env`, API keys, tokens, SQLite databases (`*.db`), logs (`live.log`, `live.log.1`), or caches (`.venv/`, `__pycache__/`, `.pytest_cache/`).
  - Do not copy `hermes-agent` core code into this repository.
  - Keep `README.md`, `AGENTS.md`, and `docs/` in sync when settings, hooks, tools, or module layout change.
