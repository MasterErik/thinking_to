# `thinking-to` Architecture

Standalone external plugin for **Hermes Agent (`hermes-cli`)** (Manifest v2, v0.2.0, stdlib only, no core patches). It enforces native CLI reasoning suppression (`display.platforms.cli.show_reasoning: false` or `display.show_reasoning: false`) dynamically at runtime and delivers full translated `kind="reasoning"` chunks to the bound session via `ctx.post_message` (strict session isolation via `bound_session_key()`) without touching provider history or replay signatures (`thoughtSignature`, `thinking`/`signature`, `reasoningContent`).

## 1. Registered Entry Points

All 5 hooks, the tool, `/thinking-to`, and `on_unload` are **always** registered in `register(ctx)` so `hermes plugins validate` and `hermes plugins doctor` pass with 0 warnings; the CLI `show_reasoning: false` gate is enforced dynamically at runtime.

| Entry Point | Type | Description |
|---|---|---|
| `on_stream_start` | hook | Checks CLI gate dynamically; initializes stream state, captures `contextvars.Context`, and tracks `stream_id` / `turn_id` / `seq-N`. |
| `on_stream_delta` | hook | Buffers `kind="reasoning"` deltas for bounded concurrent FIFO translation + `ctx.post_message` output; fast-path skips `kind="text"` without allocating `seq-N` when no reasoning is pending, otherwise flushes pending reasoning buffers. |
| `on_stream_end` | hook | Resolves `stream_id` / `turn_id` (including `turn_id` vs `turn_id:iteration` mismatches), flushes buffered tail, and closes streams (`wait=False` when `drain_on_stream_end_ms == 0`, bounded `wait=True` when `> 0`). |
| `on_session_end` | hook | Atomically prunes the per-session `SessionState` entry (`stream_seq`, `active_stream_id`, `active_streams`, `pending_reasoning`, `turn_streams`), clears per-session language override, and closes all session streams (`wait=False`). |
| `pre_llm_call` | hook | Pure observer (returns `None`); when `auto_detect_language: true`, uses `thinking_to.lang_detect` to set a per-session language override on clear user-message language shifts without mutating other sessions or `config.yaml`. |
| `set_thinking_language` | tool | Validates, applies, persists global `target_language`, and clears per-session overrides (`toolset="thinking_to"`). Returns `{ok: False, error}` while CLI `show_reasoning` is enabled. |
| `/thinking-to` | command | `status \| last [N] [session_id] \| on \| off \| lang <code>` (`busy_policy="dispatch"`). Live-checks CLI gate (`status` reports `thinking-to: inactive` with warning if `show_reasoning` is `true`, and displays options, `api_key_missing_warning`, and `circuit_open` when active). |

## 2. Core Invariants & Non-Obvious Design Decisions

- **Dynamic CLI suppression gate:** `resolve_cli_show_reasoning()` matches Hermes CLI precedence (`display.platforms.cli.show_reasoning` → `display.show_reasoning` → `True`). Toggling `/reasoning off` activates the plugin seamlessly without restart.
- **No core patches & session-isolated full output:** Translated chunks (plus non-blank skipped/fallback chunks) are sent verbatim under `_output_lock` inside a per-stream `[thinking]` block via `ctx.post_message` (requires `plugins.isolation: in_process`). `header_emitted` lives on `_StreamState` and persists across worker idle self-termination so `[thinking]` is never duplicated mid-stream and `start_stream` collisions never race. Whitespace-only chunks increment `_skipped_chunks` and notify `on_chunk_delivered` without emitting to screen or recording in SQLite/`live.log`.
- **Captured `contextvars` per stream:** `_StreamState` captures `contextvars.copy_context()` at creation and runs its worker thread and any concurrent translation futures inside copies of that context so `evict_expired()`, `end_session()`, or `shutdown()` triggered by another session can never hijack `bound_session_key()`.
- **Required config & strict secrets:** Both `translator_url` and `target_language` are required (no `auxiliary.*` fallback, no dead `llm_client`, no default language, no plaintext `api_key`). Secrets come only from `agent.secret_scope.get_secret` via `api_key_env`; `api_key` fields use `repr=False`; `api_key_missing_warning()` surfaces unresolved secrets.
- **HTTP/1.1 keep-alive, proxy/redirects, & circuit breaker:** `translator.py` maintains a thread-local keep-alive pool keyed by `(scheme, host, port)` with 1-time stale-socket reconnect+retry and thread-safe `close()`, supports HTTP/HTTPS proxies via `urllib.request.getproxies()` (`set_tunnel` for HTTPS), follows up to 2 `307`/`308` redirects (stripping `Authorization` cross-origin), enforces a single wall-clock `timeout_s` deadline across retries, caps response bodies at `2 MiB`, auto-caps `max_tokens`, and opens a thread-safe circuit breaker (`threshold=3`, `cooldown=30s`) on consecutive auth/timeout/429/5xx/transport failures.
- **Prompt safety & continuity:** Source text is wrapped in collision-free `<text>...</text>` tags (switching to a random `source_text_<hex>` tag if the input contains `<text>` or `</text>`); echoed outer tags are stripped only when no inner closing tag exists. Non-blank non-pure-code chunks pass up to ~160 chars of the previous prose chunk in a read-only `<context>...</context>` block, and slices starting inside an open fence pass `in_code_fence=True`.
- **Translator reasoning disable & starvation protection:** Sends `reasoning_effort: "none"` and `reasoning: {"enabled": false}` in `auto` mode. On HTTP `400`/`422` rejecting reasoning params (inspecting up to 4096 bytes before 200-char display truncation), downgrades `reasoning_effort` (`"none"`/`"disabled"`/`"minimal"` → `"low"`) and caches the override per `(endpoint, model)` before falling back to stripping and caching rejected keys. When auto `max_tokens` is active and reasoning is not disabled, expands the budget to `max(2048, min(4096, len(text) * 6))`, retries once on HTTP 200 empty `content` with `finish_reason="length"` or non-empty `reasoning`/`reasoning_content` (removing or bumping `max_tokens`), and includes `finish_reason` / `reasoning_len` in empty-content error messages.
- **Zero-LLM skip rules:** Blank chunks, pure fenced-code slices (`ChunkSlice.is_pure_code == True`), and chunks targeting `"en"` skip LLM translation (`skipped=True`, 0 ms). Pure code and `"en"` chunks are still emitted and recorded; blank chunks are not.
- **Bounded concurrency, hybrid adaptive coalescing & strict FIFO:** `ReasoningPipeline` supports `max_concurrency` (`1..4`, inline when `1`) per stream using a lazy shared `ThreadPoolExecutor` (reusing threads so thread-local keep-alive connections stay warm) while delivering futures strictly in FIFO order. With `adaptive_chunking: true` (default) and `buffer_max_chars=600`, Layer 1 Nagle pacing dispatches Chunk 0 immediately when `in_flight == 0` (0ms TTFC), holds subsequent concurrent slots until `nagle_threshold`, a barrier seal (pure code, blank, language switch, or max-char fit), skip chunk, `in_flight[0]` completion, or `state.closed`, and coalesces compatible queued runs losslessly (`_pop_coalesced_locked`). Layer 2 tracks windowed EWMA arrival rate in `chunker.py` (ignoring gaps `> 2000ms`) plus EWMA translator latency (`alpha=0.25`) from `pipeline.py` to scale `effective_min_chars` via progressive ramp + Little's Law on Chunk 1+ while keeping slow models at `buffer_min_chars`.
- **Hot-path & config efficiency:** `evict_expired()` is throttled (30 s) inside `push_delta`; sub-threshold tokens do not wake an already-running idle worker; `flush_idle_ms == 0` disables idle flushing consistently everywhere; `(settings, translator)` is swapped atomically under `_config_lock`, reusing the existing `Translator` for all non-transport setting changes (`target_language`, `auto_detect_language`, `adaptive_chunking`, `max_concurrency`, `drain_on_stream_end_ms`, `enabled`, `write_live_log`, `keep_history_count`).
- **Explicit error logging:** Fallbacks, worker errors (`preserve_original_on_error=False`), and `ThoughtStore` / `live.log` write errors log `logger.warning(...)` so issues appear in `errors.log`.
- **Storage resilience:** `ThoughtStore` skips SQLite writes when `keep_history_count == 0`, applies `PRAGMA busy_timeout = 5000` and `PRAGMA journal_mode = WAL` on owned connections, indexes `(session_id, id DESC)`, migrates `skipped`, handles Windows `live.log` rotation `PermissionError` without failing appends, and never closes external `db_conn` or `plugin_db()` handles.
- **Scanner safety:** Regexes must not contain raw backtick literals (use `chr(96)` or character scanning) to avoid Hermes `inline_shell_exec` false positives.

## 3. Data Flow

```mermaid
flowchart LR
    H["Hermes CLI\n(dynamic show_reasoning gate)"] --> E["__init__.py\n(hooks, tool, /thinking-to)"]
    E --> L["lang_detect.py\n(pre_llm_call per-session lang)"]
    E --> P["pipeline.py\n(contextvars, FIFO, concurrency)"]
    P --> C["chunker.py\n(ChunkSlice + pure-code meta)"]
    P --> T["translator.py\n(keep-alive pool, circuit breaker)"]
    T --> API["POST <translator_url>"]
    P --> O["ctx.post_message\n([thinking], per-session)"]
    P --> S["store.py\n(SQLite WAL + live.log)"]
```
