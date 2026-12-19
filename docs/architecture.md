# `thinking-to` Architecture

Standalone external observer-only plugin for **Hermes Agent** (Manifest v2, stdlib only, no core patches, `in_process` and `host` ready). Translates `kind="reasoning"` deltas in real time without touching provider history or replay signatures (`thoughtSignature`, `thinking`/`signature`, `reasoningContent`).

## 1. Registered Entry Points

| Entry Point | Type | Description |
|---|---|---|
| `on_stream_start` | hook | Starts a stream buffer and assigns `stream_id` (or per-session `seq-N`) when enabled and configured. |
| `on_stream_delta` | hook | Buffers `kind="reasoning"` deltas and triggers async FIFO translation. |
| `on_stream_end` | hook | Flushes buffered tail and closes the stream without blocking (`wait=False`). |
| `on_session_end` | hook | Clears session `stream_seq` and closes all its streams without blocking (`wait=False`). |
| `pre_llm_call` | hook | Observer (returns `None`) that switches runtime `target_language` transiently on clear user-text language shifts. |
| `set_thinking_language` | tool | Lets the model validate, apply, and persist `target_language` (`toolset="thinking_to"`). |
| `/thinking-to` | command | `status \| last [N] [session_id] \| on \| off \| lang <code>` (`busy_policy="dispatch"`). |

## 2. Core Invariants & Non-Obvious Design Decisions

- **No silent fallback & strict secrets:** `translator_url` is required (no `auxiliary.*` fallback, no plaintext `api_key`). Secrets come only from `agent.secret_scope.get_secret` via `api_key_env`; `api_key` fields use `repr=False`.
- **Recursion & prompt safety:** Single-shot `http.client` POST (`Connection: close`, outside `AIAgent`, no `reasoning_callback`) with source wrapped in `<text>...</text>` so fragments phrased as questions/instructions are translated literally (echoed outer tags are stripped).
- **Translator reasoning disable:** Sends `reasoning_effort: "none"` and `reasoning: {"enabled": false}` in `auto` mode. On HTTP 400 rejecting reasoning keys, strips them sequentially, retries, and caches rejected keys per `(endpoint, model)`.
- **Zero-LLM skip:** Only blank chunks or `target_language` with primary subtag `"en"` skip translation (`skipped=True`). Non-`reasoning` deltas never trigger requests.
- **Fail-open:** Network, HTTP, timeout, and parse errors return original text (`fallback=True`) when `preserve_original_on_error: true`.
- **URL normalization:** Keeps `/chat/completions`, appends `/v1/chat/completions` on empty/`/`, and appends `/chat/completions` on versioned (`/v<N>`, `/api/paas/v<N>`, `/v<N>beta/openai`) or other explicit paths.
- **FIFO ordering & thread safety:**
  - `StreamKey = (hermes_home_key, session_id, stream_id)`; collisions in `start_stream` flush the previous tail (`flush_remaining=True`).
  - Each chunk captures `target_language` at enqueue time (`_QueuedChunk`), so a rapid `pre_llm_call` switch never rewrites an earlier turn's queued tail.
  - `(settings, translator)` is swapped atomically under `_config_lock`; language-only updates reuse the existing `Translator` (and its rejected-key cache).
  - Workers spawn via `agent.memory_provider.spawn_context_thread`, self-terminate when queue and buffer are empty, and only block with `wait=True` on `on_unload`.
- **Storage safety:** `ThoughtStore` migrates `skipped` onto existing DBs, rotates `live.log` → `live.log.1` at `5 MiB`, and never closes external `db_conn` or `plugin_db()` handles.
- **Scanner safety:** Regexes must not contain raw backtick literals (use `chr(96)` or character scanning) to avoid Hermes `inline_shell_exec` false positives.

## 3. Data Flow

```mermaid
flowchart LR
    H["Hermes Core"] --> E["__init__.py\n(hooks, tool, cmd)"]
    E --> P["pipeline.py\n(FIFO, _config_lock)"]
    P --> C["chunker.py"]
    P --> T["translator.py\n(Connection: close, <text>)"]
    T --> API["POST <translator_url>"]
    P --> S["store.py\n(SQLite + live.log)"]
```
