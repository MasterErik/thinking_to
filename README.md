# `thinking-to`

Real-time reasoning translator plugin for **Hermes Agent (`hermes-cli`)**.

Translates LLM internal reasoning streams (`kind="reasoning"`) into a required `target_language` and delivers every translated chunk in full to the **bound session** via `ctx.post_message` (no line-count truncation, strict session isolation, no Hermes core patches), without modifying original provider messages or signatures (`thoughtSignature`, `thinking`/`signature`, `reasoningContent`).

> **CLI-only requirement:** native CLI reasoning display **must** be turned off (`display.platforms.cli.show_reasoning: false` or `display.show_reasoning: false`). While CLI `show_reasoning` is enabled (the Hermes default), `thinking-to` stays inactive at runtime and logs a warning (also shown in `/thinking-to status`); turning it off (e.g. `/reasoning off`) activates translation seamlessly without a restart.

## Install

```bash
hermes plugins install MasterErik/thinking_to
hermes plugins enable thinking-to
python install.py
```

Or copy/link the directory into `~/.hermes/plugins/thinking-to` (or `$HERMES_HOME/plugins/thinking-to`) and run:

```bash
hermes plugins validate .
hermes plugins enable thinking-to
hermes config set display.platforms.cli.show_reasoning false
hermes config set plugins.stream_reasoning_deltas true
```

Stock `hermes plugins install` does not execute post-install scripts automatically, so run `python install.py` (or the two `hermes config set` commands above) as part of installation.

## Configure (`~/.hermes/config.yaml`)

`target_language` is always **required**. Never store raw API keys in `config.yaml` — pass the secret/env variable name via `api_key_env`.

### Option A — OpenAI-compatible LLM (`translator_backend: "openai"`, default)

Both `translator_url` and `target_language` are **required**.

```yaml
display:
  platforms:
    cli:
      show_reasoning: false # required for thinking-to to activate

plugins:
  stream_reasoning_deltas: true # required so reasoning deltas reach the plugin
  isolation: in_process # required for ctx.post_message
  entries:
    thinking-to:
      enabled: true
      settings:
        translator_backend: "openai" # default
        translator_url: "https://openrouter.ai/api/v1" # required for openai
        target_language: "ru" # required (e.g. ru, et, fi, uk, en, de, pt-BR)
        translator_model: "openai/gpt-oss-120b"
        api_key_env: "OPENROUTER_API_KEY"
        auto_detect_language: true # per-session language auto-detection in pre_llm_call
        adaptive_chunking: true # hybrid Nagle queue coalescing + rate/latency-aware chunk sizing (default buffer_max_chars: 600)
        max_concurrency: 2 # bounded per-stream parallel translations (1..4, strict FIFO delivery)
        drain_on_stream_end_ms: 0 # optional bounded wait on stream end (0..10000ms; 0 = non-blocking)
        write_live_log: false
```

### Option B — DeepL API Free (500k chars/month) or Pro (`translator_backend: "deepl"`)

DeepL provides fast, low-cost neural translation (500,000 characters/month free tier) with built-in XML code protection (`thinking_to/code_mask.py`) so fenced code blocks, inline code spans, URLs, and Windows/POSIX paths are preserved verbatim via `<keep>` tags.

```yaml
display:
  platforms:
    cli:
      show_reasoning: false # required for thinking-to to activate

plugins:
  stream_reasoning_deltas: true # required so reasoning deltas reach the plugin
  isolation: in_process # required for ctx.post_message
  entries:
    thinking-to:
      enabled: true
      settings:
        translator_backend: "deepl"
        api_key_env: "DEEPL_API_KEY" # required for deepl (resolved via agent.secret_scope)
        target_language: "ru" # required (e.g. ru, et, fi, uk, de, pt-BR, zh-CN)
        # translator_url is optional for deepl:
        # - Free keys ending in ':fx' auto-select https://api-free.deepl.com/v2/translate
        # - Pro keys (no ':fx') auto-select https://api.deepl.com/v2/translate
        auto_detect_language: true
        adaptive_chunking: true
        max_concurrency: 2
```

- **Auto endpoint routing:** omit `translator_url` to automatically route Free keys (ending in `:fx`) to `https://api-free.deepl.com/v2/translate` and Pro keys to `https://api.deepl.com/v2/translate`. If an explicit URL mismatches your key tier (`HTTP 403`), the error log includes an actionable Free/Pro endpoint hint.
- **XML code protection & zero-cost skips:** prose is sent with `tag_handling: "xml"` and `ignore_tags: ["keep"]`, masking fenced code blocks, inline backtick spans, URLs, and Windows/POSIX paths verbatim; chunks containing only code/URLs/paths (no translatable prose) skip the API call in 0 ms and consume 0 characters of quota.
- **Quota handling (`HTTP 456`):** when the monthly character quota is reached (`HTTP 456`), `thinking-to` trips the circuit breaker immediately (default 120 s cooldown), logs a clear warning, and fails open to the original reasoning text without hammering DeepL.

### Option C — Google Gemini API (Flash-Lite, no reasoning) (`translator_backend: "gemini"`)

Google Gemini's native REST API (`:generateContent`) supports fast, low-cost Flash-Lite translation with thinking minimized/disabled (`thinkingLevel: "MINIMAL"` on `gemini-3.1-flash-lite` and `-latest` aliases, or `thinkingBudget: 0` on `gemini-2.5-flash-lite`).

```yaml
display:
  platforms:
    cli:
      show_reasoning: false # required for thinking-to to activate

plugins:
  stream_reasoning_deltas: true # required so reasoning deltas reach the plugin
  isolation: in_process # required for ctx.post_message
  entries:
    thinking-to:
      enabled: true
      settings:
        translator_backend: "gemini"
        api_key_env: "GEMINI_API_KEY" # required for gemini (resolved via agent.secret_scope; sent in x-goog-api-key header)
        target_language: "ru" # required (e.g. ru, et, fi, uk, de, pt-BR)
        translator_model: "gemini-3.1-flash-lite" # default for gemini (also supports gemini-flash-lite-latest, gemini-2.5-flash-lite)
        # translator_url is optional for gemini (defaults to https://generativelanguage.googleapis.com/v1beta)
        auto_detect_language: true
        adaptive_chunking: true
        max_concurrency: 2
```

- **Zero-thinking defaults & generation handling:** `gemini-3.1-flash-lite` (default when `translator_backend: "gemini"` and `translator_model` is omitted), other 3.x/4.x models, and `-latest` aliases (e.g. `gemini-flash-lite-latest`) send `thinkingConfig: {"thinkingLevel": "MINIMAL"}`; `gemini-2.5-*` models (when explicitly configured) send `thinkingConfig: {"thinkingBudget": 0}`; older models (`gemini-2.0-*`, `gemini-1.5-*`) omit `thinkingConfig`. If a model (e.g. `gemini-2.5-pro`) rejects `thinkingConfig` with HTTP `400`, `thinking-to` automatically strips it, retries once, and caches the override per `(endpoint, model)`.
- **Security & resilience:** authenticates strictly via the `x-goog-api-key` HTTP header (never `?key=` in URLs; stripped on cross-origin `307`/`308` redirects and scrubbed from error strings), skips any `thought: true` response parts, retries once on `MAX_TOKENS` / thinking-token starvation, and fails open without tripping the circuit breaker on `promptFeedback.blockReason`, safety `finishReason`, or HTTP `400`.
- **OpenAI-compatibility endpoint:** if you prefer using Gemini via `translator_backend: "openai"` (`translator_url: "https://generativelanguage.googleapis.com/v1beta/openai"`), `thinking-to` automatically omits top-level `"reasoning"` on `generativelanguage.googleapis.com` and downgrades `reasoning_effort` (`"none"` → `"minimal"` → `"low"`) on Gemini 3.x models.

### General Notes

- Native CLI `show_reasoning` is checked dynamically (`display.platforms.cli.show_reasoning` → `display.show_reasoning` → default `true`). All hooks/tools remain registered for clean validation, but remain no-ops while `show_reasoning` is `true` and activate automatically once disabled.
- There is no fallback to `auxiliary.*` and no default language. If `api_key_env` is configured but resolves empty, a warning is logged and shown in `/thinking-to status`.
- Translated chunks (as well as non-blank skipped chunks for `en` or pure fenced code blocks, and fail-open fallback chunks) are delivered in full inside a per-stream `[thinking]` block to the exact bound session via `ctx.post_message`. In classic `hermes-cli`, notices are displayed at turn end (after the reply); on Desktop/Ink TUI they appear directly in that session.
- All three backends (`openai`, `deepl`, `gemini`) share a hardened thread-local HTTP/1.1 keep-alive transport (`thinking_to/http_transport.py`) with automatic stale-socket retry, proxy support, safe `307`/`308` redirect handling, bounded response size, and a thread-safe circuit breaker (tripping immediately with a 120 s cooldown on HTTP `402` Payment Required and DeepL HTTP `456`, reported in `/thinking-to status`).
- Translator failures/fallbacks are logged via `logger.warning` so HTTP errors (e.g. Groq `429`, Gemini `402`/`403`/`429`, or DeepL `456`) are visible in `errors.log`.
- For `openai`, `reasoning_effort: "none"` is sent by default and automatically downgraded/stripped if the endpoint rejects it with HTTP `400`/`422` (cached per endpoint/model); paths ending in `/chat/completions` are kept as-is, versioned paths (`/v2`, `/v1beta/openai`, `/api/paas/v4`, etc.) get `/chat/completions` appended, and empty/`/` paths get `/v1/chat/completions`.

## Commands

- `/thinking-to status` — active/inactive state, backend/model/URL, options (`auto_detect_language`, `adaptive_chunking`, `max_concurrency`, `drain_on_stream_end_ms`), warnings (missing config, missing secret, `circuit_open`), and translation/latency stats
- `/thinking-to last [N] [session_id]` — recent translated entries (default `N=5`)
- `/thinking-to on` | `/thinking-to off` — enable or disable translation and CLI output
- `/thinking-to lang <code>` — set and persist global `target_language` (e.g. `ru`, `uk`, `en`, `de`, `pt-BR`) and clear per-session overrides
- `/thinking-to backend <openai|deepl|gemini>` — switch and persist `translator_backend` at runtime (automatically switching `translator_model` to the new backend's default if it was on the previous backend's default, re-resolving `api_key_env`, and surfacing any missing config/secret warnings)
- `/thinking-to model <model_id>` — switch and persist `translator_model` at runtime (e.g. `/thinking-to model gemini-3.1-flash-lite` or `/thinking-to model openai/gpt-oss-120b`)

## Dynamic Language Switching

1. **Slash command:** `/thinking-to lang <code>` (persisted via `ctx.set_config`, clears per-session overrides).
2. **Model tool:** `set_thinking_language` (called by the model when requested; persisted via `ctx.set_config`, clears per-session overrides).
3. **Auto-detect (`pre_llm_call`):** when `auto_detect_language: true`, follows clear language shifts per session without mutating other concurrent sessions or `config.yaml` (ignores short/code/URL-only messages).

## Live Log

When `write_live_log: true`, output is also appended to `<hermes_home>/plugin-data/thinking-to/live.log` (rotates to `live.log.1` at 5 MiB; resilient to Windows file locks while tailing):

```powershell
Get-Content "$env:USERPROFILE\.hermes\plugin-data\thinking-to\live.log" -Wait -Tail 30
```

## Docs & Tests

Architecture and invariants: [docs/architecture.md](docs/architecture.md).

```bash
uv run --with pytest python -m pytest -q
hermes plugins validate . --json
hermes plugins doctor . --ci
```
