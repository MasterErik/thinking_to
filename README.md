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

Both `translator_url` and `target_language` are **required**. Never store raw API keys in `config.yaml` — pass the secret/env variable name via `api_key_env`.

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
        translator_url: "https://openrouter.ai/api/v1" # required
        target_language: "ru" # required (e.g. ru, uk, en, de, pt-BR)
        translator_model: "openai/gpt-oss-120b"
        api_key_env: "OPENROUTER_API_KEY"
        auto_detect_language: true # per-session language auto-detection in pre_llm_call
        adaptive_chunking: true # hybrid Nagle queue coalescing + rate/latency-aware chunk sizing (default buffer_max_chars: 600)
        max_concurrency: 2 # bounded per-stream parallel translations (1..4, strict FIFO delivery)
        drain_on_stream_end_ms: 0 # optional bounded wait on stream end (0..10000ms; 0 = non-blocking)
        write_live_log: false
```

- Native CLI `show_reasoning` is checked dynamically (`display.platforms.cli.show_reasoning` → `display.show_reasoning` → default `true`). All hooks/tools remain registered for clean validation, but remain no-ops while `show_reasoning` is `true` and activate automatically once disabled.
- `translator_url` and `target_language` are both required; there is no fallback to `auxiliary.*` and no default language. If `api_key_env` is configured but resolves empty, a warning is logged and shown in `/thinking-to status`.
- Translated chunks (as well as non-blank skipped chunks for `en` or pure fenced code blocks, and fail-open fallback chunks) are delivered in full inside a per-stream `[thinking]` block to the exact bound session via `ctx.post_message`. In classic `hermes-cli`, notices are displayed at turn end (after the reply); on Desktop/Ink TUI they appear directly in that session.
- Translator requests use thread-local HTTP/1.1 keep-alive connections with automatic stale-socket retry, proxy support, safe `307`/`308` redirect handling, collision-free `<text>` delimiters, read-only continuity context, bounded response size, and a thread-safe circuit breaker (reported in `/thinking-to status`).
- Translator failures/fallbacks are logged via `logger.warning` so HTTP errors (e.g. Groq `429`) are visible in `errors.log`.
- `reasoning_effort: "none"` is sent by default and automatically stripped if the endpoint rejects it with HTTP `400`/`422` (cached per endpoint/model).
- Paths ending in `/chat/completions` are kept as-is; versioned paths (`/v2`, `/api/paas/v4`, etc.) get `/chat/completions` appended; empty/`/` paths get `/v1/chat/completions`.

## Commands

- `/thinking-to status` — active/inactive state, config/options (`auto_detect_language`, `adaptive_chunking`, `max_concurrency`, `drain_on_stream_end_ms`), warnings (missing config, missing secret, `circuit_open`), and translation/latency stats
- `/thinking-to last [N] [session_id]` — recent translated entries (default `N=5`)
- `/thinking-to on` | `/thinking-to off` — enable or disable translation and CLI output
- `/thinking-to lang <code>` — set and persist global `target_language` (e.g. `ru`, `uk`, `en`, `de`, `pt-BR`) and clear per-session overrides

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
