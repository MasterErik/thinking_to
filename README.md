# `thinking-to`

Real-time reasoning translator plugin for **Hermes Agent**.

Translates LLM internal reasoning streams (`kind="reasoning"`) into your target language (default: `ru`) without modifying original provider messages or signatures (`thoughtSignature`, `thinking`/`signature`, `reasoningContent`). If the main model sends no reasoning deltas, or `target_language` is `en`, no translator requests are made.

## Install

```bash
hermes plugins install MasterErik/thinking_to
hermes plugins enable thinking-to
```

Or copy/link the directory into `~/.hermes/plugins/thinking-to` (or `$HERMES_HOME/plugins/thinking-to`) and run:

```bash
hermes plugins validate .
hermes plugins enable thinking-to
```

## Configure (`~/.hermes/config.yaml`)

Enable `plugins.stream_reasoning_deltas: true` and set the **required** `translator_url`. Never store raw API keys in `config.yaml` — pass the secret/env variable name via `api_key_env`.

```yaml
plugins:
  stream_reasoning_deltas: true
  isolation: in_process # optional: in_process or host
  entries:
    thinking-to:
      enabled: true
      settings:
        translator_url: "https://openrouter.ai/api/v1" # required
        translator_model: "openai/gpt-oss-120b"
        api_key_env: "OPENROUTER_API_KEY"
        target_language: "ru"
        write_live_log: false

# Optional: hide raw English reasoning in the main UI
display:
  show_reasoning: false
```

- `translator_url` is required; there is no fallback to `auxiliary.*`. If missing, the plugin warns and skips translation until set.
- `reasoning_effort: "none"` is sent by default and automatically stripped if the endpoint rejects it with HTTP 400 (cached per endpoint/model).
- Paths ending in `/chat/completions` are kept as-is; versioned paths (`/v2`, `/api/paas/v4`, etc.) get `/chat/completions` appended; empty/`/` paths get `/v1/chat/completions`.
- Requests use single-shot HTTP POST with `<text>...</text>` source delimiters and fail-open to original text on errors.

## Commands

- `/thinking-to status` — current state, config, and translation/latency stats
- `/thinking-to last [N] [session_id]` — recent translated entries (default `N=5`)
- `/thinking-to on` | `/thinking-to off` — enable or disable translation
- `/thinking-to lang <code>` — set and persist target language (e.g. `ru`, `uk`, `en`, `de`, `pt-BR`)

## Dynamic Language Switching

1. **Slash command:** `/thinking-to lang <code>` (persisted via `ctx.set_config`).
2. **Model tool:** `set_thinking_language` (called by the model when requested; persisted via `ctx.set_config`).
3. **Auto-detect (`pre_llm_call`):** follows clear language shifts in your messages (ignores short/code/URL-only messages; updates runtime only).

## Live Log

When `write_live_log: true`, output is written to `<hermes_home>/plugin-data/thinking-to/live.log` (rotates to `live.log.1` at 5 MiB):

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
