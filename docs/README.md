# Документация плагина `thinking-to`

Каталог `docs/` содержит актуальную архитектурную документацию плагина `thinking-to` (Hermes Agent Plugin Manifest v2, Python 3.11+, pure stdlib, observer-only).

## Содержание

1. [architecture.md](architecture.md) — архитектура, инварианты, модули, обязательный `translator_url`, HTTP/1.1 keep-alive клиент, хранилище (`skipped`, ротация `live.log`), динамическая смена языка и совместимость с `plugins.isolation: host`.
2. [hooks.md](hooks.md) — контракт 5 хуков (`on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, `pre_llm_call`) и инструмента `set_thinking_language`, защита от коллизий `stream_seq`, диаграмма последовательности и цепочка вызовов.
3. [architectural-review.md](architectural-review.md) — аудит архитектурных проблем и статус их исправления (все пункты `H1–H4`, `M1–M8`, `L1–L8` закрыты).

## Быстрая сводка проверок

| Проверка | Команда | Результат |
|---|---|---|
| Unit / интеграционные тесты | `uv run --with pytest python -m pytest -q` | `81 passed, 5 subtests passed` |
| Валидация Hermes | `hermes plugins validate C:\Java\go\thinking_to --json` | `ok: true`, `isolation.verdict: "host"`, `host_ready: true`, `warnings: []`, `security scan: safe`, `declared tools/hooks: matches registrations` |
| Доктор Hermes | `hermes plugins doctor C:\Java\go\thinking_to --ci` | `OK`, 0 ошибок, `1 tool(s), 5 hook(s)` |
