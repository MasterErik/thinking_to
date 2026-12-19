# Архитектура плагина `thinking-to`

## 1. Назначение и ключевые инварианты

`thinking-to` — внешний **observer-only** плагин для **Hermes Agent** (Manifest v2, `kind: standalone`, `python_dependencies: []`), работающий на стоковом Hermes v0.23.6+ **без патчей ядра**.

Плагин переводит поток внутренних размышлений LLM (`kind="reasoning"`) на целевой язык (по умолчанию `ru`) через обязательный OpenAI-compatible эндпоинт `translator_url` (модель по умолчанию `openai/gpt-oss-120b`), соблюдая инварианты:

1. **Неизменность истории и подписей провайдера:** плагин только наблюдает за копией дельт из stream-хуков (`on_stream_*`). Оригинальные поля `assistant_msg["reasoning"]`, Gemini `thoughtSignature`, Anthropic `thinking`/`signature` и Bedrock/OpenAI `reasoningContent` никогда не модифицируются.
2. **Обязательный `translator_url` и строгие секреты:** никакого скрытого fallback на сторонние `auxiliary.*` блоки из `config.yaml` и никакого чтения plaintext `api_key`. Секреты разрешаются строго через `agent.secret_scope.get_secret` по `api_key_env` (и никогда через `os.environ`). Поля `api_key` в `PluginSettings` и `TranslatorConfig` помечены `repr=False`.
3. **Защита от рекурсии:** перевод выполняется прямым HTTP/1.1 keep-alive запросом (`http.client`) вне `AIAgent`, без `reasoning_callback`, с отключением reasoning на стороне переводчика (`reasoning_effort: "none"` и `reasoning: {"enabled": false}` в режиме `auto`, плюс одиночный мягкий retry при HTTP 400). Если основная модель не генерирует `kind="reasoning"` дельты, плагин не делает ни одного запроса.
4. **Пропуск без LLM (0 мс / 0 токенов):** отдельный детектор языка мыслей удалён; чанк пропускается (`skipped=True`) только если текст пуст или первичный подтег `target_language` равен `"en"`.
5. **Fail-open по умолчанию:** при сетевых/HTTP ошибках, таймаутах или некорректном ответе при `preserve_original_on_error: true` возвращается исходный текст с пометкой `fallback=True`.
6. **FIFO, самозавершающиеся воркеры и атомарные настройки:** состояние изолировано по `StreamKey = (hermes_home_key, session_id, stream_id)`. При отсутствии `stream_id`/`turn_id` генерируется монотонный per-session `stream_seq`. Воркеры создаются через `agent.memory_provider.spawn_context_thread` (с сохранением `contextvars`) и автоматически завершаются после опустошения очереди и буфера. Снимок `(settings, translator)` защищён `_config_lock`.
7. **Совместимость с `plugins.isolation: host`:** используются только Python 3.11+ stdlib и Public Plugin API Hermes (`ok: true`, `host_ready: true`, `warnings: []`).

---

## 2. Компонентная схема

```mermaid
flowchart LR
    Hermes["Hermes Agent Core\n(stream_delivery / plugins)"]
    Entry["__init__.py\nregister(ctx)\n_RUNTIME_SLOT"]
    Settings["settings.py\nload_settings()\nPluginSettings"]
    Pipeline["pipeline.py\nReasoningPipeline\n_config_lock + FIFO workers"]
    Chunker["chunker.py\nReasoningChunker\n(incremental scan)"]
    Translator["translator.py\nTranslator\n(http.client keep-alive)"]
    Store["store.py\nThoughtStore"]
    HTTP["OpenAI-compat HTTP\nPOST <translator_url>"]
    DB[("SQLite\nplugin_db('thinking-to')\n+ skipped col")]
    Log[("live.log -> live.log.1\n5 MiB rotation")]
    Cmd["/thinking-to\nstatus | last [N] [sid] | on | off | lang"]
    Tool["tool: set_thinking_language"]

    Hermes -->|"on_stream_start / delta / end\non_session_end / pre_llm_call"| Entry
    Hermes -->|"slash command"| Cmd
    Hermes -->|"tool call"| Tool
    Cmd --> Entry
    Tool --> Entry
    Entry --> Settings
    Settings -->|"ctx.get_config +\nsecret_scope.get_secret"| Hermes
    Entry --> Pipeline
    Pipeline --> Chunker
    Pipeline --> Translator
    Translator -->|"HTTP/1.1 keep-alive"| HTTP
    Pipeline --> Store
    Store --> DB
    Store -->|"write_live_log: true"| Log
```

---

## 3. Структура и ответственность модулей

| Файл | Назначение | Ключевые сущности |
|---|---|---|
| [`plugin.yaml`](../plugin.yaml) | Манифест v2: `name: thinking-to`, `provides_hooks` (5), `provides_tools` (1), `config_schema` (14 параметров) | `translator_url` (обязательный), `translator_model: "openai/gpt-oss-120b"` |
| [`__init__.py`](../__init__.py) | Точка входа `register(ctx)`, хуки, tool, slash-команда, детектор языка сообщений пользователя, `stream_seq` | `_RUNTIME_SLOT`, `_PluginRuntime`, `_detect_user_language`, `_extract_stream_coords`, `set_thinking_language_tool`, `handle_command`, `_on_unload` |
| [`thinking_to/settings.py`](../thinking_to/settings.py) | Загрузка настроек строго из `ctx.get_config`, валидация URL и кода языка, секреты через `agent.secret_scope.get_secret` | `PluginSettings` (`api_key` с `repr=False`, `is_configured`, `missing_required_settings()`, `validation_errors()`, `missing_config_message()`), `validate_translator_url`, `validate_language_code`, `format_missing_config_message`, `load_settings` |
| [`thinking_to/chunker.py`](../thinking_to/chunker.py) | Инкрементальная потоковая буферизация дельт по границам абзацев/предложений с учётом code fences (`` ``` `` / `~~~`), inline backticks и сокращений | `ReasoningChunker`, `chunk_starts_in_code_fence`, `push` / `push_with_meta`, `flush` / `flush_with_meta`, `_scan_boundaries`, `_back_off_fence_run`, `_hard_split_index` |
| [`thinking_to/translator.py`](../thinking_to/translator.py) | Прямой OpenAI-compatible HTTP/1.1 keep-alive клиент перевода без `AIAgent` | `TranslatorConfig` (`translator_url`, `api_key` с `repr=False`, `extra_body`, `reasoning_disabled_mode="auto"`), `_ConnectionPool`, `normalize_chat_completions_url`, `_strip_rejected_reasoning_params`, `Translator` (`close()` + context manager) |
| [`thinking_to/pipeline.py`](../thinking_to/pipeline.py) | Observer-only оркестрация per-stream очередей, FIFO-воркеров, idle-flush, TTL-вытеснения и атомарного конфига | `_PipelineConfig`, `_config_lock`, `_is_english_target`, `_spawn_context_thread`, `ReasoningPipeline`, самозавершающийся `_worker_loop`, неблокирующие `end_stream`/`end_session` (`wait=False`), `flush_remaining=True` при коллизии |
| [`thinking_to/store.py`](../thinking_to/store.py) | Персистентная SQLite-история (с миграцией колонки `skipped`) и ротация `live.log` | `ThoughtRecord` (`skipped: bool`), `_ensure_schema_and_migrations`, `ThoughtStore`, `DEFAULT_LIVE_LOG_MAX_BYTES = 5 MiB`, `_closeable_conn_ids`, `record_thought`, `get_last`, `append_live_log`, `close` |

---

## 4. Конфигурация, HTTP-клиент и нормализация URL

Параметры читаются строго из `plugins.entries.thinking-to.settings.*` через `ctx.get_config(key, None)`. Параметр `hermes_config` в `load_settings(...)` сохранён только для совместимости сигнатуры и игнорируется.

- **Обязательность `translator_url`:** если URL пуст или невалиден, `settings.is_configured == False`. На загрузке логируется предупреждение, `/thinking-to status` и `/thinking-to on` показывают `missing_config_message()`, а stream-хуки не создают лишнюю работу.
- **Нормализация `normalize_chat_completions_url(translator_url)`:**
  - пустой или не-HTTP(S) URL → `ValueError`;
  - путь оканчивается на `/chat/completions` → без изменений;
  - пустой путь или `/` → добавляется `/v1/chat/completions`;
  - путь вида `/v<N>`, `/v<N>beta/openai`, `/v<N>alpha/openai`, `/api/paas/v<N>` или иной явный путь → добавляется `/chat/completions` (без принудительного `/v1`).
- **Keep-alive пул (`_ConnectionPool`):** ключ `(thread_id, scheme, host, port)`. Повторно использует открытый сокет `http.client.HTTPConnection`/`HTTPSConnection`, при обрыве устаревшего соединения делает одну попытку переподключения, и закрывает все соединения при `Translator.close()` (вызывается в `ReasoningPipeline.shutdown()` для текущего и заменённых переводчиков).
- **Отключение reasoning у переводчика:** при `reasoning_disabled_mode="auto"` (по умолчанию) и `reasoning_effort` равном `"none"`/`"disabled"` отправляются и `reasoning_effort`, и `reasoning: {"enabled": false}`. При ответе HTTP 400 с упоминанием отклонённого параметра выполняется одиночный мягкий retry без соответствующего поля (поддерживаются также режимы `both`, `effort`, `extra_body`, `off`).
- **Тестовый/явный `llm_client`:** в `Translator` сохранена возможность передать внешний `llm_client` с методом `.complete(...)` при пустом `translator_url`, но плагин в `__init__.py` работает только через `translator_url`.

---

## 5. Динамическая смена языка

1. **Инструмент `set_thinking_language`** (toolset `"thinking_to"`): принимает `language` (ISO/BCP-47 код или название), нормализует через `_normalize_language_input`, обновляет рантайм и сохраняет через `ctx.set_config("target_language", code)`.
2. **Хук `pre_llm_call`**: чистый observer (всегда возвращает `None`). Извлекает текст пользователя (`_extract_user_text`, включая мультимодальные массивы text-блоков), очищает код (без backtick-литералов в regex, через `chr(96)`), URL и пути, определяет язык (`ja`, `ko`, `zh`, `ar`, `he`, `uk`/`ru`, `en`/`de`/`fr`/`es`/`it`/`pt`/`pl`/`nl`). Короткий, неоднозначный, кодовый или image-only текст игнорируется. При уверенном несовпадении первичного кода обновляет рантайм транзиентно (не перезаписывая сохранённый `config.yaml`).
3. **Команда `/thinking-to lang <code>`**: валидирует код или имя языка, обновляет рантайм и сохраняет через `ctx.set_config("target_language", code)`.

---

## 6. Хранение данных, ротация и диагностика

- **SQLite:** таблица `thoughts` в БД от `plugins.plugin_storage.plugin_db("thinking-to")` с индексами `idx_thoughts_created_at` и `idx_thoughts_session_created`. Колонка `skipped INTEGER NOT NULL DEFAULT 0` создаётся в схеме и безопасно добавляется на существующих БД через `PRAGMA table_info(thoughts)` → `ALTER TABLE`. Лишние записи сверх `keep_history_count` (по умолчанию `50`) удаляются при вставке.
- **Безопасное закрытие соединений:** `ThoughtStore._closeable_conn_ids` отслеживает только соединения, созданные самим `ThoughtStore` (через `data_dir / "data.db"` или `db_factory`). Внешние `db_conn` и соединения от `plugin_db()` никогда не закрываются.
- **Live-лог и ротация:** при `write_live_log: true` чанки пишутся в `<hermes_home>/plugin-data/thinking-to/live.log` с метаданными `[<ts> home=... session=... stream=... lang=... fallback=true skipped=true]`. При превышении `live_log_max_bytes` (по умолчанию `5 MiB`, `0` — отключено) файл атомарно ротируется в `live.log.1` через `os.replace`.
- **Slash-команда `/thinking-to`** (`busy_policy="dispatch"`):
  - `status` — состояние, режим, `target_language`, `translator_model`, `translator_url` (или `<missing>`), статистика и предупреждение при отсутствии конфигурации.
  - `last [N] [session_id]` — последние `N` записей (по умолчанию `5`), опциональный фильтр `session_id`, пометки `[fallback]` и `[skipped]`.
  - `on` / `off` — переключение `enabled` в памяти и через `ctx.set_config`.
  - `lang <code>` — переключение и сохранение `target_language`.

---

## 7. Жизненный цикл и изоляция

- **Загрузка:** `register(ctx)` загружает настройки, логирует предупреждение при невалидном/пустом `translator_url`, инициализирует/обновляет единый `_RUNTIME_SLOT`, регистрирует 5 хуков, tool `set_thinking_language`, команду `/thinking-to` и callback `ctx.on_unload(_on_unload)`.
- **Выгрузка:** `_on_unload()` вызывает `rt.pipeline.shutdown(wait=True)` (флашит и завершает все активные воркеры, закрывает текущий и заменённые пулы соединений переводчика, закрывает принадлежащие `ThoughtStore` соединения SQLite) и сбрасывает `_RUNTIME_SLOT.reset()`.
- **Проверка совместимости:** `hermes plugins validate` подтверждает `ok: true`, `isolation.verdict: "host"`, `host_ready: true`, `warnings: []`, `security scan: safe`; `hermes plugins doctor --ci` завершается с `OK`, `0` ошибок, `1 tool(s), 5 hook(s)`.
