# План плагина `thinking_to` — перевод потока размышлений LLM в реальном времени

> **Целевой каталог плагина:** `C:\Java\go\thinking_to`  
> **Платформа:** Hermes Agent (Plugin Manifest v2, Python 3.11+/3.14, pure stdlib, совместимость с `plugins.isolation: in_process` и `host`)  
> **Статус:** Реализован (все этапы и пункты раздела 7 выполнены; `81 passed, 5 subtests passed`, `hermes plugins validate`: `ok: true`, `host_ready: true`, `warnings: []`).

---

## 1. Цель и ключевой принцип

Плагин `thinking_to` переводит внутренние размышления любой модели (`kind="reasoning"`) на целевой язык (по умолчанию `ru`) с помощью быстрой модели-переводчика (по умолчанию `openai/gpt-oss-120b`) по обязательному OpenAI-compatible эндпоинту `translator_url`, сохраняя при этом:

1. **Целостность истории и API-подписей (КРИТИЧНО):**  
   Переводится **только копия в observer-потоке**. Оригинальные поля `assistant_msg["reasoning"]`, `thoughtSignature` (Gemini), `thinking`/`signature` (Anthropic) и `reasoningContent` (Bedrock/OpenAI), которые уходят обратно провайдеру при следующем ходе, **никогда не изменяются** — иначе API отклонит replay истории.
2. **Пропуск без LLM для пустого текста и английского языка (`en`):**  
   Отдельный алфавитный детектор мыслей удалён (модели обычно мыслят на `en`). Фрагмент пропускается за 0 мс (`skipped=True`), если он пуст или первичный подтег `target_language` равен `"en"`.
3. **Защита от рекурсии:**  
   Модель-переводчик вызывается напрямую по HTTP/1.1 keep-alive (`http.client`, вне основного `AIAgent`), без `reasoning_callback` и с выключенным reasoning (`reasoning_effort: "none"` и `reasoning: {"enabled": false}` в режиме `auto`, с мягким одиночным retry при HTTP 400). Если основная модель не присылает `kind="reasoning"`, плагин не делает ни одного запроса.

---

## 2. Архитектура интеграции со стоковым Hermes (100% внешний observer-плагин без патчей ядра)

По кодовой базе `hermes-agent` v0.23.6+ (`hermes_cli/plugins.py`, `agent/stream_delivery.py`):
- Плагин работает как **100% внешний observer-плагин** без каких-либо правок ядра (`hermes_cli` / `agent/` не патчатся).
- Подписывается на **5 стандартных хуков**: `on_stream_start`, `on_stream_delta` (требует `plugins.stream_reasoning_deltas: true`), `on_stream_end`, `on_session_end`, `pre_llm_call` (чистый observer, возвращает `None`, автоопределяет язык сообщения пользователя).
- Регистрирует **1 инструмент**: `set_thinking_language` (toolset `"thinking_to"`), чтобы модель могла сама переключать язык перевода мыслей.
- Буферизует и переводит мысли асинхронно в фоне (строго FIFO на поток, самозавершающиеся воркеры, неблокирующие `on_stream_end`/`on_session_end`); оригинальный `reasoning` при желании можно скрыть через `display.show_reasoning: false`.
- Переведённые мысли доступны через:
  - Ротируемый live-файл `<hermes_home>/plugin-data/thinking-to/live.log` (ротация в `live.log.1` при 5 MiB),
  - SQLite-хранилище последних мыслей по сессиям (`plugins.plugin_storage`, с колонкой `skipped` и миграцией),
  - Slash-команду `/thinking-to status | last [N] [session_id] | on | off | lang <code>`.
- Подробная документация вынесена в каталог [`docs/`](docs/README.md).

---

## 3. Структура проекта плагина (`C:\Java\go\thinking_to`)

```text
C:\Java\go\thinking_to\
├── AGENTS.md                       # правила разработки и критические инварианты
├── plan.md                         # этот план и принятые решения
├── plugin.yaml                     # манифест плагина (manifest_version: 2, 5 hooks, 1 tool)
├── README.md                       # установка, настройка config.yaml, команды
├── __init__.py                     # точка входа register(ctx), хуки, tool, /thinking-to
├── docs/
│   ├── README.md                   # оглавление и сводка проверок
│   ├── architecture.md             # архитектура, модули, HTTP keep-alive, хранилище
│   ├── hooks.md                    # контракт хуков/инструмента и диаграмма последовательности
│   └── architectural-review.md     # аудит и статус всех исправлений (H1–H4, M1–M8, L1–L8)
├── thinking_to/
│   ├── __init__.py
│   ├── settings.py                 # PluginSettings, валидация translator_url/языка, secret_scope
│   ├── chunker.py                  # инкрементальный потоковый буфер + code-fence защита
│   ├── translator.py               # HTTP/1.1 keep-alive клиент перевода без reasoning
│   ├── pipeline.py                 # observer-only FIFO очереди, _config_lock, auto-exit воркеры
│   └── store.py                    # SQLite-история (миграция skipped) + ротация live.log
└── tests/
    ├── conftest.py
    ├── test_chunker.py             # границы предложений, инкрементальный скан, длинные fences
    ├── test_translator.py          # keep-alive, reconnect, URL-нормализация, repr=False, 400 retry
    ├── test_settings_store.py      # translator_url, валидация, secret_scope, миграция, ротация
    ├── test_pipeline.py            # изоляция сессий, auto-exit воркеры, _config_lock, fail-open
    └── test_plugin.py              # register(ctx), 5 хуков, tool, автоязык, stream_seq, unload
```

---

## 4. Спецификация манифеста и настроек (`plugin.yaml`)

- `manifest_version: 2`
- `name: thinking-to`
- `provides_hooks`: `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, `pre_llm_call`
- `provides_tools`: `set_thinking_language`
- `config_schema` (`plugins.entries.thinking-to.settings`; зарезервированный ключ `model` не используется — вместо него `translator_model`):
  - `enabled` (`boolean`, default `true`)
  - `target_language` (`string`, default `"ru"`)
  - `mode` (`string`, default `"observer"`)
  - `translator_url` (`string`, default `""` — **обязательный** OpenAI-compatible эндпоинт; при отсутствии плагин явно просит пользователя заполнить его)
  - `translator_model` (`string`, default `"openai/gpt-oss-120b"`)
  - `api_key_env` (`string`, default `""` — имя переменной секрета, разрешается строго через `agent.secret_scope.get_secret`)
  - `reasoning_effort` (`string`, default `"none"` — отключение reasoning у модели-переводчика для защиты от рекурсии)
  - `buffer_min_chars` (`integer`, default `120`)
  - `buffer_max_chars` (`integer`, default `450`)
  - `flush_idle_ms` (`integer`, default `700`)
  - `timeout_s` (`number`, default `6.0`)
  - `preserve_original_on_error` (`boolean`, default `true` — fail-open)
  - `keep_history_count` (`integer`, default `50`)
  - `write_live_log` (`boolean`, default `false` — запись переведённого потока в `plugin-data/thinking-to/live.log`)

---

## 5. Ключевые технические модули и алгоритмы

### 5.1. Потоковый буфер (`chunker.py`)
- Инкрементальное состояние сканирования (`_scan_pos`, `_scan_*`) без `O(N²)` перепросмотра буфера на каждой маленькой дельте.
- Безопасные границы абзаца/предложения вне inline backticks и fenced code blocks (`buffer_min_chars` / `buffer_max_chars` / `flush_idle_ms`).
- Свойство `chunk_starts_in_code_fence` и методы `push_with_meta()` / `flush_with_meta()`; при жёстком разрезе внутри длинных или незакрытых code fences предпочитаются переносы строк, а последовательности ограждения (` ``` ` / `~~~`) защищаются `_back_off_fence_run`.

### 5.2. Динамическая смена языка (`__init__.py`)
1. Инструмент `set_thinking_language` (toolset `"thinking_to"`): валидирует код/имя языка, обновляет рантайм и сохраняет `target_language` через `ctx.set_config`.
2. Хук `pre_llm_call` (чистый observer, возвращает `None`): лёгкий stdlib-детектор без сырых backtick-литералов (`chr(96)`), различает `ja`, `ko`, `zh`, `ar`, `he`, `uk`/`ru`, `en`/`de`/`fr`/`es`/`it`/`pt`/`pl`/`nl`; игнорирует короткие, неоднозначные, кодовые, URL/path и image-only сообщения; меняет рантайм транзиентно без перезаписи `config.yaml`.
3. Slash-команда `/thinking-to lang <code>`: валидирует, обновляет рантайм и сохраняет через `ctx.set_config`.

### 5.3. Клиент перевода (`translator.py`)
- Строгий system-промпт с сохранением путей Windows/POSIX, URL, CLI-команд, имён символов, JSON-ключей и блоков кода.
- Per-thread HTTP/1.1 keep-alive пул (`http.client.HTTPConnection` / `HTTPSConnection`) с однократным переподключением при обрыве устаревшего сокета и явным `close()`.
- Нормализация URL строго от `translator_url` (`/chat/completions` сохраняется; для `/v<N>`, `/v<N>beta/openai`, `/v<N>alpha/openai`, `/api/paas/v<N>` и явных путей добавляется `/chat/completions`; `/v1/chat/completions` — только для пустого пути или `/`).
- `api_key` помечен `repr=False`.
- В режиме `reasoning_disabled_mode="auto"` при `reasoning_effort` равном `"none"`/`"disabled"` отправляются `reasoning_effort` и `reasoning: {"enabled": false}`; при HTTP 400 с отказом от параметра выполняется одиночный мягкий retry без него.

### 5.4. Сборка, порядок чанков и хранилище (`pipeline.py`, `store.py`)
- Чистый observer-only пайплайн с `StreamKey = (hermes_home_key, session_id, stream_id)` и монотонным per-session `stream_seq` при отсутствии `stream_id`/`turn_id`.
- Неизменяемый снимок `_PipelineConfig(settings, translator)` под `self._config_lock`; самозавершающиеся воркеры (через `spawn_context_thread`); неблокирующие `end_stream(..., wait=False)` / `end_session(..., wait=False)` и `flush_remaining=True` при коллизии ключа.
- В `ThoughtStore`: `skipped INTEGER NOT NULL DEFAULT 0` с автоматической миграцией, `hermes_home_key` в `append_live_log`, ротация `live.log` → `live.log.1` (5 MiB), фильтр `session_id` (и опциональный `hermes_home_key`) в `get_last`, запрет на закрытие внешних `db_conn` и соединений `plugin_db()`.

### 5.5. Slash-команды (`__init__.py`)
- `/thinking-to status` — состояние, режим, `target_language`, `translator_model`, `translator_url` (или `<missing>`), статистика и подсказка при отсутствии конфигурации.
- `/thinking-to last [N] [session_id]` — последние `N` записей с опциональным фильтром по сессии и флагами `[fallback]` / `[skipped]`.
- `/thinking-to on | off` и `/thinking-to lang <code>`.

---

## 6. Приёмка и проверки

Все проверки пройдены на стоковом Hermes v0.23.6+:

1. `uv run --with pytest python -m pytest -q` → `81 passed, 5 subtests passed`.
2. `hermes plugins validate C:\Java\go\thinking_to --json` → `ok: true`, `isolation.verdict: "host"`, `host_ready: true`, `warnings: []`, `security scan: safe`, `declared tools/hooks: matches registrations`.
3. `hermes plugins doctor C:\Java\go\thinking_to --ci` → `OK`, `0` ошибок, `1 tool(s), 5 hook(s)`.

---

## 7. Принятые архитектурные решения и статус реализации (по итогам аудита `docs/architectural-review.md`)

Все согласованные решения реализованы и покрыты тестами:

| Пункт аудита | Принятое решение | Статус |
|---|---|---|
| **1. Конфигурация, `translator_url` и `auxiliary` (`H1`, `H2`, `M1`)** | • Обязательный **`translator_url`** во всём контракте (`plugin.yaml`, `settings.py`, `translator.py`, `README.md`, тестах) с явной подсказкой при отсутствии.<br>• Модель по умолчанию (`translator_model`): **`openai/gpt-oss-120b`**.<br>• Полный отказ от cross-block `auxiliary.*` fallback и plaintext `api_key`; секреты строго через `agent.secret_scope.get_secret` (`api_key_env`). | ✅ Выполнено |
| **2. Детектор языка (`H3`) и смена языка по диалогу** | • Старый алфавитный детектор мыслей и настройка порога скрипта удалены полностью; пропуск без LLM только для пустого текста и `target_language == "en"`.<br>• Динамическая смена языка совмещает tool `set_thinking_language`, observer-хук `pre_llm_call` и команду `/thinking-to lang <code>`. | ✅ Выполнено |
| **3. Чистый observer-only (`H4`)** | Удалены неиспользуемые методы синхронного Варианта A и `_await_items` из `pipeline.py`; гонка с `flush_idle_ms` устранена. | ✅ Выполнено |
| **4. Потоки, `on_stream_end`, TTL и коллизии `stream_id` (`M2`, `M3`, `M6`)** | Самозавершающийся воркер после idle-flush, неблокирующие `on_stream_end`/`on_session_end` (`wait=False`; `wait=True` только в `_on_unload`), `flush_remaining=True` при коллизии и монотонный per-session `stream_seq`. | ✅ Выполнено |
| **5. `update_settings()` и `_RUNTIME_SLOT` (`M4`, `M5`)** | Добавлен `_config_lock` с неизменяемым снимком `_PipelineConfig(settings, translator)`; сохранён единый `_RUNTIME_SLOT`. | ✅ Выполнено |
| **6. HTTP-клиент переводчика (`M7`, `L2`, `L3`)** | • При отсутствии `kind="reasoning"` дельт плагин делает 0 запросов. На запрос к `translator_url` отключается reasoning (`reasoning_effort` + `reasoning: {"enabled": false}`) с одиночным мягким retry при HTTP 400.<br>• Реализован per-thread HTTP/1.1 keep-alive пул (`http.client`) с переподключением и `close()`.<br>• Нормализация URL строится строго от `translator_url` без принудительного `/v1` для явных/версионных путей. | ✅ Выполнено |
| **7. Безопасность, хранилище, сканер и документация (`M8`, `L1`, `L4`, `L5`, `L6`, `L7`, `L8`)** | • `M8`: предупреждение сканера снято (`warnings: []`, `security scan: safe`).<br>• `L1`: `repr=False` на `api_key` в `TranslatorConfig` и `PluginSettings`.<br>• `L4`: добавлены `validate_translator_url` и `validate_language_code`.<br>• `L5`: `hermes_home_key` в `append_live_log`, ротация `live.log` → `live.log.1`, колонка `skipped` с миграцией, `/thinking-to last [N] [session_id]`.<br>• `L6`: `ThoughtStore.close()` не закрывает внешние `db_conn` и `plugin_db()`.<br>• `L7`: инкрементальное сканирование и безопасный разрез длинных/незакрытых code fences в `chunker.py`.<br>• `L8`: удалена служебная строка в конце `plan.md`, синхронизированы `AGENTS.md`, `README.md` и `docs/`. | ✅ Выполнено |

---

## 8. Известные риски и способы закрытия

| Риск | Последствие | Мера реализации |
|---|---|---|
| Искажение `thoughtSignature` / `thinking_blocks` | 400 ошибка от Gemini/Anthropic на следующем ходе | Observer-only поток (`on_stream_delta`), `assistant_msg` никогда не модифицируется |
| Порча путей/кода при переводе | Переводчик меняет имена переменных или портит `C:\...` | Жёсткий системный промпт + защита code fences / inline backticks в `chunker.py` + unit-тесты |
| Задержка стрима / зависание переводчика | Отставание перевода мыслей | Быстрая модель по умолчанию (`openai/gpt-oss-120b`), HTTP keep-alive, `timeout_s=6.0`, неблокирующий `on_stream_end`, fail-open отдача оригинала |
| Рекурсия (переводчик вызывает сам себя) | Бесконечный цикл запросов | Прямой HTTP-вызов вне `AIAgent`, без `reasoning_callback`, с отключением reasoning и 400 retry |
| Потеря профиля в `plugins.isolation: host` | Отказ доступа к секретам или state.db | Только Public Plugin API (`secret_scope`, `plugin_storage`, `spawn_context_thread`, `SingletonSlot`) |
