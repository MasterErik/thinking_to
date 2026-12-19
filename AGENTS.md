# AGENTS.md — `thinking_to`

Руководство для ИИ-агентов и разработчиков, работающих в репозитории `C:\Java\go\thinking_to`.
Актуальная документация: [docs/README.md](docs/README.md), [docs/architecture.md](docs/architecture.md), [docs/hooks.md](docs/hooks.md), [docs/architectural-review.md](docs/architectural-review.md), исходный план и решения: [plan.md](plan.md).

## 1. Назначение проекта

`thinking_to` — самостоятельный внешний **observer-only** плагин для **Hermes Agent** (Plugin Manifest v2, Python 3.11+, pure stdlib, совместимость с `plugins.isolation: in_process` и `host`).
Задача плагина — переводить поток внутренних размышлений LLM (`kind="reasoning"`) на целевой язык (по умолчанию `ru`) в реальном времени через быструю модель-переводчик (по умолчанию `openai/gpt-oss-120b`) по обязательному OpenAI-compatible адресу `translator_url`.

## 2. Критические инварианты (не нарушать)

1. **Неизменность истории и API-подписей:**
   - Плагин работает строго в режиме `observer` (без патчей ядра и без подмены ответа).
   - Оригинальные поля сообщений (`assistant_msg["reasoning"]`, `thoughtSignature` Gemini, `thinking`/`signature` Anthropic, `reasoningContent` Bedrock/OpenAI), отправляемые провайдеру на следующем ходе, **никогда не изменяются**.
2. **Защита от рекурсии:**
   - Вызов модели-переводчика выполняется напрямую по HTTP/1.1 keep-alive (`http.client`, вне `AIAgent`), без `reasoning_callback` и с отключённым reasoning (`reasoning_effort: "none"` и `reasoning: {"enabled": False}` в режиме `auto`, с мягким одиночным retry при HTTP 400).
   - Если основная модель не присылает дельты с `kind="reasoning"`, плагин не делает ни одного запроса к переводчику.
3. **Обязательный `translator_url` и строгие секреты:**
   - `translator_url` обязателен всегда; **никакого** скрытого fallback на сторонние `auxiliary.*` блоки из `config.yaml`. При отсутствии/невалидности URL плагин логирует предупреждение, сообщает об этом в `/thinking-to status` / `on` и пропускает обработку потоков.
   - Секреты читаются строго через `agent.secret_scope.get_secret` (по имени переменной `api_key_env`). Никогда не хранить plaintext `api_key` в `config.yaml`/`plugin.yaml`, не читать `os.environ` напрямую, и всегда держать `repr=False` на полях `api_key`.
4. **Пропуск без LLM только для пустого текста и `en`:**
   - Отдельный модуль детекта языка мыслей удалён: модели обычно мыслят на английском. Чанк пропускается за 0 мс (`skipped=True`) только если текст пуст или первичный подтег `target_language` равен `"en"`.
5. **Fail-open по умолчанию:**
   - При ошибке сети, HTTP-ошибке, таймауте (`timeout_s`) или некорректном ответе плагин не блокирует основной поток и (при `preserve_original_on_error: true`) возвращает исходный текст (`fallback=True`).
6. **Сохранение кода, путей и идентификаторов:**
   - Системный промпт переводчика и `chunker.py` (инкрементальное сканирование, учёт code fences и inline backticks) не должны искажать имена файлов, пути Windows/POSIX, CLI-команды, имена переменных/символов, JSON-ключи и блоки кода ```` ```...``` ````.
7. **Строгий порядок FIFO, неблокирующие хуки и изоляция потоков:**
   - Буферы и очереди привязываются к `(hermes_home_key, session_id, stream_id)` (при отсутствии `stream_id`/`turn_id` генерируется монотонный per-session `stream_seq`).
   - Воркеры самозавершаются после опустошения очереди и буфера; `on_stream_end` и `on_session_end` вызываются с `wait=False` (`shutdown(wait=True)` только в `_on_unload`).
   - Снимок `(settings, translator)` защищён `self._config_lock`.
   - `ThoughtStore.close()` закрывает только соединения, созданные самим `ThoughtStore` (или через `db_factory`), и никогда не закрывает внешнее `db_conn` или `plugin_db()`.

## 3. Контракт Hermes Plugin SDK и изоляция (`host` / `in_process`)

Плагин обязан проходить `hermes plugins validate` с `ok: true`, `host_ready: true` и `0 warnings`, и работать при `plugins.isolation: host`.

- **Только Public Plugin API:**
  - Манифест `plugin.yaml` (`manifest_version: 2`, `name: thinking-to`, 5 `provides_hooks`, 1 `provides_tools`).
  - Конфигурация: `ctx.get_config(key, default)` / `ctx.set_config(key, value)` (поддерево `plugins.entries.thinking-to.settings.*`).
  - Хуки: `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, `pre_llm_call` (чистый observer, возвращает `None`, автоопределяет язык сообщения пользователя).
  - Инструмент: `set_thinking_language` (toolset `"thinking_to"`).
  - Команда: `/thinking-to <status | last [N] [session_id] | on | off | lang <code>>`.
  - Персистентное хранилище и live-логи: `plugins.plugin_storage` (`plugin_data_dir("thinking-to")`, `plugin_db("thinking-to")`). Запрещено писать состояние в каталог установки плагина.
  - Секреты: `agent.secret_scope.get_secret(...)`.
  - Потоки/воркеры: `agent.memory_provider.spawn_context_thread` (или явное копирование `contextvars`).
  - Синглтон рантайма: `plugins.plugin_utils.SingletonSlot`.
- **Динамическая смена языка (3 механизма):**
  1. Инструмент `set_thinking_language` (валидирует, обновляет рантайм, сохраняет через `ctx.set_config`).
  2. Хук `pre_llm_call` (лёгкий stdlib-детектор без сырых backtick-литералов в regex; меняет рантайм транзиентно без перезаписи `config.yaml`).
  3. Команда `/thinking-to lang <code>` (валидирует, обновляет рантайм, сохраняет через `ctx.set_config`).

## 4. Актуальная структура проекта

```text
thinking_to/
├── AGENTS.md                       # правила работы в репозитории
├── plan.md                         # архитектура, принятые решения (раздел 7) и риски
├── plugin.yaml                     # манифест v2 (name: thinking-to, 5 hooks, 1 tool)
├── README.md                       # установка, настройка config.yaml, команды
├── __init__.py                     # точка входа register(ctx), хуки, tool, /thinking-to
├── docs/                           # подробная архитектурная документация
│   ├── README.md
│   ├── architecture.md
│   ├── hooks.md
│   └── architectural-review.md
├── thinking_to/
│   ├── __init__.py
│   ├── settings.py                 # PluginSettings, валидация translator_url/языка, secret_scope
│   ├── chunker.py                  # инкрементальный потоковый буфер + code-fence метаданные
│   ├── translator.py               # HTTP/1.1 keep-alive клиент, нормализация URL, 400 retry
│   ├── pipeline.py                 # observer-only очереди, FIFO, _config_lock, auto-exit воркер
│   └── store.py                    # SQLite (миграция skipped) и ротация live.log
└── tests/
    ├── conftest.py
    ├── test_chunker.py
    ├── test_translator.py
    ├── test_pipeline.py
    ├── test_settings_store.py
    └── test_plugin.py
```

## 5. Правила разработки и проверки

- **Тестирование:**
  - Все изменения покрываются unit-тестами в `tests/` (локальные mock HTTP-серверы для `translator.py`, без реальных сетевых вызовов).
  - Запуск тестов: `uv run --with pytest python -m pytest -q`.
  - Валидация Hermes: `hermes plugins validate C:\Java\go\thinking_to --json` (ожидается `ok: true`, `host_ready: true`, `warnings: []`) и `hermes plugins doctor C:\Java\go\thinking_to --ci`.
- **Безопасность и сканер Hermes:**
  - Не использовать сырые литералы обратных кавычек в regex (использовать `chr(96)` или посимвольный парсинг), чтобы не вызывать ложное срабатывание `inline_shell_exec` сканера Hermes.
- **Чистота репозитория:**
  - Никогда не коммитить `.env`, API-ключи, токены, SQLite-базы (`*.db`), логи (`live.log`, `live.log.1`) и кэши (`.venv/`, `__pycache__/`, `.pytest_cache/`).
  - Не добавлять в репозиторий код ядра `hermes-agent` — это самостоятельный плагин.
  - При изменении контрактов настроек, хуков, инструментов или структуры модулей синхронно обновлять `README.md`, `docs/` и `plan.md`.
