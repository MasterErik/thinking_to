# AGENTS.md — `thinking_to`

Руководство для ИИ-агентов и разработчиков, работающих в репозитории `C:\Java\go\thinking_to`.
Исходный архитектурный документ проекта: `plan.md`.

## 1. Назначение проекта

`thinking_to` — внешний плагин для **Hermes Agent** (Plugin Manifest v2, Python 3.11+, совместимость с `plugins.isolation: in_process` и `host`).
Задача плагина — переводить поток внутренних размышлений LLM (`reasoning` / `<think>` / `thinkingConfig`) на целевой язык (по умолчанию `ru`) в реальном времени через быструю модель-переводчик.

## 2. Критические инварианты (не нарушать)

1. **Неизменность истории и API-подписей:**
   - Переводится **только копия для UI / наблюдателя**.
   - Оригинальные поля сообщений (`assistant_msg["reasoning"]`, `thoughtSignature` Gemini, `thinking`/`signature` Anthropic, `reasoningContent` Bedrock/OpenAI), отправляемые провайдеру на следующем ходе, **никогда не изменяются**.
2. **Защита от рекурсии:**
   - Вызов модели-переводчика выполняется напрямую (OpenAI-compat / HTTP вне `AIAgent`), без `reasoning_callback` и с отключённым reasoning (`reasoning_effort: none` / без thinking).
3. **Умный пропуск уже переведённого текста:**
   - Перед вызовом переводчика из фрагмента исключаются inline-код `` `...` ``, блоки кода, пути (`C:\...`, `/...`) и URL. Если доля символов целевого алфавита `>= skip_if_target_script_ratio` (или букв меньше порога), фрагмент пропускается за 0 мс без запроса к LLM.
4. **Fail-open по умолчанию:**
   - При ошибке сети, HTTP-ошибке или таймауте (`timeout_s`) плагин не блокирует основной поток и (при `preserve_original_on_error: true`) отдаёт оригинальный текст.
5. **Сохранение кода, путей и идентификаторов:**
   - Системный промпт переводчика и чанкер не должны искажать имена файлов, путей Windows/POSIX, CLI-команды, имена переменных/символов, JSON-ключи и блоки кода ```` ```...``` ````.
6. **Строгий порядок FIFO и изоляция сессий:**
   - Буферы и очереди привязываются к `(hermes_home_key, session_id, stream_id)`. Параллельные сессии не смешиваются; доставка переведённых чанков идёт строго в порядке поступления.

## 3. Контракт Hermes Plugin SDK и изоляция (`host` / `in_process`)

Плагин обязан проходить `hermes plugins validate` без предупреждений о приватных импортах и работать при `plugins.isolation: host`.

- **Только Public Plugin API** (список в `hermes_cli/data/plugin_api.json` в дереве `hermes-agent`):
  - Манифест `plugin.yaml` (`manifest_version: 2`, `name: thinking-to`) + точка входа `register(ctx)` в корневом `__init__.py`.
  - Конфигурация: `ctx.get_config(key, default)` / `ctx.set_config(key, value)` (поддерево `plugins.entries.thinking-to.settings.*` в `config.yaml`).
  - Команды и хуки: `ctx.register_command(...)`, `ctx.register_hook(...)`.
  - Персистентное хранилище и live-логи: только через `plugins.plugin_storage` (`plugin_data_dir("thinking-to")`, `plugin_db("thinking-to")`) или `ctx.state`. Запрещено писать состояние в каталог установки плагина (`~/.hermes/plugins/...`).
  - Секреты: только через `agent.secret_scope.get_secret(...)`. Никогда не хранить ключи в `config.yaml` / `plugin.yaml` и не читать учётные данные напрямую из `os.environ`.
  - Потоки/воркеры: запускать с сохранением профиля (`agent.memory_provider.spawn_context_thread` или явное копирование `contextvars`), не через голый `threading.Thread` без контекста профиля; не кэшировать `hermes_home` глобально.
  - Потокобезопасные ленивые синглтоны: `plugins.plugin_utils.SingletonSlot` / `lazy_singleton`.
- **Два режима интеграции:**
  - **Вариант B (observer, работает на стоковом Hermes без правок ядра):** подписка на `on_stream_start`, `on_stream_delta` (требует `plugins.stream_reasoning_deltas: true`), `on_stream_end`, `on_session_end`; запись в SQLite (`plugin_db`) / опциональный `live.log`; команда `/thinking-to`.
  - **Вариант A (`display_transform`, после опционального патча ядра `hermes-agent`):** хук `transform_reasoning_display` (`phase="delta" | "flush"`). В этом репозитории патч ядра `hermes-agent` не хранится как часть рантайма плагина; плагин должен корректно работать в обоих режимах (включая `mode: auto`).

## 4. Планируемая структура проекта

```text
thinking_to/
├── AGENTS.md                       # правила работы в репозитории
├── plan.md                         # архитектура, спецификация, этапы и риски
├── plugin.yaml                     # манифест плагина (manifest_version: 2, name: thinking-to)
├── README.md                       # установка, настройка config.yaml, команды
├── __init__.py                     # точка входа register(ctx), регистрация хуков и /thinking-to
├── thinking_to/
│   ├── __init__.py
│   ├── settings.py                 # чтение settings + значения по умолчанию + fallback на auxiliary
│   ├── lang_detect.py              # быстрая эвристика целевого алфавита
│   ├── chunker.py                  # потоковый буфер по границам предложений/абзацев
│   ├── translator.py               # HTTP/OpenAI-compat клиент перевода без reasoning
│   ├── pipeline.py                 # per-session очереди, FIFO-доставка, flush и TTL-очистка
│   └── store.py                    # SQLite-история (plugin_db) и опциональный live.log
└── tests/
    ├── test_lang_detect.py
    ├── test_chunker.py
    ├── test_translator.py
    └── test_pipeline.py
```

## 5. Правила разработки и проверки

- **Поэтапность по `plan.md`:**
  1. Чистая логика модулей (`settings`, `lang_detect`, `chunker`, `translator`, `pipeline`, `store`) + unit-тесты (TDD).
  2. Интеграция с Hermes SDK (`__init__.py`, `plugin.yaml`, Вариант B, `hermes plugins validate`).
  3. Поддержка Варианта A (`transform_reasoning_display`) при наличии соответствующего хука в ядре.
- **Тестирование:**
  - Все новые модули и фиксы покрываются unit-тестами в `tests/` (использовать локальные mock HTTP-серверы для `translator.py`, не делать реальных сетевых вызовов в unit-тестах).
  - Проверять запуск тестов локально (через `uv run pytest` / `python -m pytest` / `python -m unittest` в зависимости от настроенного окружения).
  - При проверке интеграции с Hermes обязательно прогонять `hermes plugins validate`.
- **Чистота репозитория и безопасность:**
  - Никогда не коммитить `.env`, API-ключи, токены, SQLite-базы (`*.db`), логи (`live.log`) и кэши (`.venv/`, `__pycache__/`, `.pytest_cache/`).
  - Не добавлять в репозиторий код ядра `hermes-agent` — это самостоятельный плагин.
  - При изменении контрактов настроек, хуков или структуры модулей синхронно обновлять `README.md` и `plan.md`.
