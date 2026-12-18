# План плагина `thinking_to` — перевод потока размышлений LLM в реальном времени

> **Целевой каталог плагина:** `C:\Java\go\thinking_to`  
> **Платформа:** Hermes Agent (Plugin Manifest v2, Python 3.11+/3.14, совместимость с `plugins.isolation: in_process` и `host`)

---

## 1. Цель и ключевой принцип

Плагин `thinking_to` переводит внутренние размышления любой модели (`reasoning` / `<think>` / `thinkingConfig`) на целевой язык (по умолчанию `ru`) с помощью быстрой и дешёвой модели-переводчика (например, `deepseek-flash` или локальной модели), сохраняя при этом:

1. **Целостность истории и API-подписей (КРИТИЧНО):**  
   Переводится **только копия для отображения пользователю**. Оригинальные поля `assistant_msg["reasoning"]`, `thoughtSignature` (Gemini), `thinking`/`signature` (Anthropic) и `reasoningContent` (Bedrock/OpenAI), которые уходят обратно провайдеру при следующем ходе, **никогда не изменяются** — иначе API отклонит replay истории.
2. **Умный пропуск уже переведённого текста:**  
   Если модель уже рассуждает на целевом языке (например, Gemini с `SOUL.md` — доля целевого алфавита выше порога), фрагмент отдаётся напрямую без лишнего запроса к переводчику и без задержки.
3. **Защита от рекурсии и лишних расходов:**  
   Модель-переводчик вызывается вне основного `AIAgent` (без `reasoning_callback` и с выключенным reasoning: `reasoning_effort: none` / без thinking).

---

## 2. Архитектура интеграции со стоковым Hermes (100% внешний плагин без патчей ядра)

По кодовой базе `hermes-agent` v0.23.6+ (`hermes_cli/plugins.py`, `agent/stream_delivery.py`):
- Встроенные stream-хуки `on_stream_start`, `on_stream_delta` (включая `kind="reasoning"` при `plugins.stream_reasoning_deltas: true`), `on_stream_end` и `on_session_end` работают в стоковом Hermes как observer-хуки без каких-либо правок ядра (`hermes_cli` / `agent/` не патчатся).
- Плагин работает как **100% внешний плагин** в режиме `observer`:
  - Подписывается на `on_stream_start`, `on_stream_delta` (требует `plugins.stream_reasoning_deltas: true` в `config.yaml`), `on_stream_end`, `on_session_end`.
  - Буферизует и переводит мысли асинхронно в фоне (строго FIFO на поток); оригинальный `reasoning` при желании можно скрыть через `display.show_reasoning: false`.
  - Переведённые мысли доступны через:
    - Live-файл в `<hermes_home>/plugin-data/thinking-to/live.log` (удобно читать рядом в отдельном окне/хвосте),
    - SQLite-хранилище последних мыслей по сессиям (`plugins.plugin_storage`),
    - Slash-команду `/thinking-to last` / `/thinking-to status` / `/thinking-to on|off|lang <xx>`.
  - Перевод выполняется без рекурсии либо через `ctx.register_auxiliary_task("thinking_to", ...)` + `ctx.llm.complete(..., task="thinking_to")` (когда `provider_base_url` пуст), либо прямым HTTP-запросом (`urllib.request`) при явном `provider_base_url`.

---

## 3. Структура проекта плагина (`C:\Java\go\thinking_to`)

```text
C:\Java\go\thinking_to\
├── plan.md                         # этот план
├── plugin.yaml                     # манифест плагина (manifest_version: 2)
├── README.md                       # установка, настройка config.yaml, примеры
├── __init__.py                     # точка входа register(ctx)
├── thinking_to/
│   ├── __init__.py
│   ├── settings.py                 # чтение plugins.entries.thinking-to.settings + дефолты
│   ├── lang_detect.py              # быстрая эвристика языка (skip уже русских фрагментов)
│   ├── chunker.py                  # потоковый буфер предложений/абзацев + code/path защита
│   ├── translator.py               # клиент перевода (OpenAI-compat / Gemini / auxiliary-route)
│   ├── pipeline.py                 # координация per-session буферов, очередей, flush и TTL
│   └── store.py                    # SQLite-история последних переведённых мыслей + live-лог
└── tests/
    ├── __init__.py
    ├── test_lang_detect.py         # кириллица / смешанный код / латиница
    ├── test_chunker.py             # разрез по границам предложений, таймаут-flush, code fences
    ├── test_translator.py          # мок HTTP-сервера, промпт, сохранение путей/идентификаторов
    ├── test_settings_store.py      # загрузка настроек, auxiliary fallback, SQLite-история и live.log
    ├── test_pipeline.py            # потоковая сборка, A->B->A изоляция сессий, fail-open при ошибке API
    └── test_plugin.py              # register(ctx), хуки Варианта A/B, dedup в auto, /thinking-to и unload
```

---

## 4. Спецификация манифеста и настроек (`plugin.yaml`)

- `manifest_version: 2`
- `name: thinking-to`
- `provides_hooks`:
  - `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end` (только стандартные хуки стокового Hermes, без патчей ядра).
- `config_schema` (настраивается пользователем в `config.yaml` под `plugins.entries.thinking-to.settings`; зарезервированный ключ `model` не используется — вместо него применяется `translator_model`):
  - `enabled` (`boolean`, default `true`)
  - `target_language` (`string`, default `"ru"`)
  - `mode` (`string`, default `"observer"`)
  - `provider_base_url` (`string`, default `""` — если пусто, используется `ctx.llm` с задачей `"thinking_to"`, иначе прямой OpenAI-compat HTTP)
  - `translator_model` (`string`, default `"openai/gpt-oss-120b"` — или другая быстрая модель, напр. `deepseek-flash`)
  - `api_key_env` (`string`, default `""` — имя env-переменной для секрета через `agent.secret_scope.get_secret`, никогда не сам ключ в конфиге)
  - `reasoning_effort` (`string`, default `"none"` — отключение reasoning у модели-переводчика для защиты от рекурсии)
  - `skip_if_target_script_ratio` (`number`, default `0.35` — порог доли символов целевого алфавита для пропуска перевода без вызова LLM)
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
Сырые дельты от модели приходят по 1–4 токена (`"Let's "`, `"check "`, `"the "`, `"file."`).
- Накапливает текст в буфер с привязкой к `(hermes_home_key, session_id, stream_id)`.
- Отдаёт готовый чанк на перевод, когда выполнено одно из условий:
  1. В буфере накопилось `>= buffer_min_chars` и найдена безопасная граница: конец абзаца (`\n\n`), перенос строки или конец предложения (`. `, `! `, `? `), при условии, что мы **не внутри** обратных кавычек `` `...` `` / блока кода ```` ```...``` ```` и точка не является частью имени файла/пути (`server.rs`, `1.2.3`).
  2. Длина буфера достигла `buffer_max_chars` — режем по ближайшему пробелу/переносу строки.
  3. Прошло `flush_idle_ms` без новых дельт или пришёл сигнал `flush` (`on_stream_end` / переход к обычному ответу).

### 5.2. Быстрый детектор языка (`lang_detect.py`)
- Вырезает код в `` `...` ``, пути `C:\...` / `/...` и URL перед подсчётом.
- Если в оставшемся тексте доля символов целевого скрипта (для `ru` — кириллица) `>= skip_if_target_script_ratio` (или букв меньше 12), возвращает `already_target = True` -> текст проходит напрямую за 0 мс и 0 токенов.

### 5.3. Клиент перевода (`translator.py`)
- Жёсткий короткий system-промпт переводчика:
  - Перевести фрагмент внутренних размышлений модели на `<target_language>` естественным техническим языком.
  - Запрещено отвечать на вопрос внутри мыслей, добавлять свои комментарии или менять пути файлов, CLI-команды, имена символов/переменных, JSON-ключи и блоки кода.
  - Выводить только перевод.
- Настройки вызова переводчика: `temperature: 0.1`, `reasoning: disabled / effort: none`, короткий `timeout_s` (по умолчанию `6.0`), без стриминга.
- Два пути маршрутизации (оба без рекурсии и без `AIAgent`):
  1. **По умолчанию (`provider_base_url` пуст):** при регистрации плагин объявляет собственную auxiliary-задачу `ctx.register_auxiliary_task("thinking_to", defaults=...)` с `extra_body={"reasoning": {"enabled": False}}`, а перевод вызывается через `ctx.llm.complete(messages, task="thinking_to", temperature=0.1, timeout=settings.timeout_s)` (не требует флагов `allow_*_override`).
  2. **Явный HTTP-override (`provider_base_url` задан):** прямой `POST` через `urllib.request` на OpenAI-compatible endpoint + ключи строго через `agent.secret_scope.get_secret`.
- Используются только разрешённые символы Public Plugin API (`hermes_cli.config`, `agent.secret_scope.get_secret`, `plugins.plugin_storage`, `plugins.plugin_utils`, `ctx.register_auxiliary_task`, `ctx.llm`), чтобы `hermes plugins validate` и `hermes plugins doctor --ci` проходили без ошибок и предупреждений, а плагин работал даже при `plugins.isolation: host`.

### 5.4. Сборка и порядок чанков (`pipeline.py`)
- Чтобы перевод предложений не перемешивался по порядку:
  - На каждый активный `stream_id` выделяется упорядоченная очередь чанков (один выделенный worker через `spawn_context_thread` с сохранением `contextvars`).
  - Пока чанк №2 переводится, чанк №3 уже может буферизоваться; доставка в хранилище/лог строго FIFO.
  - В конце сессии (`on_session_end`) и по TTL очищаются устаревшие буферы; на `on_unload` вызывается `shutdown()` с закрытием SQLite-соединений.

### 5.5. Slash-команды и диагностика (`__init__.py`, `store.py`)
- `ctx.register_command("thinking-to", ...)`:
  - `/thinking-to status` — текущий режим (`observer`), `translator_model`, статистика (переведено чанков, пропущено как уже на целевом языке, ошибки/фоллбэки, средняя задержка).
  - `/thinking-to last [N]` — показать последние N переведённых блоков мыслей из SQLite (`store.py`).
  - `/thinking-to on | off` и `/thinking-to lang <code|ru|en>` — переключение настройки через `ctx.set_config` и runtime override.

---

## 6. Приёмка и проверки (внешний плагин без правок ядра)

Плагин не требует патчей ядра `hermes-agent` и проверяется следующими шагами:

### Этап 1. Каркас и чистая логика (TDD)
- Модули `C:\Java\go\thinking_to` (`plugin.yaml`, `README.md`, `settings.py`, `lang_detect.py`, `chunker.py`, `translator.py`, `pipeline.py`, `store.py`).
- Unit-тесты в `tests/` (локальные mock HTTP-серверы и mock `ctx.llm`, без сетевых вызовов):
  - `test_lang_detect.py`, `test_chunker.py`, `test_translator.py`, `test_settings_store.py`, `test_pipeline.py`, `test_plugin.py`.

### Этап 2. Интеграция со стоковым Hermes v0.23.6+
- Прогнать `hermes plugins validate . --json` (`ok: true`, `host_ready: true`) и `hermes plugins doctor . --ci` (exit `0`, 0 ошибок, 0 предупреждений).
- Включить `plugins.stream_reasoning_deltas: true` в `config.yaml` (опционально `display.show_reasoning: false`) и проверить живой прогон: в `live.log` и `/thinking-to last` появляется связный перевод мыслей без нарушения истории сообщений.

---

## 8. Известные риски и способы закрытия

| Риск | Последствие | Мера в плане |
|---|---|---|
| Искажение `thoughtSignature` / `thinking_blocks` | 400 ошибка от Gemini/Anthropic на следующем ходе | Переводим только UI-копию (`reasoning_callback`), не касаемся `assistant_msg` |
| Порча путей/кода при переводе | Переводчик переводит имена переменных или портит `C:\...` | Жёсткий системный промпт + защита inline code при детекте языка + unit-тесты |
| Задержка стрима / зависание переводчика | Тормозит показ мыслей | Быстрая модель без reasoning (`deepseek-flash`), короткий `timeout_s=6.0`, fail-open отдача оригинала |
| Рекурсия (переводчик вызывает сам себя) | Бесконечный цикл запросов | Прямой HTTP/OpenAI-compat вызов вне `AIAgent` и без `reasoning_callback` |
| Потеря профиля в `plugins.isolation: host` | Отказ доступа к секретам или state.db | Использование только Public Plugin API (`secret_scope`, `plugin_storage`, `spawn_context_thread`) |
