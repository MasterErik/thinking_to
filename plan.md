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

## 2. Архитектурное ограничение Hermes и два режима интеграции

По текущей кодовой базе `hermes-agent` (`hermes_cli/plugins.py:118-120`, `agent/stream_delivery.py:468-495`):
- Встроенные stream-хуки `on_stream_start`, `on_stream_delta` (включая `kind="reasoning"` при `plugins.stream_reasoning_deltas: true`) и `on_stream_end` являются **строго observer-only** (асинхронная очередь `agent/plugin_stream_hooks.py`, payload неизменяем, они не могут переписать стандартный вывод `reasoning_callback` в CLI/Desktop).
- `LLM_EXECUTION_MIDDLEWARE` (`agent/turn_api_call.py:139`) оборачивает вызов провайдера, но не получает ссылку на `agent.reasoning_callback`.

Поэтому план предусматривает поэтапную архитектуру с двумя уровнями:

### Вариант A (Рекомендуемый, полная замена текста в UI):
Минимальное универсальное расширение Plugin Surface в `hermes-agent` (в духе `plugins/AGENTS.md`: *"widen the generic plugin surface, never hardcode plugin-specific logic into core"*):
- Новый синхронный transform-интерфейс в `hermes_cli/plugins.py` и `agent/stream_delivery.py`:
  - `transform_reasoning_display` (или stream-фильтр на UI-ветке перед `self._call_quietly(self.reasoning_callback, text)` + принудительный `flush` перед переходом к обычному текстовому ответу / `tool_call` / `on_stream_end`).
  - Контекст вызова: `session_id`, `turn_id`, `model`, `provider`, `delta`, `event` (`"delta" | "flush"`).
  - При ошибке или таймауте трансформера (fail-open) в UI проходит оригинальный `delta`.
- Плагин `thinking_to` регистрирует обработчик `transform_reasoning_display`, буферизует токены до границ предложений/абзацев и стримит в UI уже переведённый русский текст с минимальным отставанием (~1 предложение).

### Вариант B (100% внешний плагин без правки ядра Hermes):
Если не трогать `hermes-agent` вообще:
- Плагин подписывается на существующие `on_stream_start`, `on_stream_delta` (требует `plugins.stream_reasoning_deltas: true` в `config.yaml`) и `on_stream_end`.
- Буферизует и переводит мысли асинхронно в фоне; оригинальный английский `reasoning` при желании скрывается через `display.show_reasoning: false`.
- Переведённые мысли доступны через:
  - Live-файл/поток в `<hermes_home>/plugin-data/thinking-to/live.log` (удобно читать рядом в отдельном окне/хвосте),
  - SQLite-хранилище последних мыслей по сессиям (`plugins.plugin_storage`),
  - Slash-команду `/thinking-to last` / `/thinking-to on|off|lang <xx>` и опциональную вкладку в Dashboard (`dashboard/`).

> **Рекомендация:** реализовать ядро переводчика как чистый независимый пакет в `C:\Java\go\thinking_to`, поддерживающий **оба** режима: сразу рабочий Вариант B на текущем SDK + готовую интеграцию с `transform_reasoning_display` (Вариант A), который добавляется отдельным маленьким патчем (~35 строк) в `hermes-agent`.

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
  - для Варианта B (работает сразу): `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`
  - для Варианта A (после патча ядра): `transform_reasoning_display`
- `config_schema` (настраивается пользователем в `config.yaml` под `plugins.entries.thinking-to.settings`):
  - `enabled` (`boolean`, default `true`)
  - `target_language` (`string`, default `"ru"`)
  - `mode` (`string`, default `"auto"` — `"display_transform" | "observer" | "auto"`)
  - `provider_base_url` (`string`, default `""` — если пусто, пытается взять маршрут из `auxiliary` в `config.yaml` или OpenAI-compat URL)
  - `model` (`string`, default `"openai/gpt-oss-120b"` — или другая быстрая модель, напр. `deepseek-flash`)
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
- Настройки вызова переводчика: `temperature: 0.1`, `reasoning: disabled / effort: none`, короткий `timeout_s` (по умолчанию `6.0`), без стриминга (короткий чанк 150–450 символов переводится за ~250–600 мс одним ответом).
- Получение ключей и конфигурации:
  - Использует только разрешённый Public Plugin API (`hermes_cli.config`, `agent.secret_scope.get_secret`, `plugins.plugin_storage`, `plugins.plugin_utils`), чтобы `hermes plugins validate` проходил без единого предупреждения о приватных импортах и плагин работал даже при `plugins.isolation: host`.
  - Если у пользователя не задан отдельный `provider_base_url` / `api_key_env`, умеет аккуратно подхватывать конфиг из секции `auxiliary` (`config.yaml`) + ключи через `secret_scope`.

### 5.4. Сборка и порядок чанков (`pipeline.py`)
- Чтобы перевод предложений не перемешивался по порядку:
  - На каждый активный `stream_id` выделяется упорядоченная очередь чанков (или один выделенный worker через `spawn_context_thread` — по правилу `plugins/AGENTS.md:113`, никогда не голый `threading.Thread`, чтобы сохранять контекст профиля).
  - Пока чанк №2 переводится, чанк №3 уже может буферизоваться; доставка в UI/лог строго FIFO.
  - В режиме Варианта A (`transform_reasoning_display`) поддерживается также `flush(session_id, stream_id)` с ограниченным ожиданием (например, до `timeout_s`), чтобы хвост переведённых мыслей успел отобразиться до начала финального ответа.
  - В конце сессии (`on_session_end`) и по TTL очищаются устаревшие буферы.

### 5.5. Slash-команды и диагностика (`__init__.py`, `store.py`)
- `ctx.register_command("thinking-to", ...)`:
  - `/thinking-to status` — текущий режим (`display_transform` / `observer`), модель-переводчик, статистика (переведено чанков, пропущено как уже на целевом языке, ошибки/фоллбэки, средняя задержка).
  - `/thinking-to last [N]` — показать последние N переведённых блоков мыслей из SQLite (`store.py`).
  - `/thinking-to on | off` и `/thinking-to lang <code|ru|en>` — переключение настройки через `save_plugin_setting` (если доступно) или runtime override.

---

## 6. Минимальный патч ядра `hermes-agent` для Варианта A (опциональный, отдельным шагом)

Чтобы перевод подменял именно штатный блок размышлений в CLI / Desktop / Gateway:
1. В `hermes_cli/plugins.py`: добавить `transform_reasoning_display` в `VALID_HOOKS` с контрактом (принимает `session_id, text, phase="delta"|"flush", model, provider`; возвращает переведённую строку или `None`).
2. В `agent/stream_delivery.py`:
   - В `_fire_reasoning_delta` (перед `self._call_quietly(self.reasoning_callback, text)`): при наличии активного хука `transform_reasoning_display` пропустить `text` через него (если вернулась непустая строка — отдать её в `reasoning_callback`; если `""` — значит буфер копит предложение; при ошибке/исключении — отдать оригинал).
   - При первом обычном `text`-дельта, при `tool_call` и при завершении ответа модели (когда `reasoning` блок закончился) вызвать `transform_reasoning_display(..., text="", phase="flush")`, чтобы доотдать остаток буфера в `reasoning_callback`.
3. Покрыть unit-тестами в `tests/agent/test_stream_reasoning_transform.py` (буферизация, flush, fail-open при ошибке плагина, неизменность `assistant_msg["reasoning"]` и подписей).

---

## 7. Этапы реализации и приёмка

### Этап 1. Каркас и чистая логика (TDD)
- Создать структуру `C:\Java\go\thinking_to` (`plugin.yaml`, `README.md`, `settings.py`, `lang_detect.py`, `chunker.py`, `translator.py`, `pipeline.py`, `store.py`).
- Написать и прогнать unit-тесты:
  - `test_lang_detect.py` (кириллица пропускается, английский + пути Windows/блоки кода переводятся),
  - `test_chunker.py` (корректная резка предложений, игнор точек в `server.rs` / `1.5.0` / `` `code` ``, принудительный flush),
  - `test_translator.py` (локальный mock HTTP-сервер OpenAI Chat Completions, проверка таймаута и fail-open),
  - `test_pipeline.py` (порядок FIFO, изоляция двух параллельных сессий).

### Этап 2. Интеграция как плагин Hermes (Вариант B — без правок ядра)
- Реализовать `register(ctx)` в `__init__.py` (хуки `on_stream_start`, `on_stream_delta`, `on_stream_end`, `on_session_end`, команда `/thinking-to`).
- Подключить в `~/.hermes/plugins/` (symlink/копия или `hermes plugins install C:\Java\go\thinking_to`) и прогнать `hermes plugins validate`.
- Включить `plugins.stream_reasoning_deltas: true` в `config.yaml` и проверить живой прогон на англоязычной модели: в `live.log` и `/thinking-to last` появляется связный русский перевод мыслей, а сама основная модель продолжает работать без ошибок API.

### Этап 3. Живая подмена UI-потока (Вариант A — патч ядра)
- Добавить `transform_reasoning_display` в `hermes_cli/plugins.py` и `agent/stream_delivery.py` (с сохранением `assistant_msg["reasoning"]` и `thoughtSignature` в оригинале).
- Добавить тесты в `tests/agent/` + переключить режим плагина в `display_transform`.
- Проверить в CLI и Desktop: размышления модели (даже при английском thinking у модели) отображаются на русском в реальном времени, а последующие ходы с tool calls не ломаются.

---

## 8. Известные риски и способы закрытия

| Риск | Последствие | Мера в плане |
|---|---|---|
| Искажение `thoughtSignature` / `thinking_blocks` | 400 ошибка от Gemini/Anthropic на следующем ходе | Переводим только UI-копию (`reasoning_callback`), не касаемся `assistant_msg` |
| Порча путей/кода при переводе | Переводчик переводит имена переменных или портит `C:\...` | Жёсткий системный промпт + защита inline code при детекте языка + unit-тесты |
| Задержка стрима / зависание переводчика | Тормозит показ мыслей | Быстрая модель без reasoning (`deepseek-flash`), короткий `timeout_s=6.0`, fail-open отдача оригинала |
| Рекурсия (переводчик вызывает сам себя) | Бесконечный цикл запросов | Прямой HTTP/OpenAI-compat вызов вне `AIAgent` и без `reasoning_callback` |
| Потеря профиля в `plugins.isolation: host` | Отказ доступа к секретам или state.db | Использование только Public Plugin API (`secret_scope`, `plugin_storage`, `spawn_context_thread`) |
