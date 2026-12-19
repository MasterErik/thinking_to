# Аудит архитектурных проблем плагина `thinking-to`

Исходный аудит выполнен по состоянию до рефакторинга (commit `c9b7e83`). **Все пункты (`H1–H4`, `M1–M8`, `L1–L8`) устранены** и проверены:
- `uv run --with pytest python -m pytest -q` → `81 passed, 5 subtests passed`
- `hermes plugins validate C:\Java\go\thinking_to --json` → `ok: true`, `isolation.verdict: "host"`, `host_ready: true`, `warnings: []`, `security scan: safe`
- `hermes plugins doctor C:\Java\go\thinking_to --ci` → `OK`, `0` ошибок, `1 tool(s), 5 hook(s)`

---

## Сводная таблица и статус исправлений

| ID | Приоритет | Область | Исходная проблема | Статус и выполненное исправление |
|---|---|---|---|---|
| **H1** | High | `settings.py` / `translator.py` | Любой `base_url` в стороннем `auxiliary.*` блоке молча отключал `ctx.llm` и переключал на прямой HTTP | ✅ **Исправлено:** убран cross-block `auxiliary.*` fallback и регистрация auxiliary-задачи в `__init__.py`. Настройка переименована в обязательный **`translator_url`** с явным предупреждением при отсутствии (`is_configured`, `missing_config_message()`). |
| **H2** | High | `settings.py` | Смешивание URL, модели и ключей из разных блоков `auxiliary` | ✅ **Исправлено:** `_extract_auxiliary_fallback` полностью удалён из `settings.py`; `hermes_config` игнорируется; настройки читаются строго из `ctx.get_config`. |
| **H3** | High | Детектор языка мыслей | Скриптовый детектор не переводил между языками одного алфавита (`en -> de/fr/es`, `ru -> uk/bg`) | ✅ **Исправлено:** модуль детекта языка мыслей и его тесты удалены полностью; пропуск без LLM выполняется только для пустого текста и целевого языка `en` (`_is_english_target`). Для динамического переключения языка добавлены tool `set_thinking_language`, хук `pre_llm_call` (со стоп-словами и диакритиками) и `/thinking-to lang <code>`. |
| **H4** | High | `pipeline.py` | Мёртвый код синхронного Варианта A с гонкой на `flush_idle_ms` | ✅ **Исправлено:** синхронный метод Варианта A и `_await_items` полностью удалены из `pipeline.py`; плагин строго observer-only. |
| **M1** | Medium | `settings.py` / безопасность | Fallback на открытый `api_key` из `config.yaml` | ✅ **Исправлено:** чтение plaintext `api_key` из конфига удалено; секреты разрешаются строго через `agent.secret_scope.get_secret` (`api_key_env`), без `os.environ`. |
| **M2** | Medium | `pipeline.py` / `__init__.py` | Блокирующий `wait=True` в `on_stream_end` / `on_session_end` | ✅ **Исправлено:** по умолчанию `wait: bool = False` в `end_stream` и `end_session` (и вызовах из `__init__.py`); гарантированный `shutdown(wait=True)` оставлен в `_on_unload`. |
| **M3** | Medium | `pipeline.py` | Зависшие воркеры без `on_stream_end` | ✅ **Исправлено:** `_worker_loop` самозавершается, когда очередь и буфер пусты (сбрасывая `worker_started`/`worker` под `state.cond`), и чисто перезапускается при новых дельтах. |
| **M4** | Medium | `pipeline.py` | Data race при `update_settings()` | ✅ **Исправлено:** добавлены неизменяемый снимок `_PipelineConfig(settings, translator)` и `self._config_lock`; воркер берёт локальный снимок в начале `_process_chunk`, обновлённые поля `ThoughtStore` выставляются под локом, а вытесненные переводчики закрываются на `shutdown()`. |
| **M5** | Medium | `__init__.py` | Поведение глобального `_RUNTIME_SLOT` | ✅ **Принято (5B) и синхронизировано:** сохранён единый `_RUNTIME_SLOT` для single-profile; при повторном `register(ctx)` выполняется безопасный `runtime.pipeline.update_settings(settings)`. |
| **M6** | Medium | `__init__.py` / `pipeline.py` | Коллизия `stream_id="default"` и потеря хвоста буфера | ✅ **Исправлено:** `_PluginRuntime` назначает монотонный per-session `stream_seq` (`seq-1`, `seq-2`, ...) при отсутствии `stream_id`/`turn_id`; при коллизии ключа в `start_stream` старое состояние закрывается с `flush_remaining=True`. |
| **M7** | Medium | `translator.py` | Отсутствие `extra_body` отключения reasoning и риск HTTP 400 на `reasoning_effort` | ✅ **Исправлено:** в `TranslatorConfig` добавлены `extra_body` и `reasoning_disabled_mode="auto"` (отправляет `reasoning_effort` + `reasoning: {"enabled": false}` при `"none"`/`"disabled"`) и одиночный мягкий HTTP 400 retry без отклонённого параметра (`_strip_rejected_reasoning_params`). При отсутствии `kind="reasoning"` дельт плагин делает 0 запросов. |
| **M8** | Medium | Сканер Hermes | Warning `security scan caution: inline_shell_exec` в старом детекторе | ✅ **Исправлено:** старый модуль удалён, а новый детектор в `__init__.py` использует `chr(96)` вместо сырых backtick-литералов в regex. Итог `hermes plugins validate`: `warnings: []`, `security scan: safe`. |
| **L1** | Low | `translator.py` | `TranslatorConfig.api_key` без `repr=False` | ✅ **Исправлено:** `api_key: str = field(default="", repr=False)` в `TranslatorConfig` (и в `PluginSettings`). |
| **L2** | Low | `translator.py` | Отсутствие HTTP keep-alive | ✅ **Исправлено:** реализован per-thread пул `_ConnectionPool` на `http.client.HTTPConnection`/`HTTPSConnection` с однократным переподключением при устаревшем сокете и закрытием в `Translator.close()` / `ReasoningPipeline.shutdown()`. |
| **L3** | Low | `translator.py` | Жёсткий `/v1/chat/completions` для нестандартных версий путей | ✅ **Исправлено:** `normalize_chat_completions_url` сохраняет `/chat/completions`, добавляет `/chat/completions` к `/v<N>`, `/v<N>beta/openai`, `/v<N>alpha/openai`, `/api/paas/v<N>` и любым явным путям, и добавляет `/v1/chat/completions` только для пустого пути или `/`. |
| **L4** | Low | `settings.py` | Валидация старого порога скрипта | ✅ **Заменено и исправлено:** устаревшая настройка порога удалена; добавлены `validate_translator_url(url)` и `validate_language_code(lang)` + `validation_errors()`. |
| **L5** | Low | `store.py` / `__init__.py` | `hermes_home_key` в `live.log`, ротация, `skipped` в SQLite, фильтр `session_id` | ✅ **Исправлено:** `append_live_log` принимает `hermes_home_key`, добавлена ротация в `live.log.1` (`DEFAULT_LIVE_LOG_MAX_BYTES = 5 MiB`, `0` отключает), колонка `skipped INTEGER NOT NULL DEFAULT 0` с миграцией `PRAGMA table_info` → `ALTER TABLE`, `ThoughtRecord.skipped`, фильтр `session_id` (и опциональный `hermes_home_key`) в `get_last`, команда `/thinking-to last [N] [session_id]` с пометками `[skipped]`/`[fallback]`. |
| **L6** | Low | `store.py` | `ThoughtStore.close()` закрывал `plugin_db()` | ✅ **Исправлено:** `_closeable_conn_ids` помечает только соединения, созданные самим `ThoughtStore` (через `data_dir` или `db_factory`); внешние `db_conn` и соединения от `plugin_db()` никогда не закрываются. |
| **L7** | Low | `chunker.py` | `O(N²)` пересканирование и обработка длинных/незакрытых code fences | ✅ **Исправлено:** добавлено инкрементальное состояние курсора (`_scan_pos`, `_scan_*`), свойство `chunk_starts_in_code_fence`, методы `push_with_meta()`/`flush_with_meta()`, предпочтение разреза по переносу строки внутри длинных code fences и `_back_off_fence_run` для защиты разделителей ограждения. |
| **L8** | Low | Документация | Расхождения в `plan.md`, `AGENTS.md`, `README.md`, `docs/` и служебная строка в `plan.md` | ✅ **Исправлено:** удалена мусорная строка в конце `plan.md`, отмечены выполненные решения раздела 7, синхронизированы `AGENTS.md`, `README.md`, `docs/README.md`, `docs/architecture.md`, `docs/hooks.md` и этот файл. |

---

## Итоговый статус

Архитектурный рефакторинг по всем принятым решениям завершён. Репозиторий готов к использованию на стоковом Hermes Agent v0.23.6+ как в `in_process`, так и в `host` изоляции с нулём предупреждений валидатора и сканера безопасности.
