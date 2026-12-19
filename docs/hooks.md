# Хуки, инструмент и запуск перевода в `thinking-to`

## 1. Какие хуки и инструменты регистрирует плагин

В манифесте [`plugin.yaml`](../plugin.yaml#L16-L24) объявлены и в [`__init__.py`](../__init__.py#L704-L717) зарегистрированы **5 стандартных observer-хуков** и **1 инструмент** стокового Hermes Agent v0.23.6+:

| Точка входа | Тип | Где регистрируется | Назначение | Условие срабатывания | Что вызывает |
|---|---|---|---|---|---|
| `on_stream_start` | hook | [`__init__.py:572-580, 704`](../__init__.py#L572-L580) | Инициализирует состояние буфера и назначает `stream_id` (при отсутствии — новый `seq-N`) | `cfg.enabled and cfg.is_configured` | `rt.pipeline.start_stream(session_id, stream_id, hermes_home_key=home_key)` |
| `on_stream_delta` | hook | [`__init__.py:582-598, 705`](../__init__.py#L582-L598) | **Главный вход перехвата и запуска перевода.** Принимает дельты рассуждений | `kwargs.get("kind") == "reasoning"`, непустая `str` в `delta`, `cfg.enabled and cfg.is_configured` (и `plugins.stream_reasoning_deltas: true`) | `rt.pipeline.push_delta(delta, session_id=..., stream_id=..., hermes_home_key=...)` |
| `on_stream_end` | hook | [`__init__.py:600-608, 706`](../__init__.py#L600-L608) | Неблокирующе дофлашит остаток буфера и закрывает поток | `cfg.enabled and cfg.is_configured` | `rt.pipeline.end_stream(session_id, stream_id, hermes_home_key=home_key, wait=False)` |
| `on_session_end` | hook | [`__init__.py:610-615, 707`](../__init__.py#L610-L615) | Очищает активный `stream_seq` сессии и неблокирующе закрывает все её стримы | Всегда (даже если плагин выключен) | `rt.clear_session_stream(...)` + `rt.pipeline.end_session(..., wait=False)` |
| `pre_llm_call` | hook | [`__init__.py:617-628, 708`](../__init__.py#L617-L628) | Чистый observer (всегда возвращает `None`): определяет язык сообщения пользователя и при необходимости переключает рантайм-язык перевода | `cfg.enabled`, текстовое сообщение определено однозначно | `rt.pipeline.update_settings(target_language=detected)` (транзиентно, без перезаписи `config.yaml`) |
| `set_thinking_language` | tool (`toolset="thinking_to"`) | [`__init__.py:630-647, 710-717`](../__init__.py#L630-L647) | Позволяет модели переключать язык перевода мыслей по запросу пользователя или смене языка | Валидный ISO/BCP-47 код или имя языка | `rt.pipeline.update_settings(target_language=code)` + `ctx.set_config("target_language", code)` |

Дополнительные регистрации в `register(ctx)`:
- `ctx.register_command("thinking-to", handle_command, ..., busy_policy="dispatch")` ([`__init__.py:719-725`](../__init__.py#L719-L725)) — управление и просмотр истории (`/thinking-to status | last [N] [session_id] | on | off | lang <code>`).
- `ctx.on_unload(_on_unload)` ([`__init__.py:727-736`](../__init__.py#L727-L736)) — завершение воркеров с `wait=True`, закрытие пула HTTP-соединений переводчика и owned SQLite-соединений, сброс `_RUNTIME_SLOT`.

> **Важно:** Дельты с любым `kind`, отличным от `"reasoning"`, отбрасываются на первой строке `on_stream_delta`. Если основная модель не генерирует `kind="reasoning"`, плагин ничего не делает и не отправляет запросы к переводчику независимо от режима основной модели.

---

## 2. Определение ключа потока (`StreamKey`) и защита от коллизий

Все `on_stream_*` хуки используют [`_extract_stream_coords`](../__init__.py#L471-L499) совместно с [`_PluginRuntime`](../__init__.py#L424-L465):

```text
home_key   = kwargs["hermes_home_key"]  or get_hermes_home_key() or "default"
session_id = kwargs["session_id"]       or "default"
stream_id  = kwargs["stream_id"]
             or (f"{turn_id}:{iteration}" if turn_id and iteration is not None)
             or turn_id
             or per-session monotonic seq-1, seq-2, ... (выдаётся на on_stream_start
                и переиспользуется в on_stream_delta / on_stream_end до следующего старта)
StreamKey  = (home_key, session_id, stream_id)
```

Если даже при явных `stream_id`/`turn_id` случается коллизия ключа в `ReasoningPipeline.start_stream`, старое состояние закрывается с `flush_remaining=True` (хвост буфера не теряется).

---

## 3. Последовательность: как хук запускает перевод

```mermaid
sequenceDiagram
    participant H as Hermes Core
    participant E as __init__.py (hooks)
    participant P as ReasoningPipeline
    participant C as ReasoningChunker
    participant W as Worker Thread (FIFO, auto-exit)
    participant T as Translator (http.client keep-alive)
    participant S as ThoughtStore (SQLite / live.log)

    H->>E: pre_llm_call(user_message=...)
    E-->>E: _detect_user_language() (observer -> return None)
    opt Язык однозначно сменился
        E->>P: update_settings(target_language=detected)
    end

    H->>E: on_stream_start(session_id, turn_id, iteration)
    E->>P: start_stream(session_id, stream_id, hermes_home_key)
    P-->>P: Создать _StreamState + ReasoningChunker (коллизия -> flush_remaining=True)

    loop Для каждой дельты
        H->>E: on_stream_delta(kind="reasoning", delta=...)
        Note over E: kind != "reasoning" или !is_configured -> return
        E->>P: push_delta(delta, ...)
        P->>C: chunker.push(delta, now_ms)
        alt Готов чанк (>= buffer_min_chars на границе или >= buffer_max_chars)
            C-->>P: [chunk, ...]
            P->>W: _ensure_worker_started() + queue.append(chunk) + notify_all()
        else Буфер непустой и flush_idle_ms > 0
            P->>W: _ensure_worker_started() + notify_all() (ожидание idle-таймаута)
        end
    end

    par Фоновая обработка FIFO
        W-->>W: Снимок _PipelineConfig под _config_lock
        alt Пустой текст или target_language == "en"
            W-->>W: skipped=True (0 мс, без LLM)
        else Нужен перевод
            W->>T: translate(chunk, target_language)
            T-->>W: TranslationResult (HTTP keep-alive / 400 retry / fallback=True)
        end
        W->>S: record_thought(..., skipped=...) + append_live_log(..., hermes_home_key=..., skipped=...)
        Note over W: Когда очередь и буфер пусты -> выход из _worker_loop
    end

    H->>E: on_stream_end(session_id, turn_id, iteration)
    E->>P: end_stream(..., wait=False)
    P->>C: chunker.flush(reset_state=True)
    P->>W: enqueue tail + closed=True + notify_all() (не блокирует Hermes)

    H->>E: on_session_end(session_id)
    E->>P: end_session(..., wait=False)
    P->>W: flush + close всех оставшихся стримов сессии
```

---

## 4. Детальная цепочка запуска перевода

Перевод **не** запускается синхронно внутри `on_stream_start` или `on_stream_delta`. Воркер запускается лениво через `ReasoningPipeline._ensure_worker_started(state)` ([`pipeline.py:227-236`](../thinking_to/pipeline.py#L227-L236)) в одном из четырёх случаев:

1. **Готов чанк в `push_delta`** ([`pipeline.py:396-427`](../thinking_to/pipeline.py#L396-L427)):
   - `ReasoningChunker.push(delta)` использует инкрементальный курсор сканирования и возвращает готовые чанки (на границе абзаца/предложения при `>= buffer_min_chars` или при `>= buffer_max_chars`, избегая разрыва обратных кавычек и предпочитая переносы строк внутри длинных code fences).
   - Чанки добавляются в `state.queue`, воркер стартует через `agent.memory_provider.spawn_context_thread` (или fallback на `threading.Thread` с `contextvars.copy_context()`).
2. **Таймаут простоя (`flush_idle_ms > 0`)**:
   - Если буфер непустой, воркер ждёт `flush_idle_ms` (по умолчанию `700` мс) через `state.cond.wait(timeout=remaining_ms / 1000.0)`.
   - По истечении простоя `_worker_loop` вызывает `state.chunker.flush()`, ставит хвост в очередь, обрабатывает его и **сам завершается**, сбрасывая `worker_started = False` и `worker = None` под `state.cond` (поток не висит бесконечно, даже если `on_stream_end` никогда не придёт).
3. **Завершение потока (`on_stream_end`) или сессии (`on_session_end`)**:
   - `_close_state(..., flush_remaining=True, wait=False)` флашит остаток буфера, ставит его в очередь, выставляет `state.closed = True` и **не блокирует** поток Hermes (ожидание `wait=True` выполняется только в `_on_unload`).
4. **Прямой вызов `flush_idle_streams()` или `evict_expired()`**:
   - `evict_expired()` вызывается в начале `start_stream` и `push_delta`, закрывая потоки старше `ttl_s` (по умолчанию `1800` с) с `flush_remaining=True, wait=False`.

Внутри `_process_chunk` ([`pipeline.py:283-363`](../thinking_to/pipeline.py#L283-L363)):
1. Берётся атомарный снимок `_PipelineConfig(settings, translator)` под `_config_lock`.
2. Если текст пуст или `_is_english_target(cfg.target_language)` — фиксируется `skipped=True` без вызова LLM.
3. Иначе выполняется `translator.translate(chunk, target_language=cfg.target_language)` по HTTP/1.1 keep-alive (при ошибке и `preserve_original_on_error=True` возвращается оригинал с `fallback=True`).
4. Ненулевой `result.text` сохраняется в `ThoughtStore.record_thought(..., skipped=...)` и при `write_live_log=True` дописывается в ротируемый `live.log` (с `hermes_home_key` и флагом `skipped`).
5. При наличии `on_chunk_delivered` вызывается внешний callback.

---

## 5. Необходимые условия в `config.yaml`

Для работы плагина на стоковом Hermes v0.23.6+ требуются две настройки:

```yaml
plugins:
  stream_reasoning_deltas: true
  entries:
    thinking-to:
      enabled: true
      settings:
        translator_url: "https://openrouter.ai/api/v1"
```

- Без `plugins.stream_reasoning_deltas: true` Hermes не генерирует `on_stream_delta` с `kind="reasoning"`.
- Без валидного `translator_url` плагин предупреждает в логах и в `/thinking-to status`, и не выполняет запросы на перевод.
