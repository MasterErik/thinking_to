"""Hermes Agent plugin entry point for ``thinking-to``.

Translates LLM internal reasoning streams into a configured target language
using only the Hermes Public Plugin API (compatible with both ``in_process``
and ``host`` plugin isolation).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_PLUGIN_ROOT = str(Path(__file__).resolve().parent)
if _PLUGIN_ROOT not in sys.path:
    sys.path.insert(0, _PLUGIN_ROOT)

from thinking_to.pipeline import ReasoningPipeline, StreamKey
from thinking_to.settings import (
    get_hermes_home_key,
    load_settings,
    validate_language_code,
)

logger = logging.getLogger("thinking_to")

try:
    from plugins.plugin_utils import SingletonSlot
except ImportError:  # pragma: no cover - fallback for standalone unit tests

    class SingletonSlot:  # type: ignore[no-redef]
        """Minimal thread-safe lazy singleton fallback when Hermes SDK is absent."""

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self._value: Any = None
            self._set = False

        def get(self, factory: Any) -> Any:
            if self._set:
                return self._value
            with self._lock:
                if self._set:
                    return self._value
                val = factory()
                self._value = val
                self._set = True
                return val

        def peek(self) -> Any:
            return self._value if self._set else None

        def reset(self) -> None:
            with self._lock:
                self._value = None
                self._set = False


_BACKTICK = chr(96)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s,;()\"']+")
_POSIX_PATH_RE = re.compile(r"(?:^|\s)/[^\s,;()\"']+")

_LANGUAGE_ALIASES: dict[str, str] = {
    "russian": "ru",
    "русский": "ru",
    "english": "en",
    "английский": "en",
    "ukrainian": "uk",
    "українська": "uk",
    "украинский": "uk",
    "belarusian": "be",
    "беларуская": "be",
    "белорусский": "be",
    "bulgarian": "bg",
    "български": "bg",
    "serbian": "sr",
    "српски": "sr",
    "german": "de",
    "deutsch": "de",
    "немецкий": "de",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "французский": "fr",
    "spanish": "es",
    "español": "es",
    "espanol": "es",
    "испанский": "es",
    "italian": "it",
    "italiano": "it",
    "итальянский": "it",
    "portuguese": "pt",
    "português": "pt",
    "portugues": "pt",
    "португальский": "pt",
    "polish": "pl",
    "polski": "pl",
    "польский": "pl",
    "dutch": "nl",
    "nederlands": "nl",
    "swedish": "sv",
    "svenska": "sv",
    "czech": "cs",
    "čeština": "cs",
    "cestina": "cs",
    "finnish": "fi",
    "suomi": "fi",
    "norwegian": "no",
    "norsk": "no",
    "danish": "da",
    "dansk": "da",
    "greek": "el",
    "ελληνικά": "el",
    "turkish": "tr",
    "türkçe": "tr",
    "turkce": "tr",
    "romanian": "ro",
    "română": "ro",
    "hungarian": "hu",
    "magyar": "hu",
    "catalan": "ca",
    "català": "ca",
    "chinese": "zh",
    "中文": "zh",
    "汉语": "zh",
    "китайский": "zh",
    "japanese": "ja",
    "日本語": "ja",
    "японский": "ja",
    "korean": "ko",
    "한국어": "ko",
    "корейский": "ko",
    "arabic": "ar",
    "العربية": "ar",
    "арабский": "ar",
    "hebrew": "he",
    "עברית": "he",
    "иврит": "he",
    "hindi": "hi",
    "हिन्दी": "hi",
    "vietnamese": "vi",
    "thai": "th",
    "indonesian": "id",
}

_UK_CHARS = frozenset("іїєґ")
_RU_CHARS = frozenset("ыэёъ")
_UK_STOPWORDS = frozenset({
    "що", "це", "який", "яка", "які", "будь", "ласка", "також", "або", "чи",
    "якщо", "можна", "потрібно", "зроби", "зробити", "перевір", "дякую",
    "привіт", "поясни", "чому", "цей", "ця", "для", "про", "але", "від",
    "під", "після", "працює", "змінити", "скажи", "допоможи",
})
_RU_STOPWORDS = frozenset({
    "что", "это", "этот", "эта", "эти", "как", "для", "пожалуйста", "нужно",
    "надо", "можно", "сделай", "проверь", "привет", "спасибо", "или", "если",
    "только", "почему", "объясни", "работает", "помоги", "между", "после",
    "перед", "здесь", "там", "когда", "где", "уже", "еще", "тоже", "давай",
    "файл", "код", "ошибка", "исправь",
})

_LATIN_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset({
        "the", "and", "for", "that", "this", "with", "from", "have", "what",
        "when", "where", "which", "how", "why", "please", "explain", "check",
        "between", "these", "those", "does", "will", "would", "could", "should",
        "about", "into", "is", "are", "was", "were", "can", "you", "your",
        "help", "make", "need", "show", "tell", "there", "their", "not", "but",
    }),
    "de": frozenset({
        "der", "die", "das", "und", "ist", "ein", "eine", "einen", "einem",
        "einer", "ich", "mir", "mich", "wie", "was", "warum", "bitte", "nicht",
        "mit", "von", "für", "auf", "bei", "nach", "über", "dieser", "diese",
        "dieses", "kann", "kannst", "erkläre", "zeige", "prüfe", "wenn", "oder",
        "aber", "auch", "sind", "werden", "wird", "haben", "hilf", "funktioniert",
    }),
    "fr": frozenset({
        "le", "la", "les", "des", "une", "est", "sont", "que", "qui", "pour",
        "dans", "sur", "avec", "sans", "pas", "plus", "comment", "pourquoi",
        "cette", "cet", "ces", "mon", "ton", "son", "nous", "vous", "mais",
        "donc", "explique", "expliquez", "moi", "merci", "bonjour", "aider",
        "peux", "pouvez", "fichier", "fonction", "fonctionne", "entre", "fait",
    }),
    "es": frozenset({
        "el", "la", "los", "las", "un", "una", "es", "son", "que", "por",
        "para", "con", "sin", "como", "cómo", "porque", "este", "esta", "estos",
        "estas", "favor", "hola", "gracias", "puedes", "explica", "revisa",
        "ayuda", "pero", "más", "también", "entre", "sobre", "desde", "hacer",
        "archivo", "función", "funciona", "en", "del", "al", "qué", "cuál",
    }),
    "it": frozenset({
        "il", "lo", "la", "gli", "le", "un", "una", "che", "per", "con",
        "come", "perché", "questo", "questa", "questi", "sono", "del", "della",
        "degli", "delle", "non", "più", "anche", "grazie", "ciao", "spiega",
        "controlla", "puoi", "favore", "tra", "sul", "sulla", "nel", "nella",
    }),
    "pt": frozenset({
        "o", "a", "os", "as", "um", "uma", "que", "para", "com", "sem",
        "como", "porque", "este", "esta", "esse", "essa", "isso", "não", "mais",
        "também", "entre", "sobre", "por", "favor", "obrigado", "olá", "pode",
        "explica", "verifique", "ajuda", "dos", "das", "nos", "nas", "pela",
    }),
    "pl": frozenset({
        "i", "oraz", "nie", "jest", "są", "że", "jak", "dlaczego", "dla",
        "proszę", "możesz", "wyjaśnij", "sprawdź", "pomóż", "ten", "ta", "to",
        "tego", "tym", "z", "na", "w", "do", "od", "po", "czy", "ale", "lub",
        "bardzo", "dziękuję", "cześć", "plik", "funkcja", "działa",
    }),
    "nl": frozenset({
        "de", "het", "een", "van", "en", "is", "zijn", "dat", "dit", "deze",
        "voor", "met", "niet", "maar", "ook", "hoe", "waarom", "wat", "als",
        "kun", "kunt", "leg", "uit", "controleer", "alsjeblieft", "bedankt",
        "naar", "over", "onder", "tussen", "bestand", "functie", "werkt",
    }),
}

_LATIN_DIACRITICS: dict[str, frozenset[str]] = {
    "de": frozenset("äöüß"),
    "fr": frozenset("éèêëàâçîïôùûœ"),
    "es": frozenset("ñ¿¡"),
    "pl": frozenset("łąęćńśźż"),
    "pt": frozenset("ãõç"),
}

_SET_LANGUAGE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "set_thinking_language",
    "description": (
        "Set the target language for translating the model's internal reasoning "
        "stream (e.g. 'ru', 'en', 'uk', 'de', 'fr', 'es', 'zh', 'ja', 'ko'). "
        "Accepts ISO/BCP-47 language codes or common language names."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "description": (
                    "Target language code (e.g. 'ru', 'en', 'uk', 'de', 'pt-BR') "
                    "or language name (e.g. 'Russian', 'English', 'Deutsch')."
                ),
            },
        },
        "required": ["language"],
    },
}


def _primary_lang(code: str) -> str:
    return (code or "").strip().lower().replace("_", "-").split("-", 1)[0]


def _normalize_language_input(raw: Any) -> tuple[Optional[str], Optional[str]]:
    """Normalize a language code or common name; return ``(code, error)``."""
    text = str(raw or "").strip()
    if not text:
        return None, "language must not be empty."
    low = text.lower()
    if low in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[low], None
    normalized = low.replace("_", "-")
    err = validate_language_code(normalized)
    if err is not None:
        return None, err
    return normalized, None


def _strip_code_spans(text: str) -> str:
    """Remove triple-quoted and inline code spans without regex backtick literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_fence = False
    in_inline = False

    while i < n:
        ch = text[i]
        if ch == _BACKTICK:
            if not in_inline and text[i : i + 3] == _BACKTICK * 3:
                in_fence = not in_fence
                out.append(" ")
                i += 3
                continue
            if not in_fence:
                in_inline = not in_inline
                out.append(" ")
                i += 1
                continue
        if not in_fence and not in_inline:
            out.append(ch)
        i += 1
    return "".join(out)


def _extract_user_text(user_message: Any) -> str:
    """Extract plain text from a string or multimodal content-part list."""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        parts: list[str] = []
        for item in user_message:
            if isinstance(item, dict) and item.get("type") == "text":
                val = item.get("text")
                if isinstance(val, str) and val:
                    parts.append(val)
            elif isinstance(item, str) and item:
                parts.append(item)
        return "\n".join(parts)
    return ""


def _extract_alpha_words(text: str) -> list[str]:
    words: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalpha():
            buf.append(ch.lower())
        elif buf:
            words.append("".join(buf))
            buf.clear()
    if buf:
        words.append("".join(buf))
    return words


def _detect_user_language(text: str) -> Optional[str]:
    """Lightweight stdlib language detector for incoming user messages.

    Returns a normalized ISO 639-1 code when confident, or ``None`` for short,
    code-only, URL-only, numeric, or ambiguous messages.
    """
    if not text or not text.strip():
        return None

    cleaned = _strip_code_spans(text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _POSIX_PATH_RE.sub(" ", cleaned)

    kana_count = 0
    hangul_count = 0
    cjk_count = 0
    arabic_count = 0
    hebrew_count = 0
    cyrillic_count = 0
    latin_count = 0

    for ch in cleaned:
        cp = ord(ch)
        if 0x3040 <= cp <= 0x30FF:
            kana_count += 1
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            hangul_count += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            cjk_count += 1
        elif 0x0600 <= cp <= 0x06FF:
            arabic_count += 1
        elif 0x0590 <= cp <= 0x05FF:
            hebrew_count += 1
        elif 0x0400 <= cp <= 0x04FF:
            cyrillic_count += 1
        elif ch.isalpha() and cp < 0x0250:
            latin_count += 1

    # CJK / East Asian scripts (no spaces needed)
    if kana_count >= 2 and kana_count + cjk_count >= 3:
        return "ja"
    if hangul_count >= 2:
        return "ko"
    if cjk_count >= 2 and cjk_count >= latin_count:
        return "zh"

    if arabic_count >= 4 and arabic_count >= latin_count:
        return "ar"
    if hebrew_count >= 4 and hebrew_count >= latin_count:
        return "he"

    words = _extract_alpha_words(cleaned)

    # Cyrillic: distinguish Ukrainian vs Russian
    if cyrillic_count >= 4 and cyrillic_count >= latin_count:
        low_chars = {ch.lower() for ch in cleaned}
        uk_score = sum(2 for ch in low_chars if ch in _UK_CHARS)
        ru_score = sum(2 for ch in low_chars if ch in _RU_CHARS)
        uk_score += sum(1 for w in words if w in _UK_STOPWORDS)
        ru_score += sum(1 for w in words if w in _RU_STOPWORDS)

        if uk_score > ru_score and uk_score >= 2:
            return "uk"
        if ru_score > uk_score and ru_score >= 1:
            return "ru"
        if cyrillic_count >= 6:
            return "ru"
        return None

    # Latin script: require enough text and clear stopword/diacritic advantage
    latin_words = [w for w in words if all(ord(c) < 0x0250 for c in w)]
    if len(latin_words) < 2 or latin_count < 10:
        return None

    low_text = cleaned.lower()
    scores: dict[str, int] = {}
    for lang, stopwords in _LATIN_STOPWORDS.items():
        score = sum(1 for w in latin_words if w in stopwords)
        diacritics = _LATIN_DIACRITICS.get(lang)
        if diacritics and any(ch in diacritics for ch in low_text):
            score += 1
        scores[lang] = score

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lang, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0

    if best_score < 2 or best_score <= runner_up:
        return None
    return best_lang


class _PluginRuntime:
    """Holds the active translation pipeline and per-session stream sequence counters."""

    def __init__(self, pipeline: ReasoningPipeline) -> None:
        self.pipeline = pipeline
        self._stream_lock = threading.Lock()
        self._stream_seq: dict[tuple[str, str], int] = {}
        self._active_stream_id: dict[tuple[str, str], str] = {}

    def next_stream_id(self, home_key: str, session_id: str) -> str:
        session_key = (home_key, session_id)
        with self._stream_lock:
            seq = self._stream_seq.get(session_key, 0) + 1
            self._stream_seq[session_key] = seq
            stream_id = f"seq-{seq}"
            self._active_stream_id[session_key] = stream_id
            return stream_id

    def get_or_alloc_stream_id(
        self,
        home_key: str,
        session_id: str,
        *,
        clear_active: bool = False,
    ) -> str:
        session_key = (home_key, session_id)
        with self._stream_lock:
            stream_id = self._active_stream_id.get(session_key)
            if stream_id is None:
                seq = self._stream_seq.get(session_key, 0) + 1
                self._stream_seq[session_key] = seq
                stream_id = f"seq-{seq}"
                if not clear_active:
                    self._active_stream_id[session_key] = stream_id
            elif clear_active:
                self._active_stream_id.pop(session_key, None)
            return stream_id

    def clear_session_stream(self, home_key: str, session_id: str) -> None:
        session_key = (home_key, session_id)
        with self._stream_lock:
            self._active_stream_id.pop(session_key, None)


_RUNTIME_SLOT: SingletonSlot[_PluginRuntime] = SingletonSlot()


def _extract_stream_coords(
    kwargs: dict[str, Any],
    runtime: Optional[_PluginRuntime] = None,
    *,
    start_new: bool = False,
    end_stream: bool = False,
) -> StreamKey:
    home_key = str(kwargs.get("hermes_home_key") or get_hermes_home_key() or "default")
    session_id = str(kwargs.get("session_id") or "default")
    if kwargs.get("stream_id"):
        stream_id = str(kwargs["stream_id"])
    elif kwargs.get("turn_id"):
        turn_id = str(kwargs["turn_id"])
        if "iteration" in kwargs and kwargs["iteration"] is not None:
            stream_id = f"{turn_id}:{kwargs['iteration']}"
        else:
            stream_id = turn_id
    elif runtime is not None:
        if start_new:
            stream_id = runtime.next_stream_id(home_key, session_id)
        else:
            stream_id = runtime.get_or_alloc_stream_id(
                home_key,
                session_id,
                clear_active=end_stream,
            )
    else:
        stream_id = "default"
    return (home_key, session_id, stream_id)


def _format_status(runtime: _PluginRuntime) -> str:
    s = runtime.pipeline.settings
    stats = runtime.pipeline.get_stats()
    state_label = "on" if s.enabled else "off"
    url_display = s.translator_url if s.translator_url else "<missing>"
    lines = [
        f"thinking-to: {state_label} | mode={s.mode} | target_language={s.target_language} "
        f"| translator_model={s.translator_model} | translator_url={url_display}",
        f"stats: translated={stats['translated_chunks']} skipped={stats['skipped_chunks']} "
        f"fallback={stats['fallback_chunks']} errors={stats['error_count']} "
        f"avg_latency_ms={stats['avg_latency_ms']} active_streams={stats['active_streams']}",
    ]
    if not s.is_configured:
        lines.append(f"warning: {s.missing_config_message()}")
    return "\n".join(lines)


def _format_last(
    runtime: _PluginRuntime,
    limit: int,
    session_id: Optional[str] = None,
) -> str:
    records = runtime.pipeline.store.get_last(limit=limit, session_id=session_id)
    if not records:
        if session_id:
            return (
                f"thinking-to: no translated reasoning entries recorded yet "
                f"for session '{session_id}'."
            )
        return "thinking-to: no translated reasoning entries recorded yet."

    header = f"thinking-to: last {len(records)} translated reasoning entries"
    if session_id:
        header += f" (session={session_id})"
    lines = [f"{header}:"]
    for idx, rec in enumerate(records, start=1):
        ts = datetime.fromtimestamp(rec.created_at, tz=timezone.utc).strftime("%H:%M:%SZ")
        flags = ""
        if rec.fallback:
            flags += " [fallback]"
        if getattr(rec, "skipped", False):
            flags += " [skipped]"
        sess = rec.session_id or "default"
        lines.append(
            f"{idx}. [{ts} session={sess} lang={rec.target_language}{flags}] "
            f"{rec.translated_text}"
        )
    return "\n".join(lines)


def _safe_set_config(ctx: Any, key: str, value: Any) -> None:
    if hasattr(ctx, "set_config"):
        try:
            ctx.set_config(key, value)
        except Exception:
            pass


def register(ctx: Any) -> None:
    """Register ``thinking-to`` hooks, tool, slash command, and unload lifecycle."""
    settings = load_settings(ctx)
    if not settings.is_configured:
        logger.warning("%s", settings.missing_config_message())

    def _get_runtime() -> _PluginRuntime:
        return _RUNTIME_SLOT.get(lambda: _PluginRuntime(ReasoningPipeline(settings)))

    runtime = _get_runtime()
    runtime.pipeline.update_settings(settings)

    def on_stream_start(**kwargs: Any) -> None:
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured:
            return
        home_key, session_id, stream_id = _extract_stream_coords(
            kwargs, rt, start_new=True
        )
        rt.pipeline.start_stream(session_id, stream_id, hermes_home_key=home_key)

    def on_stream_delta(**kwargs: Any) -> None:
        if kwargs.get("kind") != "reasoning":
            return
        delta = kwargs.get("delta")
        if not isinstance(delta, str) or not delta:
            return
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured:
            return
        home_key, session_id, stream_id = _extract_stream_coords(kwargs, rt)
        rt.pipeline.push_delta(
            delta,
            session_id=session_id,
            stream_id=stream_id,
            hermes_home_key=home_key,
        )

    def on_stream_end(**kwargs: Any) -> None:
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled or not cfg.is_configured:
            return
        home_key, session_id, stream_id = _extract_stream_coords(
            kwargs, rt, end_stream=True
        )
        rt.pipeline.end_stream(session_id, stream_id, hermes_home_key=home_key, wait=False)

    def on_session_end(**kwargs: Any) -> None:
        rt = _get_runtime()
        home_key = str(kwargs.get("hermes_home_key") or get_hermes_home_key() or "default")
        session_id = str(kwargs.get("session_id") or "default")
        rt.clear_session_stream(home_key, session_id)
        rt.pipeline.end_session(session_id, hermes_home_key=home_key, wait=False)

    def on_pre_llm_call(**kwargs: Any) -> None:
        rt = _get_runtime()
        cfg = rt.pipeline.settings
        if not cfg.enabled:
            return None
        user_text = _extract_user_text(kwargs.get("user_message"))
        if not user_text:
            return None
        detected = _detect_user_language(user_text)
        if detected is not None and _primary_lang(detected) != _primary_lang(cfg.target_language):
            rt.pipeline.update_settings(target_language=detected)
        return None

    def set_thinking_language_tool(args: dict[str, Any], **_kwargs: Any) -> str:
        raw_lang = args.get("language") if isinstance(args, dict) else None
        code, err = _normalize_language_input(raw_lang)
        if err is not None or code is None:
            return json.dumps(
                {"ok": False, "error": err or "Invalid language."},
                ensure_ascii=False,
            )
        rt = _get_runtime()
        rt.pipeline.update_settings(target_language=code)
        _safe_set_config(ctx, "target_language", code)
        return json.dumps(
            {
                "ok": True,
                "target_language": code,
                "message": f"thinking-to target language set to '{code}'.",
            },
            ensure_ascii=False,
        )

    def handle_command(raw_args: str = "", **_kwargs: Any) -> str:
        rt = _get_runtime()
        tokens = (raw_args or "").strip().split()
        if not tokens or tokens[0].lower() == "status":
            return _format_status(rt)

        sub = tokens[0].lower()
        if sub == "last":
            limit = 5
            session_filter: Optional[str] = None
            if len(tokens) > 1:
                try:
                    limit = int(tokens[1])
                except ValueError:
                    return (
                        "Usage: /thinking-to last [N] [session_id] "
                        "(N must be a positive integer)"
                    )
                if limit <= 0:
                    return (
                        "Usage: /thinking-to last [N] [session_id] "
                        "(N must be a positive integer)"
                    )
            if len(tokens) > 2:
                session_filter = tokens[2]
            return _format_last(rt, limit, session_id=session_filter)

        if sub in ("on", "off"):
            enabled = sub == "on"
            rt.pipeline.update_settings(enabled=enabled)
            _safe_set_config(ctx, "enabled", enabled)
            s = rt.pipeline.settings
            msg = (
                f"thinking-to: {'enabled' if enabled else 'disabled'} "
                f"(target_language={s.target_language}, mode={s.mode})."
            )
            if enabled and not s.is_configured:
                msg += f"\nwarning: {s.missing_config_message()}"
            return msg

        if sub == "lang":
            if len(tokens) < 2 or not tokens[1].strip():
                return "Usage: /thinking-to lang <code>"
            code, err = _normalize_language_input(tokens[1])
            if err is not None or code is None:
                return f"thinking-to: invalid language - {err}"
            rt.pipeline.update_settings(target_language=code)
            _safe_set_config(ctx, "target_language", code)
            return f"thinking-to: target_language set to '{code}'."

        return (
            "Usage: /thinking-to <status | last [N] [session_id] | on | off | lang <code>>"
        )

    ctx.register_hook("on_stream_start", on_stream_start)
    ctx.register_hook("on_stream_delta", on_stream_delta)
    ctx.register_hook("on_stream_end", on_stream_end)
    ctx.register_hook("on_session_end", on_session_end)
    ctx.register_hook("pre_llm_call", on_pre_llm_call)

    if hasattr(ctx, "register_tool"):
        ctx.register_tool(
            name="set_thinking_language",
            toolset="thinking_to",
            schema=_SET_LANGUAGE_TOOL_SCHEMA,
            handler=set_thinking_language_tool,
            description=_SET_LANGUAGE_TOOL_SCHEMA["description"],
        )

    ctx.register_command(
        "thinking-to",
        handle_command,
        description="Inspect or control real-time reasoning translation.",
        args_hint="status | last [N] [session_id] | on | off | lang <code>",
        busy_policy="dispatch",
    )

    def _on_unload() -> None:
        rt = _RUNTIME_SLOT.peek()
        if rt is not None:
            try:
                rt.pipeline.shutdown(wait=True)
            finally:
                _RUNTIME_SLOT.reset()

    if hasattr(ctx, "on_unload"):
        ctx.on_unload(_on_unload)


__all__ = ["register"]
