"""Fast script-based language detection for skipping already-translated reasoning."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEFAULT_SKIP_RATIO: float = 0.35
DEFAULT_MIN_LETTERS: int = 12

# Map normalized primary language codes (and common names) to script families.
_LANGUAGE_TO_SCRIPT: dict[str, str] = {
    # Cyrillic
    "ru": "cyrillic",
    "russian": "cyrillic",
    "uk": "cyrillic",
    "ukrainian": "cyrillic",
    "bg": "cyrillic",
    "bulgarian": "cyrillic",
    "be": "cyrillic",
    "belarusian": "cyrillic",
    "mk": "cyrillic",
    "macedonian": "cyrillic",
    "sr": "cyrillic",
    "serbian": "cyrillic",
    "kk": "cyrillic",
    "kazakh": "cyrillic",
    "ky": "cyrillic",
    "kyrgyz": "cyrillic",
    "mn": "cyrillic",
    "mongolian": "cyrillic",
    "tg": "cyrillic",
    "tajik": "cyrillic",
    # Latin
    "en": "latin",
    "english": "latin",
    "de": "latin",
    "german": "latin",
    "fr": "latin",
    "french": "latin",
    "es": "latin",
    "spanish": "latin",
    "it": "latin",
    "italian": "latin",
    "pt": "latin",
    "portuguese": "latin",
    "nl": "latin",
    "dutch": "latin",
    "pl": "latin",
    "polish": "latin",
    "cs": "latin",
    "czech": "latin",
    "sk": "latin",
    "slovak": "latin",
    "ro": "latin",
    "romanian": "latin",
    "hu": "latin",
    "hungarian": "latin",
    "sv": "latin",
    "swedish": "latin",
    "da": "latin",
    "danish": "latin",
    "no": "latin",
    "nb": "latin",
    "nn": "latin",
    "norwegian": "latin",
    "fi": "latin",
    "finnish": "latin",
    "tr": "latin",
    "turkish": "latin",
    "vi": "latin",
    "vietnamese": "latin",
    "id": "latin",
    "indonesian": "latin",
    "ms": "latin",
    "malay": "latin",
    "ca": "latin",
    "catalan": "latin",
    "hr": "latin",
    "croatian": "latin",
    "sl": "latin",
    "slovenian": "latin",
    "et": "latin",
    "estonian": "latin",
    "lv": "latin",
    "latvian": "latin",
    "lt": "latin",
    "lithuanian": "latin",
    "sq": "latin",
    "albanian": "latin",
    "af": "latin",
    "is": "latin",
    "ga": "latin",
    "cy": "latin",
    "eu": "latin",
    "gl": "latin",
    # CJK / East Asian
    "zh": "cjk",
    "chinese": "cjk",
    "yue": "cjk",
    "ja": "japanese",
    "japanese": "japanese",
    "ko": "hangul",
    "korean": "hangul",
    # Semitic / RTL
    "ar": "arabic",
    "arabic": "arabic",
    "fa": "arabic",
    "persian": "arabic",
    "ur": "arabic",
    "urdu": "arabic",
    "ps": "arabic",
    "ckb": "arabic",
    "he": "hebrew",
    "iw": "hebrew",
    "hebrew": "hebrew",
    "yi": "hebrew",
    # Other scripts
    "el": "greek",
    "greek": "greek",
    "hi": "devanagari",
    "hindi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "sa": "devanagari",
    "th": "thai",
    "thai": "thai",
    "ka": "georgian",
    "georgian": "georgian",
    "hy": "armenian",
    "armenian": "armenian",
}

# Closed fenced code blocks (```...``` or ~~~...~~~), then unclosed trailing fence.
_CLOSED_FENCE_RE = re.compile(
    r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]{0,3}\1[ \t]*$"
)
_INLINE_FENCE_RE = re.compile(r"(`{3,}|~{3,})[\s\S]*?\1")
_UNCLOSED_FENCE_RE = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*(?:\n[\s\S]*)?$")

# Inline code spans (`...` or ``...``) within a paragraph (no blank lines).
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!(?<!`)\1(?!`))(?!\n\s*\n).)+?\1", re.DOTALL)

# URLs (http/https/ftp/ws/file/mailto).
_URL_RE = re.compile(
    r"(?:https?|ftps?|wss?|file)://[^\s<>\"'`\)\]]+|mailto:[^\s<>\"'`\)\]]+",
    re.IGNORECASE,
)

# Windows drive paths (C:\... or C:/...), UNC paths (\\server\share\...), and relative .\ / ..\ paths.
_WIN_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"'=:,]))"
    r"(?:"
    r"[A-Za-z]:[\\/][^\s\"'<>|*?`\]\)]*"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"'<>|*?`\]\)]*"
    r"|\.\.?\\[^\s\"'<>|*?`\]\)]*"
    r")"
)

# POSIX paths (/..., ~/..., ./..., ../...) preceded by start or whitespace/delimiter.
_POSIX_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"'=:,]))"
    r"(?:"
    r"(?:/[A-Za-z0-9._~+-]+)+/?"
    r"|~/(?:[A-Za-z0-9._~+-]+/?)*"
    r"|\.\.?/(?:[A-Za-z0-9._~+-]+/?)*"
    r")"
)

_WHITESPACE_COLLAPSE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True, slots=True)
class LangDetectResult:
    """Result of script-based target language detection."""

    already_target: bool
    target_language: str
    script: str
    ratio: float
    target_letters: int
    total_letters: int
    reason: str


def resolve_target_script(target_language: str) -> str:
    """Resolve a target language code (e.g. ``ru``, ``en-US``, ``zh-CN``) to a script name."""
    normalized = (target_language or "").strip().lower().replace("_", "-")
    if not normalized:
        return "unknown"
    if normalized in _LANGUAGE_TO_SCRIPT:
        return _LANGUAGE_TO_SCRIPT[normalized]
    primary = normalized.split("-", 1)[0]
    return _LANGUAGE_TO_SCRIPT.get(primary, "unknown")


def strip_non_prose(text: str) -> str:
    """Strip fenced code blocks, inline code, URLs, and Windows/POSIX paths from ``text``."""
    if not text:
        return ""
    cleaned = _CLOSED_FENCE_RE.sub(" ", text)
    cleaned = _INLINE_FENCE_RE.sub(" ", cleaned)
    cleaned = _UNCLOSED_FENCE_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WIN_PATH_RE.sub(" ", cleaned)
    cleaned = _POSIX_PATH_RE.sub(" ", cleaned)
    return _WHITESPACE_COLLAPSE_RE.sub(" ", cleaned).strip()


def _is_cjk_ideograph(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2CEAF
    )


def _char_in_script(ch: str, script: str) -> bool:
    cp = ord(ch)
    if script == "cyrillic":
        return (
            0x0400 <= cp <= 0x052F
            or 0x1C80 <= cp <= 0x1C8F
            or 0x2DE0 <= cp <= 0x2DFF
            or 0xA640 <= cp <= 0xA69F
        )
    if script == "latin":
        return (
            0x0041 <= cp <= 0x005A
            or 0x0061 <= cp <= 0x007A
            or 0x00C0 <= cp <= 0x00D6
            or 0x00D8 <= cp <= 0x00F6
            or 0x00F8 <= cp <= 0x024F
            or 0x1E00 <= cp <= 0x1EFF
            or 0x2C60 <= cp <= 0x2C7F
            or 0xA720 <= cp <= 0xA7FF
        )
    if script == "cjk":
        return _is_cjk_ideograph(cp)
    if script == "japanese":
        return (
            0x3040 <= cp <= 0x309F  # Hiragana
            or 0x30A0 <= cp <= 0x30FF  # Katakana
            or 0x31F0 <= cp <= 0x31FF  # Katakana Phonetic Extensions
            or 0xFF66 <= cp <= 0xFF9F  # Halfwidth Katakana
            or _is_cjk_ideograph(cp)
        )
    if script == "hangul":
        return (
            0xAC00 <= cp <= 0xD7AF
            or 0x1100 <= cp <= 0x11FF
            or 0x3130 <= cp <= 0x318F
            or 0xA960 <= cp <= 0xA97F
            or 0xD7B0 <= cp <= 0xD7FF
        )
    if script == "arabic":
        return (
            0x0600 <= cp <= 0x06FF
            or 0x0750 <= cp <= 0x077F
            or 0x08A0 <= cp <= 0x08FF
            or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF
        )
    if script == "hebrew":
        return 0x0590 <= cp <= 0x05FF or 0xFB1D <= cp <= 0xFB4F
    if script == "greek":
        return 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF
    if script == "devanagari":
        return 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF
    if script == "thai":
        return 0x0E00 <= cp <= 0x0E7F
    if script == "georgian":
        return (
            0x10A0 <= cp <= 0x10FF
            or 0x2D00 <= cp <= 0x2D2F
            or 0x1C90 <= cp <= 0x1CBF
        )
    if script == "armenian":
        return 0x0530 <= cp <= 0x058F or 0xFB13 <= cp <= 0xFB17
    return False


def detect_target_language(
    text: str,
    target_language: str = "ru",
    skip_if_target_script_ratio: float = DEFAULT_SKIP_RATIO,
    min_letters: int = DEFAULT_MIN_LETTERS,
) -> LangDetectResult:
    """Determine whether ``text`` is already in ``target_language`` (or too short to translate)."""
    script = resolve_target_script(target_language)
    prose = strip_non_prose(text)

    total_letters = 0
    target_letters = 0
    for ch in prose:
        if ch.isalpha():
            total_letters += 1
            if script != "unknown" and _char_in_script(ch, script):
                target_letters += 1

    ratio = (target_letters / total_letters) if total_letters > 0 else 0.0

    if total_letters < min_letters:
        return LangDetectResult(
            already_target=True,
            target_language=target_language,
            script=script,
            ratio=ratio,
            target_letters=target_letters,
            total_letters=total_letters,
            reason="below_min_letters",
        )

    if script == "unknown":
        return LangDetectResult(
            already_target=False,
            target_language=target_language,
            script=script,
            ratio=0.0,
            target_letters=0,
            total_letters=total_letters,
            reason="unsupported_script",
        )

    if ratio >= skip_if_target_script_ratio:
        return LangDetectResult(
            already_target=True,
            target_language=target_language,
            script=script,
            ratio=ratio,
            target_letters=target_letters,
            total_letters=total_letters,
            reason="target_script_ratio",
        )

    return LangDetectResult(
        already_target=False,
        target_language=target_language,
        script=script,
        ratio=ratio,
        target_letters=target_letters,
        total_letters=total_letters,
        reason="needs_translation",
    )


def is_already_target_language(
    text: str,
    target_language: str = "ru",
    skip_if_target_script_ratio: float = DEFAULT_SKIP_RATIO,
    min_letters: int = DEFAULT_MIN_LETTERS,
) -> bool:
    """Return ``True`` when ``text`` should bypass the translator."""
    return detect_target_language(
        text,
        target_language=target_language,
        skip_if_target_script_ratio=skip_if_target_script_ratio,
        min_letters=min_letters,
    ).already_target


__all__ = [
    "DEFAULT_MIN_LETTERS",
    "DEFAULT_SKIP_RATIO",
    "LangDetectResult",
    "detect_target_language",
    "is_already_target_language",
    "resolve_target_script",
    "strip_non_prose",
]
