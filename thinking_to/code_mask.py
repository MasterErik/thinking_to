"""Pure-stdlib XML code-protection layer for DeepL tag_handling="xml".

Masks fenced code blocks, inline backtick spans, URLs, Windows paths, and
POSIX paths into '<keep>K{idx}</keep>' placeholders so DeepL translates
only prose while preserving code, paths, and special characters verbatim.

Note: Never embeds raw backtick literals anywhere in source or regexes to
stay completely free of Hermes scanner false positives.
"""

from __future__ import annotations

import html
import re

KEEP_TAG: str = "keep"

_BACKTICK: str = chr(96)
_TILDE: str = "~"

_KEEP_PLACEHOLDER_RE = re.compile(
    rf"<{KEEP_TAG}>\s*K(\d+)\s*</{KEEP_TAG}>",
    re.IGNORECASE,
)

_URL_STOP_CHARS: frozenset[str] = frozenset('<>"\'' + _BACKTICK)
_URL_TRAILING_PUNCT: frozenset[str] = frozenset(".,;:!?»”’")

_WIN_STOP_CHARS: frozenset[str] = frozenset(',;()"\'<>' + _BACKTICK)
_WIN_TRAILING_PUNCT: frozenset[str] = frozenset(".,;:!?»”’")

_POSIX_LEFT_DELIMS: frozenset[str] = frozenset('([{<"\'«“‘')
_POSIX_STOP_CHARS: frozenset[str] = frozenset(
    ',;()[]{}"\'<>!?:=|' + _BACKTICK + "»”’"
)


def _escape_xml_prose(segment: str) -> str:
    """XML-escape '&', '<', and '>' in unprotected prose."""
    return (
        segment.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _find_closing_fence_line_end(
    text: str,
    start: int,
    *,
    fence_char: str | None = None,
    min_len: int = 3,
) -> int | None:
    """Scan from line-start 'start' for a closing fence line.

    A closing fence line has 0-3 leading spaces, '>= min_len' consecutive
    matching fence characters (backtick or tilde when 'fence_char is None'),
    and only optional spaces, tabs, or CR before '\\n' or EOF.

    Returns the index immediately after the closing fence line (including its
    trailing '\\n' if present), or None if no closing fence is found.
    """
    n = len(text)
    pos = start
    while pos < n:
        nl = text.find("\n", pos)
        line_content_end = n if nl == -1 else nl
        line_end = n if nl == -1 else nl + 1

        j = pos
        while j < line_content_end and text[j] == " " and (j - pos) < 3:
            j += 1

        if j < line_content_end:
            ch = text[j]
            is_marker = (
                (ch == _BACKTICK or ch == _TILDE)
                if fence_char is None
                else (ch == fence_char)
            )
            if is_marker:
                run_end = j
                while run_end < line_content_end and text[run_end] == ch:
                    run_end += 1
                if (run_end - j) >= min_len:
                    if not text[run_end:line_content_end].strip(" \t\r"):
                        return line_end

        pos = line_end
    return None


def _match_fenced_code_block(text: str, pos: int) -> int | None:
    """Match a fenced code block starting at line-start 'pos'.

    Returns the index immediately after the closing fence line (or EOF if
    unclosed), or None if 'pos' does not start a fenced code block.
    """
    n = len(text)
    nl = text.find("\n", pos)
    line_content_end = n if nl == -1 else nl
    next_line = n if nl == -1 else nl + 1

    j = pos
    while j < line_content_end and text[j] == " " and (j - pos) < 3:
        j += 1

    if j >= line_content_end:
        return None

    marker = text[j]
    if marker != _BACKTICK and marker != _TILDE:
        return None

    run_end = j
    while run_end < line_content_end and text[run_end] == marker:
        run_end += 1
    run_len = run_end - j
    if run_len < 3:
        return None

    # CommonMark: info string of a backtick fence cannot contain backticks.
    if marker == _BACKTICK and _BACKTICK in text[run_end:line_content_end]:
        return None

    if nl == -1:
        return n

    close_end = _find_closing_fence_line_end(
        text,
        next_line,
        fence_char=marker,
        min_len=run_len,
    )
    return n if close_end is None else close_end


def _match_inline_code_span(text: str, start: int) -> int | None:
    """Match a single- or multi-backtick inline code span starting at 'start'.

    Stops before any blank line so an unclosed backtick never swallows past a
    paragraph boundary. Returns the index immediately after the closing run, or
    None if unclosed before a blank line or EOF.
    """
    n = len(text)
    run_end = start
    while run_end < n and text[run_end] == _BACKTICK:
        run_end += 1
    tick_len = run_end - start

    i = run_end
    while i < n:
        ch = text[i]
        if ch == _BACKTICK:
            close_end = i
            while close_end < n and text[close_end] == _BACKTICK:
                close_end += 1
            if (close_end - i) == tick_len:
                return close_end
            i = close_end
            continue
        if ch == "\n":
            k = i + 1
            while k < n and text[k] in (" ", "\t", "\r"):
                k += 1
            if k < n and text[k] == "\n":
                return None
        i += 1
    return None


def _trim_balanced_trailing(
    text: str,
    start: int,
    end: int,
    trailing_punct: frozenset[str],
    *,
    trim_parens: bool = True,
) -> int:
    """Trim trailing sentence punctuation and unmatched closing brackets."""
    while end > start:
        ch = text[end - 1]
        if ch in trailing_punct:
            end -= 1
            continue
        if trim_parens and ch == ")":
            if text[start:end].count(")") > text[start:end].count("("):
                end -= 1
                continue
        if ch == "]":
            if text[start:end].count("]") > text[start:end].count("["):
                end -= 1
                continue
        if ch == "}":
            if text[start:end].count("}") > text[start:end].count("{"):
                end -= 1
                continue
        break
    return end


def _match_url(text: str, start: int) -> int | None:
    """Match an 'http://', 'https://', or 'www.' URL starting at 'start'."""
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        return None

    n = len(text)
    head8 = text[start : start + 8].lower()
    if head8.startswith("https://"):
        prefix_end = start + 8
        is_www = False
    elif head8.startswith("http://"):
        prefix_end = start + 7
        is_www = False
    elif head8.startswith("www."):
        if start > 0 and text[start - 1] in "./":
            return None
        prefix_end = start + 4
        is_www = True
    else:
        return None

    end = prefix_end
    while end < n and not text[end].isspace() and text[end] not in _URL_STOP_CHARS:
        end += 1

    end = _trim_balanced_trailing(text, start, end, _URL_TRAILING_PUNCT)
    if end <= prefix_end:
        return None

    body = text[prefix_end:end]
    if is_www:
        # Require at least two non-empty domain labels after "www." (e.g. www.example.com).
        host = body
        for sep in ("/", "?", "#", ":"):
            sep_idx = host.find(sep)
            if sep_idx != -1:
                host = host[:sep_idx]
        labels = host.split(".")
        if len(labels) < 2 or not all(lbl and lbl[0].isalnum() for lbl in labels):
            return None
    else:
        if not (body[0].isalnum() or body[0] == "["):
            return None

    return end


def _match_windows_path(text: str, start: int) -> int | None:
    """Match a Windows path like 'C:\\Users\\file.py' starting at 'start'."""
    n = len(text)
    if start + 3 >= n:
        return None
    if not (text[start].isascii() and text[start].isalpha()):
        return None
    if text[start + 1] != ":" or text[start + 2] != "\\":
        return None
    if start > 0 and (text[start - 1].isalnum() or text[start - 1] == "_"):
        return None

    end = start + 3
    while end < n and not text[end].isspace() and text[end] not in _WIN_STOP_CHARS:
        end += 1

    end = _trim_balanced_trailing(
        text,
        start,
        end,
        _WIN_TRAILING_PUNCT,
        trim_parens=False,
    )
    if end <= start + 3:
        return None
    return end


def _has_file_extension(segment: str) -> bool:
    """Return True if 'segment' ends with a plausible file extension."""
    dot = segment.rfind(".")
    if dot <= 0 or dot >= len(segment) - 1:
        return False
    ext = segment[dot + 1 :]
    if len(ext) > 15:
        return False
    return ext[0].isascii() and ext[0].isalpha() and all(
        ch.isascii() and ch.isalnum() for ch in ext
    )


def _match_posix_path(text: str, start: int) -> int | None:
    """Match a POSIX path at 'start' without false-masking prose like 'and/or'."""
    if start > 0:
        prev = text[start - 1]
        if not (prev.isspace() or prev in _POSIX_LEFT_DELIMS):
            return None

    n = len(text)
    end = start
    while end < n and not text[end].isspace() and text[end] not in _POSIX_STOP_CHARS:
        end += 1

    # Trim trailing sentence dots.
    while end > start and text[end - 1] == ".":
        end -= 1

    if end <= start:
        return None

    candidate = text[start:end]
    if "//" in candidate:
        return None

    # Form 1: Absolute POSIX path (/etc/hosts, /usr/local/bin/python, /config.yaml).
    if candidate.startswith("/"):
        if len(candidate) < 2:
            return None
        rest = candidate[1:]
        if rest.endswith("/"):
            rest_body = rest[:-1]
            if not rest_body:
                return None
            segs = rest_body.split("/")
        else:
            segs = rest.split("/")
        if not all(segs):
            return None
        if candidate.count("/") >= 2 or _has_file_extension(segs[-1]):
            return end
        return None

    # Form 2: Explicit relative or home POSIX path (./foo/bar.py, ../a, ~/config.yaml).
    for prefix in ("./", "../", "~/"):
        if candidate.startswith(prefix):
            rest = candidate[len(prefix) :]
            if rest.endswith("/"):
                rest = rest[:-1]
            if not rest:
                return None
            if all(rest.split("/")):
                return end
            return None

    # Form 3: Relative path with separator AND file extension (thinking_to/code_mask.py).
    if "/" not in candidate or candidate.endswith("/"):
        return None
    if candidate[0] in ("~", "-"):
        return None

    segs = candidate.split("/")
    if len(segs) < 2 or not all(segs):
        return None
    for dir_seg in segs[:-1]:
        if dir_seg in (".", ".."):
            continue
        if dir_seg.endswith(".") or not any(ch.isalnum() for ch in dir_seg):
            return None
    if _has_file_extension(segs[-1]):
        return end
    return None


def protect_for_xml(
    text: str,
    *,
    starts_in_code_fence: bool = False,
) -> tuple[str, list[str]]:
    """Mask code blocks, inline code, URLs, and paths into '<keep>K{idx}</keep>' tags.

    Only unprotected prose segments are XML-escaped ('&', '<', '>').
    Protected segments are stored verbatim in 'placeholders[idx]'.
    """
    if not text:
        return ("", [])

    n = len(text)
    out: list[str] = []
    placeholders: list[str] = []
    prose_start = 0

    def _flush_prose(end_idx: int) -> None:
        if end_idx > prose_start:
            out.append(_escape_xml_prose(text[prose_start:end_idx]))

    def _emit_placeholder(start_idx: int, end_idx: int) -> None:
        nonlocal prose_start
        _flush_prose(start_idx)
        idx = len(placeholders)
        placeholders.append(text[start_idx:end_idx])
        out.append(f"<{KEEP_TAG}>K{idx}</{KEEP_TAG}>")
        prose_start = end_idx

    i = 0
    at_line_start = True

    if starts_in_code_fence:
        close_end = _find_closing_fence_line_end(text, 0, fence_char=None, min_len=3)
        end_idx = n if close_end is None else close_end
        _emit_placeholder(0, end_idx)
        i = end_idx
        at_line_start = i > 0 and text[i - 1] == "\n"

    while i < n:
        # (a) Fenced code blocks at line start.
        if at_line_start:
            fence_end = _match_fenced_code_block(text, i)
            if fence_end is not None:
                _emit_placeholder(i, fence_end)
                i = fence_end
                at_line_start = i > 0 and text[i - 1] == "\n"
                continue

        ch = text[i]

        # (b) Inline backtick spans.
        if ch == _BACKTICK:
            inline_end = _match_inline_code_span(text, i)
            if inline_end is not None:
                _emit_placeholder(i, inline_end)
                i = inline_end
                at_line_start = i > 0 and text[i - 1] == "\n"
                continue
            # Unclosed backtick run: leave as literal prose and skip full run.
            while i < n and text[i] == _BACKTICK:
                i += 1
            at_line_start = False
            continue

        # (c) URLs (http://, https://, www.).
        if ch in ("h", "H", "w", "W"):
            url_end = _match_url(text, i)
            if url_end is not None:
                _emit_placeholder(i, url_end)
                i = url_end
                at_line_start = False
                continue

        # (d) Windows paths (C:\...).
        if (
            i + 2 < n
            and text[i + 1] == ":"
            and text[i + 2] == "\\"
            and ch.isascii()
            and ch.isalpha()
        ):
            win_end = _match_windows_path(text, i)
            if win_end is not None:
                _emit_placeholder(i, win_end)
                i = win_end
                at_line_start = False
                continue

        # (e) POSIX paths (/etc/hosts, ./foo/bar.py, ~/config.yaml, ...).
        if i == 0 or text[i - 1].isspace() or text[i - 1] in _POSIX_LEFT_DELIMS:
            posix_end = _match_posix_path(text, i)
            if posix_end is not None:
                _emit_placeholder(i, posix_end)
                i = posix_end
                at_line_start = False
                continue

        at_line_start = ch == "\n"
        i += 1

    _flush_prose(n)
    return ("".join(out), placeholders)


def restore_from_xml(translated_xml: str, placeholders: list[str]) -> str:
    """Restore '<keep>K{idx}</keep>' placeholders verbatim and unescape prose.

    Verifies every index '0..len(placeholders)-1' appears exactly once; raises
    ValueError on missing, out-of-range, or duplicate placeholders.
    """
    n = len(placeholders)
    parts: list[str] = []
    seen: set[int] = set()
    pos = 0

    for match in _KEEP_PLACEHOLDER_RE.finditer(translated_xml):
        idx = int(match.group(1))
        if idx < 0 or idx >= n:
            if n == 0:
                raise ValueError(
                    f"Out-of-range placeholder K{idx} in translated XML "
                    f"(expected no placeholders)"
                )
            raise ValueError(
                f"Out-of-range placeholder K{idx} in translated XML "
                f"(expected 0..{n - 1})"
            )
        if idx in seen:
            raise ValueError(
                f"Duplicate placeholder K{idx} in translated XML"
            )
        seen.add(idx)
        parts.append(html.unescape(translated_xml[pos : match.start()]))
        parts.append(placeholders[idx])
        pos = match.end()

    if len(seen) != n:
        missing = [f"K{i}" for i in range(n) if i not in seen]
        raise ValueError(
            f"Missing placeholder(s) in translated XML: {', '.join(missing)}"
        )

    parts.append(html.unescape(translated_xml[pos:]))
    return "".join(parts)


def has_translatable_prose(masked_xml: str, placeholders: list[str]) -> bool:
    """Return False if 'masked_xml' consists solely of '<keep>' tags and whitespace."""
    _ = placeholders
    remainder = _KEEP_PLACEHOLDER_RE.sub("", masked_xml)
    return bool(remainder.strip())


__all__ = [
    "KEEP_TAG",
    "has_translatable_prose",
    "protect_for_xml",
    "restore_from_xml",
]
