"""Streaming reasoning chunker with safe boundary and code-fence preservation."""

from __future__ import annotations

import time

DEFAULT_BUFFER_MIN_CHARS: int = 120
DEFAULT_BUFFER_MAX_CHARS: int = 450
DEFAULT_FLUSH_IDLE_MS: int = 700

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "e.g",
        "i.e",
        "etc",
        "vs",
        "cf",
        "al",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "inc",
        "ltd",
        "corp",
        "fig",
        "eq",
        "sec",
        "no",
        "vol",
        "approx",
        "ca",
        "resp",
        "est",
        "dept",
        "govt",
        "jan",
        "feb",
        "mar",
        "apr",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "st",
        "ave",
        "blvd",
        "rd",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        # Russian common abbreviations
        "т.е",
        "т.к",
        "т.д",
        "т.п",
        "и.т.д",
        "и.т.п",
        "др",
        "пр",
        "см",
        "стр",
        "рис",
        "табл",
        "гл",
        "ст",
        "г",
        "в",
        "н.э",
    }
)

_LEADING_PUNCT = "(\"'[«“‘*_-–—"


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _is_non_boundary_dot(text: str, dot_idx: int) -> bool:
    """Return True if ``text[dot_idx] == '.'`` before whitespace is NOT a sentence boundary."""
    n = len(text)
    after_idx = dot_idx + 1
    while after_idx < n and text[after_idx] in (" ", "\t"):
        after_idx += 1
    next_char = text[after_idx] if after_idx < n else ""

    # Ellipsis ("Wait... what"): keep together if followed by lowercase or nothing.
    if dot_idx > 0 and text[dot_idx - 1] == ".":
        if not next_char or next_char.islower():
            return True

    # Extract preceding non-whitespace token up to dot_idx.
    tok_start = dot_idx
    while tok_start > 0 and not text[tok_start - 1].isspace():
        tok_start -= 1
    raw_token = text[tok_start:dot_idx]
    token = raw_token.lstrip(_LEADING_PUNCT)
    if not token:
        return True

    # Determine whether this token sits at the start of a line (after optional spaces/bullets).
    line_start = text.rfind("\n", 0, tok_start) + 1
    prefix_on_line = text[line_start:tok_start].strip()
    at_line_prefix = prefix_on_line in ("", "-", "*", "+")

    # Numbered list marker: "1. First item"
    if token.isdigit():
        if at_line_prefix:
            return True
        if next_char and next_char.islower():
            return True
        return False

    lowered = token.lower()
    if lowered in _ABBREVIATIONS:
        return True

    # Dotted initialisms / multi-part abbreviations / dotted sub-numbering: e.g., i.e., U.S., 1.2.
    if "." in token:
        parts = token.split(".")
        if all(parts) and all(p.isalpha() and len(p) <= 2 for p in parts):
            return True
        if all(parts) and all(p.isdigit() for p in parts):
            if at_line_prefix or (next_char and next_char.islower()):
                return True

    # Single-letter list items ("A. First") or initials ("J. R. Tolkien").
    if len(token) == 1 and token.isalpha():
        if at_line_prefix:
            return True
        if next_char and next_char.islower():
            return True
        # Followed by another single-letter initial like "R."
        if (
            after_idx + 1 < n
            and text[after_idx].isalpha()
            and text[after_idx + 1] == "."
        ):
            return True

    return False


class ReasoningChunker:
    """Streaming buffer that splits reasoning deltas on safe prose boundaries."""

    def __init__(
        self,
        buffer_min_chars: int = DEFAULT_BUFFER_MIN_CHARS,
        buffer_max_chars: int = DEFAULT_BUFFER_MAX_CHARS,
        flush_idle_ms: int = DEFAULT_FLUSH_IDLE_MS,
    ) -> None:
        if buffer_min_chars < 1:
            raise ValueError("buffer_min_chars must be >= 1")
        if buffer_max_chars < buffer_min_chars:
            raise ValueError("buffer_max_chars must be >= buffer_min_chars")
        if flush_idle_ms < 0:
            raise ValueError("flush_idle_ms must be >= 0")

        self.buffer_min_chars = int(buffer_min_chars)
        self.buffer_max_chars = int(buffer_max_chars)
        self.flush_idle_ms = int(flush_idle_ms)

        self._buffer: str = ""
        self._last_delta_ms: float | None = None
        self._fence_char: str | None = None
        self._fence_len: int = 0
        self._inline_tick_len: int = 0
        self._at_line_start: bool = True

    @property
    def pending(self) -> str:
        """Return currently buffered (unemitted) text."""
        return self._buffer

    @property
    def is_empty(self) -> bool:
        """Return True when no buffered text is waiting."""
        return not self._buffer

    @property
    def in_code_fence(self) -> bool:
        """Return True when the pending buffer begins inside an open fenced code block."""
        return self._fence_char is not None

    @property
    def last_delta_ms(self) -> float | None:
        """Return timestamp (ms) of the most recent non-empty delta while buffer is non-empty."""
        return self._last_delta_ms

    def __len__(self) -> int:
        return len(self._buffer)

    def reset(self) -> None:
        """Discard buffered text and reset code-fence/idle state."""
        self._buffer = ""
        self._last_delta_ms = None
        self._fence_char = None
        self._fence_len = 0
        self._inline_tick_len = 0
        self._at_line_start = True

    def push(self, delta: str, now_ms: float | None = None) -> list[str]:
        """Append ``delta`` and emit any ready chunks in strict FIFO order."""
        if not delta:
            return []

        ts = _now_ms() if now_ms is None else float(now_ms)
        self._buffer += delta
        self._last_delta_ms = ts

        emitted: list[str] = []
        while len(self._buffer) >= self.buffer_min_chars:
            split_idx = self._find_split_index()
            if split_idx is None:
                break
            chunk = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:]
            self._advance_state(chunk)
            emitted.append(chunk)

        if not self._buffer:
            self._last_delta_ms = None
        return emitted

    def should_flush_idle(self, now_ms: float | None = None) -> bool:
        """Return True if buffered text has been idle for at least ``flush_idle_ms``."""
        if not self._buffer or self._last_delta_ms is None:
            return False
        ts = _now_ms() if now_ms is None else float(now_ms)
        return (ts - self._last_delta_ms) >= self.flush_idle_ms

    def flush(self, *, reset_state: bool = False) -> list[str]:
        """Emit all remaining buffered text (respecting ``buffer_max_chars``)."""
        if not self._buffer:
            if reset_state:
                self.reset()
            return []

        emitted: list[str] = []
        while self._buffer:
            if len(self._buffer) <= self.buffer_max_chars:
                chunk = self._buffer
                self._buffer = ""
            else:
                split_idx = self._hard_split_index(self._buffer, self.buffer_max_chars)
                chunk = self._buffer[:split_idx]
                self._buffer = self._buffer[split_idx:]
            self._advance_state(chunk)
            emitted.append(chunk)

        self._last_delta_ms = None
        if reset_state:
            self.reset()
        return emitted

    def flush_if_idle(self, now_ms: float | None = None) -> list[str]:
        """Flush and return remaining chunks only if ``should_flush_idle(now_ms)`` is True."""
        if not self.should_flush_idle(now_ms=now_ms):
            return []
        return self.flush()

    def _scan_boundaries(
        self, text: str, limit: int
    ) -> tuple[int | None, tuple[str | None, int, int, bool]]:
        """Scan ``text[:limit]`` for the latest safe boundary and end-of-slice state."""
        fence_char = self._fence_char
        fence_len = self._fence_len
        inline_tick_len = self._inline_tick_len
        at_line_start = self._at_line_start

        last_safe_boundary: int | None = None
        i = 0
        n = min(limit, len(text))

        while i < n:
            ch = text[i]

            # Handle line-start fenced code block opening or closing (0-3 leading spaces).
            if at_line_start and inline_tick_len == 0:
                j = i
                spaces = 0
                while j < len(text) and text[j] == " " and spaces < 3:
                    j += 1
                    spaces += 1

                if j < len(text) and text[j] in ("`", "~"):
                    marker = text[j]
                    run_end = j
                    while run_end < len(text) and text[run_end] == marker:
                        run_end += 1
                    run_len = run_end - j

                    if fence_char is None and run_len >= 3:
                        line_end = text.find("\n", run_end)
                        if line_end == -1:
                            line_end = len(text)
                        # Backtick fence info string cannot contain backticks in CommonMark.
                        if marker == "~" or "`" not in text[run_end:line_end]:
                            if run_end > n:
                                break
                            fence_char = marker
                            fence_len = run_len
                            i = run_end
                            at_line_start = False
                            continue
                    elif (
                        fence_char is not None
                        and marker == fence_char
                        and run_len >= fence_len
                    ):
                        line_end = text.find("\n", run_end)
                        if line_end != -1:
                            rest_of_line = text[run_end:line_end].strip(" \t\r")
                            if not rest_of_line:
                                if run_end > n:
                                    break
                                fence_char = None
                                fence_len = 0
                                i = run_end
                                at_line_start = False
                                continue
                        else:
                            # Closing fence without trailing newline yet: wait for \n before closing.
                            rest_of_line = text[run_end:].strip(" \t\r")
                            if not rest_of_line:
                                if run_end > n:
                                    break
                                i = run_end
                                at_line_start = False
                                continue

            # Inside fenced code block: no prose boundaries allowed.
            if fence_char is not None:
                if ch == "\n":
                    at_line_start = True
                elif ch != "\r":
                    at_line_start = False
                i += 1
                continue

            # Inline backtick spans (can span single lines, reset across blank lines).
            if ch == "`":
                run_end = i
                while run_end < len(text) and text[run_end] == "`":
                    run_end += 1
                run_len = run_end - i
                if inline_tick_len == 0:
                    inline_tick_len = run_len
                elif run_len == inline_tick_len:
                    inline_tick_len = 0
                i = run_end
                at_line_start = False
                continue

            if inline_tick_len > 0:
                if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                    # Check blank line \r\n\r\n
                    if i + 3 < n and text[i + 2] == "\r" and text[i + 3] == "\n":
                        inline_tick_len = 0
                        last_safe_boundary = i + 4
                        i += 4
                        at_line_start = True
                        continue
                    if i + 2 < n and text[i + 2] == "\n":
                        inline_tick_len = 0
                        last_safe_boundary = i + 3
                        i += 3
                        at_line_start = True
                        continue
                    i += 2
                    at_line_start = True
                    continue
                if ch == "\n":
                    if i + 1 < n and text[i + 1] == "\n":
                        inline_tick_len = 0
                        last_safe_boundary = i + 2
                        i += 2
                        at_line_start = True
                        continue
                    if i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                        inline_tick_len = 0
                        last_safe_boundary = i + 3
                        i += 3
                        at_line_start = True
                        continue
                    at_line_start = True
                elif ch != "\r":
                    at_line_start = False
                i += 1
                continue

            # Outside fences and inline backticks: detect safe prose boundaries.
            if ch == "\r" and i + 1 < n and text[i + 1] == "\n":
                if i + 3 < n and text[i + 2] == "\r" and text[i + 3] == "\n":
                    last_safe_boundary = i + 4
                    i += 4
                elif i + 2 < n and text[i + 2] == "\n":
                    last_safe_boundary = i + 3
                    i += 3
                else:
                    last_safe_boundary = i + 2
                    i += 2
                at_line_start = True
                continue

            if ch == "\n":
                if i + 1 < n and text[i + 1] == "\n":
                    last_safe_boundary = i + 2
                    i += 2
                elif i + 2 < n and text[i + 1] == "\r" and text[i + 2] == "\n":
                    last_safe_boundary = i + 3
                    i += 3
                else:
                    last_safe_boundary = i + 1
                    i += 1
                at_line_start = True
                continue

            if ch in (".", "!", "?") and i + 1 < n and text[i + 1] in (" ", "\t"):
                if ch in ("!", "?") or not _is_non_boundary_dot(text, i):
                    last_safe_boundary = i + 2
                    i += 2
                    at_line_start = False
                    continue

            at_line_start = False
            i += 1

        return last_safe_boundary, (fence_char, fence_len, inline_tick_len, at_line_start)

    def _advance_state(self, chunk: str) -> None:
        _, (fence_char, fence_len, inline_tick_len, at_line_start) = (
            self._scan_boundaries(chunk, len(chunk))
        )
        self._fence_char = fence_char
        self._fence_len = fence_len
        self._inline_tick_len = inline_tick_len
        self._at_line_start = at_line_start

    def _find_split_index(self) -> int | None:
        buf = self._buffer
        limit = min(len(buf), self.buffer_max_chars)
        safe_boundary, _ = self._scan_boundaries(buf, limit)
        if safe_boundary is not None and safe_boundary >= self.buffer_min_chars:
            return safe_boundary

        if len(buf) >= self.buffer_max_chars:
            if safe_boundary is not None and safe_boundary > 0:
                return safe_boundary
            return self._hard_split_index(buf, self.buffer_max_chars)
        return None

    @staticmethod
    def _hard_split_index(text: str, limit: int) -> int:
        """Split ``text`` at nearest whitespace <= ``limit`` (or hard boundary avoiding mid-fence)."""
        n = len(text)
        if n <= limit:
            return n

        # If a word ends cleanly right at `limit`, split right before the whitespace.
        if text[limit].isspace():
            if text[limit - 1] == "\r" and text[limit] == "\n" and limit > 1:
                return limit - 1
            return limit

        # Search backwards for nearest whitespace within [1, limit).
        for idx in range(limit - 1, -1, -1):
            if text[idx].isspace():
                # Avoid splitting between \r and \n.
                if text[idx] == "\r" and idx + 1 < n and text[idx + 1] == "\n":
                    if idx > 0:
                        return idx
                    continue
                split_at = idx + 1
                if split_at > 0:
                    return split_at

        # No whitespace at all: hard split at limit, backing off if cutting a backtick/tilde run.
        split_at = limit
        if text[split_at - 1] in ("`", "~") and text[split_at] == text[split_at - 1]:
            marker = text[split_at - 1]
            candidate = split_at
            while candidate > 0 and text[candidate - 1] == marker:
                candidate -= 1
            if candidate > 0:
                return candidate
        return limit


__all__ = [
    "DEFAULT_BUFFER_MAX_CHARS",
    "DEFAULT_BUFFER_MIN_CHARS",
    "DEFAULT_FLUSH_IDLE_MS",
    "ReasoningChunker",
]
