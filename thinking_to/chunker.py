"""Streaming reasoning chunker with safe boundary and code-fence preservation."""

from __future__ import annotations

import time
from dataclasses import dataclass

DEFAULT_BUFFER_MIN_CHARS: int = 120
DEFAULT_BUFFER_MAX_CHARS: int = 600
DEFAULT_ADAPTIVE_CHUNKING: bool = True
DEFAULT_FLUSH_IDLE_MS: int = 700

_RATE_WINDOW_MIN_MS: float = 200.0
_RATE_IDLE_GAP_MS: float = 2000.0
_RATE_EWMA_ALPHA: float = 0.3
_ADAPTIVE_MAX_WAIT_MS: float = 1800.0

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
_CLOSING_PUNCT = "\"')]”’»›“」』）】》〉"
_CJK_SENTENCE_ENDERS: frozenset[str] = frozenset({"。", "！", "？"})
_MAX_CLOSING_PUNCT_LOOKAHEAD: int = 8

_ScanState = tuple[str | None, int, int, bool]


@dataclass(frozen=True, slots=True)
class ChunkSlice:
    """Emitted reasoning chunk with code-fence boundary and purity metadata."""

    text: str
    starts_in_code_fence: bool
    ends_in_code_fence: bool
    is_pure_code: bool


def _now_ms() -> float:
    return time.monotonic() * 1000.0


def _is_non_boundary_dot(text: str, dot_idx: int) -> bool:
    """Return True if ``text[dot_idx] == '.'`` before whitespace is NOT a sentence boundary."""
    n = len(text)
    after_idx = dot_idx + 1
    while after_idx < n and text[after_idx] in _CLOSING_PUNCT:
        after_idx += 1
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
    """Streaming buffer that splits reasoning deltas on safe prose boundaries.

    Uses incremental scanning state so accumulating many small deltas inside a
    large buffer (including long unclosed code fences) stays linear instead of
    re-scanning from index 0 on every delta.
    """

    def __init__(
        self,
        buffer_min_chars: int = DEFAULT_BUFFER_MIN_CHARS,
        buffer_max_chars: int = DEFAULT_BUFFER_MAX_CHARS,
        flush_idle_ms: int = DEFAULT_FLUSH_IDLE_MS,
        adaptive_chunking: bool = DEFAULT_ADAPTIVE_CHUNKING,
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
        self.adaptive_chunking = bool(adaptive_chunking)

        self._buffer: str = ""
        self._last_delta_ms: float | None = None

        # Adaptive rate-tracking & progressive emission state.
        self._ewma_rate: float | None = None
        self._rate_win_start_ms: float | None = None
        self._rate_win_chars: int = 0
        self._rate_prev_ts_ms: float | None = None
        self._chunks_emitted: int = 0

        # Committed parser state at index 0 of self._buffer.
        self._fence_char: str | None = None
        self._fence_len: int = 0
        self._inline_tick_len: int = 0
        self._at_line_start: bool = True

        # Incremental scan cursor state within self._buffer.
        self._scan_pos: int = 0
        self._scan_fence_char: str | None = None
        self._scan_fence_len: int = 0
        self._scan_inline_tick_len: int = 0
        self._scan_at_line_start: bool = True
        self._last_safe_boundary: int | None = None

        self._last_chunk_started_in_code_fence: bool = False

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
    def chunk_starts_in_code_fence(self) -> bool:
        """Return True when the most recently emitted chunk started inside an open code fence."""
        return self._last_chunk_started_in_code_fence

    @property
    def last_delta_ms(self) -> float | None:
        """Return timestamp (ms) of the most recent non-empty delta while buffer is non-empty."""
        return self._last_delta_ms

    @property
    def ewma_rate(self) -> float | None:
        """Return windowed EWMA character arrival rate in chars/ms, or ``None``."""
        return self._ewma_rate

    @property
    def chunks_emitted(self) -> int:
        """Return number of chunks emitted since initialization or last ``reset()``."""
        return self._chunks_emitted

    def __len__(self) -> int:
        return len(self._buffer)

    def _record_arrival(self, num_chars: int, ts_ms: float) -> None:
        """Update windowed EWMA char arrival rate (chars/ms), ignoring idle gaps > 2000ms."""
        if self._rate_prev_ts_ms is None or self._rate_win_start_ms is None:
            self._rate_win_start_ms = ts_ms
            self._rate_win_chars = 0
            self._rate_prev_ts_ms = ts_ms
            return

        gap_ms = ts_ms - self._rate_prev_ts_ms
        if gap_ms < 0.0 or gap_ms > _RATE_IDLE_GAP_MS:
            # Ignore thinking pauses (>2s) or clock regressions; re-anchor fresh window.
            self._rate_win_start_ms = ts_ms
            self._rate_win_chars = 0
            self._rate_prev_ts_ms = ts_ms
            return

        self._rate_prev_ts_ms = ts_ms
        self._rate_win_chars += num_chars
        dt_ms = ts_ms - self._rate_win_start_ms
        if dt_ms >= _RATE_WINDOW_MIN_MS:
            sample_rate = self._rate_win_chars / dt_ms
            if self._ewma_rate is None:
                self._ewma_rate = sample_rate
            else:
                self._ewma_rate = (
                    _RATE_EWMA_ALPHA * sample_rate
                    + (1.0 - _RATE_EWMA_ALPHA) * self._ewma_rate
                )
            self._rate_win_start_ms = ts_ms
            self._rate_win_chars = 0

    def effective_min_chars(self, translator_latency_ms: float | None = None) -> int:
        """Compute adaptive minimum chunk size combining progressive ramp and Little's Law."""
        if (
            not self.adaptive_chunking
            or self._chunks_emitted == 0
            or self._ewma_rate is None
        ):
            return self.buffer_min_chars

        soft_cap = max(self.buffer_min_chars, int(0.75 * self.buffer_max_chars))
        ramp_target = min(
            self.buffer_min_chars * min(1.0 + 0.5 * self._chunks_emitted, 2.5),
            self._ewma_rate * _ADAPTIVE_MAX_WAIT_MS,
        )
        lat_ms = (
            float(translator_latency_ms)
            if translator_latency_ms is not None and translator_latency_ms > 0
            else 0.0
        )
        little_target = 1.2 * self._ewma_rate * lat_ms
        return int(
            round(
                max(
                    self.buffer_min_chars,
                    min(soft_cap, max(ramp_target, little_target)),
                )
            )
        )

    def _reset_scan_cursor(self) -> None:
        self._scan_pos = 0
        self._scan_fence_char = self._fence_char
        self._scan_fence_len = self._fence_len
        self._scan_inline_tick_len = self._inline_tick_len
        self._scan_at_line_start = self._at_line_start
        self._last_safe_boundary = None

    def reset(self) -> None:
        """Discard buffered text and reset code-fence/idle/scan/adaptive state."""
        self._buffer = ""
        self._last_delta_ms = None
        self._ewma_rate = None
        self._rate_win_start_ms = None
        self._rate_win_chars = 0
        self._rate_prev_ts_ms = None
        self._chunks_emitted = 0
        self._fence_char = None
        self._fence_len = 0
        self._inline_tick_len = 0
        self._at_line_start = True
        self._last_chunk_started_in_code_fence = False
        self._reset_scan_cursor()

    def push(
        self,
        delta: str,
        now_ms: float | None = None,
        translator_latency_ms: float | None = None,
    ) -> list[str]:
        """Append ``delta`` and emit any ready chunks in strict FIFO order."""
        return [
            s.text
            for s in self.push_slices(
                delta,
                now_ms=now_ms,
                translator_latency_ms=translator_latency_ms,
            )
        ]

    def push_with_meta(
        self,
        delta: str,
        now_ms: float | None = None,
        translator_latency_ms: float | None = None,
    ) -> list[tuple[str, bool]]:
        """Append ``delta`` and emit ``(chunk, starts_in_code_fence)`` pairs in FIFO order."""
        return [
            (s.text, s.starts_in_code_fence)
            for s in self.push_slices(
                delta,
                now_ms=now_ms,
                translator_latency_ms=translator_latency_ms,
            )
        ]

    def push_slices(
        self,
        delta: str,
        now_ms: float | None = None,
        translator_latency_ms: float | None = None,
    ) -> list[ChunkSlice]:
        """Append ``delta`` and emit :class:`ChunkSlice` objects in strict FIFO order."""
        if not delta:
            return []

        ts = _now_ms() if now_ms is None else float(now_ms)
        self._record_arrival(len(delta), ts)
        self._buffer += delta
        self._last_delta_ms = ts

        emitted: list[ChunkSlice] = []
        while True:
            effective_min = self.effective_min_chars(translator_latency_ms)
            if len(self._buffer) < effective_min:
                break
            split_idx = self._find_split_index(min_chars=effective_min)
            if split_idx is None:
                break
            starts_in_fence = self._fence_char is not None
            chunk = self._buffer[:split_idx]
            self._buffer = self._buffer[split_idx:]
            is_pure_code = self._advance_state(chunk)
            ends_in_fence = self._fence_char is not None
            self._last_chunk_started_in_code_fence = starts_in_fence
            self._chunks_emitted += 1
            emitted.append(
                ChunkSlice(
                    text=chunk,
                    starts_in_code_fence=starts_in_fence,
                    ends_in_code_fence=ends_in_fence,
                    is_pure_code=is_pure_code,
                )
            )

        if not self._buffer:
            self._last_delta_ms = None
            self._reset_scan_cursor()
        return emitted

    def should_flush_idle(self, now_ms: float | None = None) -> bool:
        """Return True if buffered text has been idle for at least ``flush_idle_ms``."""
        if not self._buffer or self._last_delta_ms is None:
            return False
        ts = _now_ms() if now_ms is None else float(now_ms)
        return (ts - self._last_delta_ms) >= self.flush_idle_ms

    def flush(self, *, reset_state: bool = False) -> list[str]:
        """Emit all remaining buffered text (respecting ``buffer_max_chars``)."""
        return [s.text for s in self.flush_slices(reset_state=reset_state)]

    def flush_with_meta(
        self, *, reset_state: bool = False
    ) -> list[tuple[str, bool]]:
        """Emit remaining ``(chunk, starts_in_code_fence)`` pairs respecting ``buffer_max_chars``."""
        return [
            (s.text, s.starts_in_code_fence)
            for s in self.flush_slices(reset_state=reset_state)
        ]

    def flush_slices(self, *, reset_state: bool = False) -> list[ChunkSlice]:
        """Emit remaining :class:`ChunkSlice` objects respecting ``buffer_max_chars``."""
        if not self._buffer:
            if reset_state:
                self.reset()
            return []

        emitted: list[ChunkSlice] = []
        while self._buffer:
            starts_in_fence = self._fence_char is not None
            if len(self._buffer) <= self.buffer_max_chars:
                chunk = self._buffer
                self._buffer = ""
            else:
                split_idx = self._hard_split_index(
                    self._buffer,
                    self.buffer_max_chars,
                    prefer_newline=starts_in_fence,
                )
                chunk = self._buffer[:split_idx]
                self._buffer = self._buffer[split_idx:]
            is_pure_code = self._advance_state(chunk)
            ends_in_fence = self._fence_char is not None
            self._last_chunk_started_in_code_fence = starts_in_fence
            self._chunks_emitted += 1
            emitted.append(
                ChunkSlice(
                    text=chunk,
                    starts_in_code_fence=starts_in_fence,
                    ends_in_code_fence=ends_in_fence,
                    is_pure_code=is_pure_code,
                )
            )

        self._last_delta_ms = None
        self._reset_scan_cursor()
        if reset_state:
            self.reset()
        return emitted

    def flush_if_idle(self, now_ms: float | None = None) -> list[str]:
        """Flush and return remaining chunks only if ``should_flush_idle(now_ms)`` is True."""
        if not self.should_flush_idle(now_ms=now_ms):
            return []
        return self.flush()

    def _scan_boundaries(
        self,
        text: str,
        limit: int,
        *,
        start_pos: int = 0,
        initial_state: _ScanState | None = None,
        initial_safe_boundary: int | None = None,
        is_final: bool = True,
    ) -> tuple[int | None, int, _ScanState]:
        """Scan ``text[start_pos:limit]`` and return ``(last_safe, next_pos, end_state)``."""
        last_safe, next_pos, end_state, _saw_fence, _has_prose = self._scan_core(
            text,
            limit,
            start_pos=start_pos,
            initial_state=initial_state,
            initial_safe_boundary=initial_safe_boundary,
            is_final=is_final,
        )
        return last_safe, next_pos, end_state

    def _scan_core(
        self,
        text: str,
        limit: int,
        *,
        start_pos: int = 0,
        initial_state: _ScanState | None = None,
        initial_safe_boundary: int | None = None,
        is_final: bool = True,
    ) -> tuple[int | None, int, _ScanState, bool, bool]:
        """Scan ``text[start_pos:limit]`` and track boundary, fence, and prose-outside-fence state."""
        if initial_state is None:
            fence_char = self._fence_char
            fence_len = self._fence_len
            inline_tick_len = self._inline_tick_len
            at_line_start = self._at_line_start
        else:
            fence_char, fence_len, inline_tick_len, at_line_start = initial_state

        saw_code_fence = fence_char is not None
        has_outside_prose = False
        last_safe_boundary = initial_safe_boundary
        i = start_pos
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

                if not is_final and j == len(text) and spaces > 0:
                    # Wait for next char to see if leading spaces precede a fence marker.
                    break

                if j < len(text) and text[j] in ("`", "~"):
                    marker = text[j]
                    run_end = j
                    while run_end < len(text) and text[run_end] == marker:
                        run_end += 1
                    run_len = run_end - j

                    if not is_final and run_end == len(text):
                        # Wait to see if more marker characters follow on the same run.
                        break

                    if fence_char is None and run_len >= 3:
                        line_end = text.find("\n", run_end)
                        if line_end == -1:
                            if not is_final:
                                # Wait for newline so CommonMark backtick info-string check is exact.
                                break
                            line_end = len(text)
                        # Backtick fence info string cannot contain backticks in CommonMark.
                        if marker == "~" or "`" not in text[run_end:line_end]:
                            if run_end > n:
                                break
                            fence_char = marker
                            fence_len = run_len
                            saw_code_fence = True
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
                                if not is_final:
                                    break
                                if run_end > n:
                                    break
                                fence_char = None
                                fence_len = 0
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
                if not is_final and run_end == len(text):
                    break
                if run_end > n:
                    break
                has_outside_prose = True
                run_len = run_end - i
                if inline_tick_len == 0:
                    inline_tick_len = run_len
                elif run_len == inline_tick_len:
                    inline_tick_len = 0
                i = run_end
                at_line_start = False
                continue

            if inline_tick_len > 0:
                if not ch.isspace():
                    has_outside_prose = True
                if ch == "\r":
                    if not is_final and i + 1 == n and n == len(text):
                        break
                    if i + 1 < n and text[i + 1] == "\n":
                        if not is_final and i + 2 == n and n == len(text):
                            break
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
                        if not is_final and i + 2 < n and text[i + 2] == "\r" and i + 3 == n and n == len(text):
                            break
                        i += 2
                        at_line_start = True
                        continue
                    i += 1
                    continue
                if ch == "\n":
                    if not is_final and i + 1 == n and n == len(text):
                        break
                    if i + 1 < n and text[i + 1] == "\n":
                        inline_tick_len = 0
                        last_safe_boundary = i + 2
                        i += 2
                        at_line_start = True
                        continue
                    if not is_final and i + 1 < n and text[i + 1] == "\r" and i + 2 == n and n == len(text):
                        break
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
            if ch == "\r":
                if not is_final and i + 1 == n and n == len(text):
                    break
                if i + 1 < n and text[i + 1] == "\n":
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
                at_line_start = False
                i += 1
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

            if ch in _CJK_SENTENCE_ENDERS:
                has_outside_prose = True
                j = i + 1
                while (
                    j < n
                    and text[j] in _CLOSING_PUNCT
                    and (j - i) <= _MAX_CLOSING_PUNCT_LOOKAHEAD
                ):
                    j += 1
                if j < n and text[j] in (" ", "\t"):
                    j += 1
                last_safe_boundary = j
                i = j
                at_line_start = False
                continue

            if ch in (".", "!", "?"):
                j = i + 1
                while (
                    j < n
                    and text[j] in _CLOSING_PUNCT
                    and (j - i) <= _MAX_CLOSING_PUNCT_LOOKAHEAD
                ):
                    j += 1
                if not is_final and j == n and n == len(text):
                    break
                has_outside_prose = True
                if j < n and text[j] in (" ", "\t"):
                    if ch in ("!", "?") or not _is_non_boundary_dot(text, i):
                        last_safe_boundary = j + 1
                        i = j + 1
                        at_line_start = False
                        continue

            if not ch.isspace():
                has_outside_prose = True
            at_line_start = False
            i += 1

        return (
            last_safe_boundary,
            i,
            (fence_char, fence_len, inline_tick_len, at_line_start),
            saw_code_fence,
            has_outside_prose,
        )

    def _advance_state(self, chunk: str) -> bool:
        """Advance committed fence/backtick state across ``chunk`` and return ``is_pure_code``."""
        (
            _,
            _,
            (fence_char, fence_len, inline_tick_len, at_line_start),
            saw_code_fence,
            has_outside_prose,
        ) = self._scan_core(
            chunk,
            len(chunk),
            start_pos=0,
            initial_state=(
                self._fence_char,
                self._fence_len,
                self._inline_tick_len,
                self._at_line_start,
            ),
            is_final=True,
        )
        self._fence_char = fence_char
        self._fence_len = fence_len
        self._inline_tick_len = inline_tick_len
        self._at_line_start = at_line_start
        self._reset_scan_cursor()
        return bool(chunk) and saw_code_fence and not has_outside_prose

    def _find_split_index(self, min_chars: int | None = None) -> int | None:
        target_min = self.buffer_min_chars if min_chars is None else min_chars
        buf = self._buffer
        limit = min(len(buf), self.buffer_max_chars)
        is_at_cap = len(buf) >= self.buffer_max_chars

        if self._scan_pos < limit:
            safe_boundary, next_pos, end_state = self._scan_boundaries(
                buf,
                limit,
                start_pos=self._scan_pos,
                initial_state=(
                    self._scan_fence_char,
                    self._scan_fence_len,
                    self._scan_inline_tick_len,
                    self._scan_at_line_start,
                ),
                initial_safe_boundary=self._last_safe_boundary,
                is_final=is_at_cap,
            )
            self._last_safe_boundary = safe_boundary
            self._scan_pos = next_pos
            (
                self._scan_fence_char,
                self._scan_fence_len,
                self._scan_inline_tick_len,
                self._scan_at_line_start,
            ) = end_state
        else:
            safe_boundary = self._last_safe_boundary

        if safe_boundary is not None and safe_boundary >= target_min:
            return safe_boundary

        if is_at_cap:
            if safe_boundary is not None and safe_boundary > 0:
                return safe_boundary
            return self._hard_split_index(
                buf,
                self.buffer_max_chars,
                prefer_newline=(
                    self._fence_char is not None or self._scan_fence_char is not None
                ),
            )
        return None

    @staticmethod
    def _back_off_fence_run(text: str, split_at: int) -> int:
        """Avoid cutting inside a consecutive run of backtick or tilde fence chars."""
        if (
            0 < split_at < len(text)
            and text[split_at - 1] in ("`", "~")
            and text[split_at] == text[split_at - 1]
        ):
            marker = text[split_at - 1]
            candidate = split_at
            while candidate > 0 and text[candidate - 1] == marker:
                candidate -= 1
            if candidate > 0:
                return candidate
        return split_at

    @classmethod
    def _hard_split_index(
        cls,
        text: str,
        limit: int,
        *,
        prefer_newline: bool = False,
    ) -> int:
        """Split ``text`` at nearest safe whitespace <= ``limit`` (avoiding mid-fence)."""
        n = len(text)
        if n <= limit:
            return n

        # Inside long code fences, prefer splitting cleanly on a newline so code lines stay intact.
        if prefer_newline:
            nl_idx = text.rfind("\n", 0, limit)
            if nl_idx >= 0:
                return nl_idx + 1

        # If a word ends cleanly right at `limit`, split right before the whitespace.
        if text[limit].isspace():
            if text[limit - 1] == "\r" and text[limit] == "\n" and limit > 1:
                return cls._back_off_fence_run(text, limit - 1)
            return cls._back_off_fence_run(text, limit)

        # Search backwards for nearest whitespace within [1, limit).
        for idx in range(limit - 1, -1, -1):
            if text[idx].isspace():
                # Avoid splitting between \r and \n.
                if text[idx] == "\r" and idx + 1 < n and text[idx + 1] == "\n":
                    if idx > 0:
                        return cls._back_off_fence_run(text, idx)
                    continue
                split_at = idx + 1
                if split_at > 0:
                    return cls._back_off_fence_run(text, split_at)

        # No whitespace at all: hard split at limit, backing off if cutting a backtick/tilde run.
        return cls._back_off_fence_run(text, limit)


__all__ = [
    "ChunkSlice",
    "DEFAULT_ADAPTIVE_CHUNKING",
    "DEFAULT_BUFFER_MAX_CHARS",
    "DEFAULT_BUFFER_MIN_CHARS",
    "DEFAULT_FLUSH_IDLE_MS",
    "ReasoningChunker",
]
