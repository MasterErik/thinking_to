"""Unit tests for thinking_to.chunker."""

from __future__ import annotations

import unittest

from thinking_to.chunker import ReasoningChunker


class TestReasoningChunkerValidation(unittest.TestCase):
    def test_invalid_constructor_arguments_raise(self) -> None:
        with self.assertRaises(ValueError):
            ReasoningChunker(buffer_min_chars=0)
        with self.assertRaises(ValueError):
            ReasoningChunker(buffer_min_chars=100, buffer_max_chars=50)
        with self.assertRaises(ValueError):
            ReasoningChunker(flush_idle_ms=-1)


class TestReasoningChunkerBoundaries(unittest.TestCase):
    def test_accumulates_small_deltas_until_min_chars_and_boundary(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=40, buffer_max_chars=120)
        deltas = [
            "First ",
            "tiny ",
            "sentence. ",
            "Second ",
            "sentence ",
            "is ",
            "building ",
            "up ",
            "slowly. ",
            "Tail",
        ]

        emitted: list[str] = []
        # Before reaching 40 chars, nothing should emit even though ". " appeared.
        for token in deltas[:4]:
            out = chunker.push(token, now_ms=100)
            self.assertEqual(out, [])
            emitted.extend(out)

        for token in deltas[4:]:
            emitted.extend(chunker.push(token, now_ms=100))

        self.assertEqual(
            emitted,
            ["First tiny sentence. Second sentence is building up slowly. "],
        )
        self.assertEqual(chunker.pending, "Tail")
        emitted.extend(chunker.flush())
        self.assertEqual("".join(emitted), "".join(deltas))

    def test_supports_paragraph_newline_exclamation_and_question_boundaries(self) -> None:
        for boundary in ("\n\n", "\n", "\r\n", "! ", "? "):
            with self.subTest(boundary=boundary):
                chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=100)
                first = "A" * 35 + boundary
                rest = "Next part"
                chunks = chunker.push(first + rest)
                self.assertEqual(chunks, [first])
                self.assertEqual(chunker.pending, rest)

    def test_ignores_dots_in_filenames_versions_abbreviations_and_lists(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=40, buffer_max_chars=200)
        # Contains server.rs, 1.2.3, e.g., i.e., Dr., т.е., numbered list "1. ", and ellipsis
        text = (
            "1. Check server.rs and Cargo.toml for version 1.2.3, e.g. config, "
            "i.e. defaults, Dr. Smith notes, т.е. parameters... wait until done"
        )
        # None of those dots are safe sentence boundaries; length is ~134 < 200.
        self.assertEqual(chunker.push(text), [])
        self.assertEqual(chunker.pending, text)

        # Now add a real sentence boundary.
        chunks = chunker.push(". Next step starts here.")
        self.assertEqual(
            chunks,
            [text + ". "],
        )
        self.assertEqual(chunker.pending, "Next step starts here.")

    def test_splits_after_filename_ending_a_sentence(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=200)
        text = "First we must carefully inspect server.rs. Next we run tests"
        chunks = chunker.push(text)
        self.assertEqual(chunks, ["First we must carefully inspect server.rs. "])
        self.assertEqual(chunker.pending, "Next we run tests")

    def test_ignores_boundaries_inside_inline_backticks(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=200)
        text = "Look at `first. second! third? line\nbreak` before continuing"
        self.assertEqual(chunker.push(text), [])
        chunks = chunker.push(". Now emit")
        self.assertEqual(chunks, [text + ". "])
        self.assertEqual(chunker.pending, "Now emit")

    def test_unclosed_backtick_recovers_at_blank_line(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=200)
        text = "Here is a stray `unclosed backtick in a long paragraph.\n\nNext paragraph"
        chunks = chunker.push(text)
        self.assertEqual(
            chunks,
            ["Here is a stray `unclosed backtick in a long paragraph.\n\n"],
        )
        self.assertEqual(chunker.pending, "Next paragraph")

    def test_ignores_boundaries_inside_fenced_code_block_until_closed(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=300)
        code = (
            "Check this code:\n"
            "```python\n"
            "# Comment one. Comment two!\n"
            "def run():\n"
            "    return 42\n"
            "```\n"
            "Done"
        )
        # Send character-by-character before closing fence to verify no early split.
        before_close, after_close = code.split("```\n")
        for idx in range(0, len(before_close), 4):
            self.assertEqual(chunker.push(before_close[idx : idx + 4]), [])

        self.assertTrue(chunker.in_code_fence or "```python" in chunker.pending)
        chunks = chunker.push("```\n" + after_close)
        self.assertEqual(
            chunks,
            [before_close + "```\n"],
        )
        self.assertFalse(chunker.in_code_fence)
        self.assertEqual(chunker.pending, "Done")


class TestReasoningChunkerHardCapAndState(unittest.TestCase):
    def test_hard_cap_splits_on_nearest_whitespace(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=50)
        text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        chunks = chunker.push(text)
        chunks.extend(chunker.flush())

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 50)
        self.assertEqual("".join(chunks), text)
        # Ensure words weren't chopped mid-word (split happens at whitespace boundary)
        self.assertTrue(chunks[0].endswith(" ") or chunks[1].startswith(" "))

    def test_hard_cap_without_whitespace_forces_hard_split(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=25)
        text = "x" * 60
        chunks = chunker.push(text)
        chunks.extend(chunker.flush())

        self.assertEqual([len(c) for c in chunks], [25, 25, 10])
        self.assertEqual("".join(chunks), text)

    def test_hard_cap_inside_large_code_fence_keeps_fence_state_consistent(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=80)
        code_body = (
            "```python\n"
            "first_line = 'Sentence one. Sentence two!'\n"
            "second_line = 'Sentence three? Sentence four.'\n"
            "third_line = 'Sentence five. Sentence six.'\n"
            "```\n"
            "After code block prose."
        )
        chunks: list[str] = []
        for idx in range(0, len(code_body), 5):
            chunks.extend(chunker.push(code_body[idx : idx + 5]))

        # Before closing fence arrives in full, chunker already had to hard-split inside fence.
        self.assertGreaterEqual(len(chunks), 2)
        for c in chunks:
            self.assertLessEqual(len(c), 80)

        # Crucially: the closing fence must close the fence state, not open a new fence!
        self.assertFalse(chunker.in_code_fence)
        chunks.extend(chunker.flush())
        self.assertEqual("".join(chunks), code_body)

        # Verify that no prose boundary inside the fence caused a split mid-line on ". "
        for c in chunks[:-1]:
            if "Sentence one." in c and "Sentence two!" not in c:
                self.fail(f"Split at sentence boundary inside code fence: {c!r}")

    def test_hard_cap_does_not_split_fence_delimiter(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=5, buffer_max_chars=12)
        text = "1234567890```python\nx = 1\n```\nok"
        chunks = chunker.push(text)
        chunks.extend(chunker.flush())
        self.assertEqual("".join(chunks), text)
        # First chunk should back off before ``` rather than splitting it into `` + `
        self.assertEqual(chunks[0], "1234567890")
        self.assertTrue(chunks[1].startswith("```"))


class TestReasoningChunkerIdleAndFlush(unittest.TestCase):
    def test_idle_timeout_and_flush_lifecycle(self) -> None:
        chunker = ReasoningChunker(
            buffer_min_chars=120,
            buffer_max_chars=450,
            flush_idle_ms=700,
        )
        self.assertFalse(chunker.should_flush_idle(now_ms=1000))
        self.assertEqual(chunker.flush(), [])

        # Empty delta is a no-op
        self.assertEqual(chunker.push("", now_ms=1000), [])
        self.assertFalse(chunker.should_flush_idle(now_ms=5000))

        # Push small delta at t=1000
        self.assertEqual(chunker.push("Short thought", now_ms=1000), [])
        self.assertFalse(chunker.should_flush_idle(now_ms=1699))
        self.assertEqual(chunker.flush_if_idle(now_ms=1699), [])

        self.assertTrue(chunker.should_flush_idle(now_ms=1700))
        flushed = chunker.flush_if_idle(now_ms=1700)
        self.assertEqual(flushed, ["Short thought"])
        self.assertTrue(chunker.is_empty)
        self.assertFalse(chunker.should_flush_idle(now_ms=5000))

    def test_flush_on_stream_end_and_reset(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=450)
        chunker.push("```python\nx = 1", now_ms=100)
        out = chunker.flush()
        self.assertEqual(out, ["```python\nx = 1"])
        # Idle flush preserves open fence state; reset() clears it for a new stream.
        self.assertTrue(chunker.in_code_fence)
        chunker.reset()
        self.assertFalse(chunker.in_code_fence)
        self.assertIsNone(chunker.last_delta_ms)
        self.assertEqual(len(chunker), 0)

    def test_end_to_end_lossless_streaming_small_tokens(self) -> None:
        text = (
            "First, let's inspect C:\\Java\\go\\thinking_to\\plan.md and check version 1.2.3. "
            "Notice that e.g. `server.rs` has inline dots! Should we edit it?\n\n"
            "Let's look at the implementation:\n"
            "```rust\n"
            "fn main() {\n"
            "    // Comment one. Comment two.\n"
            "    println!(\"hello\");\n"
            "}\n"
            "```\n"
            "Finally, verify everything passes cleanly."
        )
        chunker = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=450)
        collected: list[str] = []
        for idx in range(0, len(text), 3):
            collected.extend(chunker.push(text[idx : idx + 3], now_ms=idx * 10))
        collected.extend(chunker.flush())

        self.assertEqual("".join(collected), text)
        for chunk in collected:
            self.assertLessEqual(len(chunk), 450)


class TestReasoningChunkerIncrementalAndLongFence(unittest.TestCase):
    def test_incremental_scan_avoids_quadratic_rescanning(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=50, buffer_max_chars=1500)
        scanned_chars = 0
        orig_scan = chunker._scan_boundaries

        def counting_scan(text, limit, **kwargs):
            nonlocal scanned_chars
            start_pos = kwargs.get("start_pos", 0)
            scanned_chars += max(0, min(limit, len(text)) - start_pos)
            return orig_scan(text, limit, **kwargs)

        chunker._scan_boundaries = counting_scan  # type: ignore[method-assign]

        # Single long unclosed word/code fragment with no safe prose boundary.
        text = "a" * 1200
        for ch in text:
            self.assertEqual(chunker.push(ch), [])

        # Quadratic scanning would scan ~sum(50..1200) ≈ 720,000 chars.
        # Incremental scanning should scan ~len(text) chars.
        self.assertLess(scanned_chars, len(text) * 2)
        flushed = chunker.flush()
        self.assertEqual("".join(flushed), text)

    def test_long_unclosed_code_fence_metadata_and_newline_splits(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=70)
        lines = [
            "```python\n",
            "alpha = 'first line inside code block'\n",
            "beta = 'second line inside code block'\n",
            "gamma = 'third line inside code block'\n",
            "delta = 'fourth line inside code block'\n",
        ]
        text = "".join(lines)
        emitted_meta: list[tuple[str, bool]] = []
        for idx in range(0, len(text), 4):
            emitted_meta.extend(chunker.push_with_meta(text[idx : idx + 4]))
        last_pushed_meta = emitted_meta[-1][1]
        self.assertEqual(chunker.chunk_starts_in_code_fence, last_pushed_meta)
        emitted_meta.extend(chunker.flush_with_meta())

        self.assertGreaterEqual(len(emitted_meta), 3)
        self.assertFalse(emitted_meta[0][1])  # Opens the fence
        for _chunk, starts_in_fence in emitted_meta[1:]:
            self.assertTrue(starts_in_fence)
        self.assertTrue(chunker.in_code_fence)
        self.assertTrue(chunker.chunk_starts_in_code_fence)

        chunks = [c for c, _ in emitted_meta]
        self.assertEqual("".join(chunks), text)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 70)
        # All non-final chunks should split cleanly at a line ending.
        for chunk in chunks[:-1]:
            self.assertTrue(chunk.endswith("\n"), f"Expected newline split: {chunk!r}")

    def test_long_unclosed_fence_opening_line_without_newline(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=25)
        text = "```" + "x" * 60
        meta = chunker.push_with_meta(text)
        meta.extend(chunker.flush_with_meta())

        self.assertFalse(meta[0][1])
        self.assertTrue(meta[1][1])
        self.assertTrue(chunker.in_code_fence)
        self.assertEqual("".join(c for c, _ in meta), text)


if __name__ == "__main__":
    unittest.main()
