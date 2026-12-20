"""Unit tests for thinking_to.chunker."""

from __future__ import annotations

import unittest

from dataclasses import FrozenInstanceError

from thinking_to.chunker import (
    ChunkSlice,
    DEFAULT_BUFFER_MAX_CHARS,
    ReasoningChunker,
)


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


class TestHardSplitIndexBounds(unittest.TestCase):
    def test_hard_split_never_exceeds_limit_when_newline_at_limit(self) -> None:
        limit = 20
        cases = [
            ("exact_lf_at_limit", "a" * 20 + "\n" + "b" * 10, True),
            ("exact_lf_at_limit_no_prefer", "a" * 20 + "\n" + "b" * 10, False),
            ("crlf_straddling_limit", "a" * 19 + "\r\n" + "b" * 10, True),
            ("lf_at_index_zero", "\n" + "b" * 30, True),
            ("lf_at_limit_minus_one", "a" * 19 + "\n" + "b" * 10, True),
            ("no_whitespace_at_all", "x" * 35, True),
            ("backtick_run_at_limit", "a" * 18 + "```\n" + "b" * 10, True),
            ("line_with_spaces_ending_lf_at_limit", "alpha beta gamma del\nnext", True),
        ]
        for label, text, prefer_newline in cases:
            with self.subTest(label=label, prefer_newline=prefer_newline):
                idx = ReasoningChunker._hard_split_index(
                    text, limit, prefer_newline=prefer_newline
                )
                self.assertGreaterEqual(idx, 1)
                self.assertLessEqual(idx, limit)

        # Verify exact splits on key cases.
        self.assertEqual(
            ReasoningChunker._hard_split_index(
                "a" * 20 + "\n" + "b" * 10, 20, prefer_newline=True
            ),
            20,
        )
        self.assertEqual(
            ReasoningChunker._hard_split_index(
                "a" * 19 + "\r\n" + "b" * 10, 20, prefer_newline=True
            ),
            19,
        )
        self.assertEqual(
            ReasoningChunker._hard_split_index(
                "\n" + "b" * 30, 20, prefer_newline=True
            ),
            1,
        )

    def test_code_fence_line_of_exact_max_chars_never_exceeds_buffer_max_chars(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=20)
        text = (
            "```python\n"
            + "a" * 20
            + "\n"
            + "b" * 20
            + "\n"
            + "```\n"
            + "After code."
        )
        slices: list[ChunkSlice] = []
        for idx in range(0, len(text), 3):
            slices.extend(chunker.push_slices(text[idx : idx + 3]))
        slices.extend(chunker.flush_slices())

        self.assertEqual("".join(s.text for s in slices), text)
        for s in slices:
            self.assertLessEqual(len(s.text), 20, f"Chunk exceeded max: {s.text!r}")
        self.assertFalse(chunker.in_code_fence)


class TestCjkAndClosingPunctBoundaries(unittest.TestCase):
    def test_cjk_sentence_boundaries_without_trailing_space(self) -> None:
        for punct in ("。", "！", "？"):
            with self.subTest(punct=punct):
                chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=100)
                first = "这是一段足够长的中文测试句子" + punct
                rest = "下一句继续"
                chunks = chunker.push(first + rest)
                self.assertEqual(chunks, [first])
                self.assertEqual(chunker.pending, rest)

    def test_cjk_sentence_emits_immediately_at_buffer_end(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=100)
        sentence = "これは十分に長い日本語のテスト文です。"
        chunks = chunker.push(sentence)
        self.assertEqual(chunks, [sentence])
        self.assertTrue(chunker.is_empty)

    def test_cjk_keeps_closing_quotes_brackets_and_optional_space(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=100)
        text = "彼は「これはテストです！」と言った。次の文"
        chunks = chunker.push(text)
        # Last safe boundary in window is after "と言った。"
        self.assertEqual(chunks, ["彼は「これはテストです！」と言った。"])
        self.assertEqual(chunker.pending, "次の文")

        chunker2 = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=100)
        text2 = "他说「这是一段足够长的句子。」下一句"
        chunks2 = chunker2.push(text2)
        self.assertEqual(chunks2, ["他说「这是一段足够长的句子。」"])
        self.assertEqual(chunker2.pending, "下一句")

        chunker3 = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=100)
        text3 = "第一段足够长的中文测试句子。 第二段"
        chunks3 = chunker3.push(text3)
        self.assertEqual(chunks3, ["第一段足够长的中文测试句子。 "])
        self.assertEqual(chunker3.pending, "第二段")

    def test_cjk_punctuation_ignored_inside_inline_backticks_and_fences(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=200)
        text = "查看 `第一句。第二句！第三句？` 然后继续"
        self.assertEqual(chunker.push(text), [])
        chunks = chunker.push("。结束")
        self.assertEqual(chunks, [text + "。"])
        self.assertEqual(chunker.pending, "结束")

        fence_chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=200)
        code = "```python\n# 注释一。注释二！注释三？\nx = 1\n```\n后续"
        before_close, after_close = code.split("```\n")
        self.assertEqual(fence_chunker.push(before_close), [])
        out = fence_chunker.push("```\n" + after_close)
        self.assertEqual(out, [before_close + "```\n"])
        self.assertEqual(fence_chunker.pending, "后续")

    def test_sentence_punctuation_with_closing_quotes_and_parens_before_whitespace(self) -> None:
        cases = [
            ('He said "This is completely finished." ', "Next step"),
            ("Verify the output (it matches expected.) ", "Next step"),
            ("She asked 'Does this handle quotes?' ", "Next step"),
            ("Look at that (it actually worked!) ", "Next step"),
            ("Он сказал: «Это полностью готово!» ", "Следующий шаг"),
            ("Он сказал: «Это полностью готово.» ", "Следующий шаг"),
            ("He said “This is completely finished.” ", "Next step"),
            ("She asked “Is this really working?” ", "Next step"),
            ('Nested closing works ("really done.") ', "Next step"),
            ('Tab whitespace works too ("all done.")\t', "Next step"),
        ]
        for first, rest in cases:
            with self.subTest(first=first):
                chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=200)
                chunks = chunker.push(first + rest)
                self.assertEqual(chunks, [first])
                self.assertEqual(chunker.pending, rest)

    def test_closing_quotes_non_boundaries_are_not_split(self) -> None:
        non_splitting_texts = [
            # No whitespace after closing quote
            'He said "This is completely finished."and kept going without space',
            # Bare closing guillemet / typographic quote without sentence-ending punct
            "В файле «config.yaml» хранится параметр настроек без точки",
            "The parameter “translator_url” is required for translation",
            # Abbreviation / ellipsis inside quotes or parens
            'Check the options (e.g.) and verify the defaults carefully',
            'He mentioned "Dr." Smith during the architecture review',
            'He muttered "Wait..." and kept checking the logs',
        ]
        for text in non_splitting_texts:
            with self.subTest(text=text):
                chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=200)
                self.assertEqual(chunker.push(text), [])
                self.assertEqual(chunker.pending, text)

    def test_streaming_char_by_char_across_closing_quote_boundary(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=200)
        text = 'He said "All tests pass now." Next we deploy'
        emitted: list[str] = []
        for ch in text:
            emitted.extend(chunker.push(ch))
        self.assertEqual(emitted, ['He said "All tests pass now." '])
        self.assertEqual(chunker.pending, "Next we deploy")
        emitted.extend(chunker.flush())
        self.assertEqual("".join(emitted), text)


class TestChunkSliceAndPureCode(unittest.TestCase):
    def test_chunk_slice_is_frozen_with_slots(self) -> None:
        sl = ChunkSlice(
            text="x = 1\n",
            starts_in_code_fence=True,
            ends_in_code_fence=True,
            is_pure_code=True,
        )
        self.assertEqual(sl.text, "x = 1\n")
        self.assertTrue(sl.starts_in_code_fence)
        self.assertTrue(sl.ends_in_code_fence)
        self.assertTrue(sl.is_pure_code)
        self.assertFalse(hasattr(sl, "__dict__"))
        with self.assertRaises(FrozenInstanceError):
            sl.text = "mutated"  # type: ignore[misc]

    def test_pure_code_classification_cases(self) -> None:
        cases = [
            # (text, expected_starts, expected_ends, expected_is_pure_code)
            ("Regular reasoning prose.", False, False, False),
            ("   \n\t  ", False, False, False),
            ("`inline_code_only()`", False, False, False),
            ("```python\nx = 1\n```\n", False, False, True),
            ("~~~yaml\nkey: value\n~~~\n", False, False, True),
            ("  \n```python\nx = 1\n```\n  ", False, False, True),
            ("```python\nx = 1\n```\n\n```bash\nls\n```\n", False, False, True),
            ("Check this code:\n```python\nx = 1\n```\n", False, False, False),
            ("```python\nx = 1\n```\nAfter prose.", False, False, False),
            ("```python\nx = 1\n```\nMiddle prose\n```bash\nls\n```\n", False, False, False),
            ("```python\nx = 1\n", False, True, True),
            ("Intro prose:\n```python\nx = 1\n", False, True, False),
            ("    ```python\n    indented_not_fence = 1\n", False, False, False),
        ]
        for text, exp_starts, exp_ends, exp_pure in cases:
            with self.subTest(text=text):
                chunker = ReasoningChunker(buffer_min_chars=500, buffer_max_chars=1000)
                chunker.push_slices(text)
                slices = chunker.flush_slices(reset_state=True)
                self.assertEqual(len(slices), 1)
                sl = slices[0]
                self.assertEqual(sl.text, text)
                self.assertEqual(sl.starts_in_code_fence, exp_starts)
                self.assertEqual(sl.ends_in_code_fence, exp_ends)
                self.assertEqual(sl.is_pure_code, exp_pure)

    def test_multi_chunk_fenced_code_block_slice_metadata(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=50)
        text = (
            "```python\n"
            "alpha = 'first line inside code block'\n"
            "beta = 'second line inside code block'\n"
            "gamma = 'third line inside code block'\n"
            "```\n"
        )
        slices: list[ChunkSlice] = []
        for idx in range(0, len(text), 7):
            slices.extend(chunker.push_slices(text[idx : idx + 7]))
        slices.extend(chunker.flush_slices())

        self.assertGreaterEqual(len(slices), 3)
        self.assertEqual("".join(s.text for s in slices), text)

        # First slice opens fence; middle slices stay inside; final slice closes fence.
        self.assertFalse(slices[0].starts_in_code_fence)
        self.assertTrue(slices[0].ends_in_code_fence)
        self.assertTrue(slices[0].is_pure_code)

        for mid in slices[1:-1]:
            self.assertTrue(mid.starts_in_code_fence)
            self.assertTrue(mid.ends_in_code_fence)
            self.assertTrue(mid.is_pure_code)

        self.assertTrue(slices[-1].starts_in_code_fence)
        self.assertFalse(slices[-1].ends_in_code_fence)
        self.assertTrue(slices[-1].is_pure_code)

    def test_closing_fence_followed_by_prose_is_not_pure_code(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=20, buffer_max_chars=45)
        part1 = "```python\nfirst_line = 'inside code block'\n"
        part2 = "```\nThen we analyze the result. "

        s1 = chunker.push_slices(part1)
        s1.extend(chunker.push_slices(part2))
        s1.extend(chunker.flush_slices())

        self.assertEqual("".join(s.text for s in s1), part1 + part2)
        self.assertTrue(s1[0].is_pure_code)
        self.assertTrue(s1[0].ends_in_code_fence)

        # Find the slice that contains "Then we analyze"
        prose_slices = [s for s in s1 if "Then we analyze" in s.text]
        self.assertEqual(len(prose_slices), 1)
        self.assertFalse(prose_slices[0].is_pure_code)
        self.assertFalse(prose_slices[0].ends_in_code_fence)

    def test_flush_slices_reset_state_and_empty_inputs(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=100, buffer_max_chars=200)
        self.assertEqual(chunker.push_slices(""), [])
        self.assertEqual(chunker.flush_slices(), [])

        chunker.push_slices("```python\nx = 1\n")
        slices = chunker.flush_slices(reset_state=False)
        self.assertEqual(len(slices), 1)
        self.assertFalse(slices[0].starts_in_code_fence)
        self.assertTrue(slices[0].ends_in_code_fence)
        self.assertTrue(slices[0].is_pure_code)
        self.assertTrue(chunker.in_code_fence)

        # Continuation chunk inside fence
        chunker.push_slices("y = 2\n")
        slices2 = chunker.flush_slices(reset_state=True)
        self.assertEqual(len(slices2), 1)
        self.assertTrue(slices2[0].starts_in_code_fence)
        self.assertTrue(slices2[0].ends_in_code_fence)
        self.assertTrue(slices2[0].is_pure_code)
        self.assertFalse(chunker.in_code_fence)

    def test_backward_compatible_methods_match_slices(self) -> None:
        sample = (
            "Intro sentence one. Intro sentence two.\n"
            "```python\n"
            "line_one = 'hello world'\n"
            "line_two = 'second line'\n"
            "```\n"
            "Outro sentence. "
        )
        c_slices = ReasoningChunker(buffer_min_chars=25, buffer_max_chars=60)
        c_meta = ReasoningChunker(buffer_min_chars=25, buffer_max_chars=60)
        c_plain = ReasoningChunker(buffer_min_chars=25, buffer_max_chars=60)

        out_slices: list[ChunkSlice] = []
        out_meta: list[tuple[str, bool]] = []
        out_plain: list[str] = []

        for idx in range(0, len(sample), 5):
            piece = sample[idx : idx + 5]
            out_slices.extend(c_slices.push_slices(piece, now_ms=100))
            out_meta.extend(c_meta.push_with_meta(piece, now_ms=100))
            out_plain.extend(c_plain.push(piece, now_ms=100))

        out_slices.extend(c_slices.flush_slices(reset_state=True))
        out_meta.extend(c_meta.flush_with_meta(reset_state=True))
        out_plain.extend(c_plain.flush(reset_state=True))

        self.assertEqual([(s.text, s.starts_in_code_fence) for s in out_slices], out_meta)
        self.assertEqual([s.text for s in out_slices], out_plain)

    def test_closing_fence_without_trailing_newline_closes_fence_on_hard_split_and_flush(
        self,
    ) -> None:
        fence = chr(96) * 3

        # 1) Hard-split right before '\n' when closing fence lands at buffer_max_chars
        chunker = ReasoningChunker(buffer_min_chars=10, buffer_max_chars=20)
        text = f"{fence}py\nx=12345678\n{fence}\nNow translate this prose. "
        slices = chunker.push_slices(text)
        slices.extend(chunker.flush_slices())

        self.assertEqual("".join(s.text for s in slices), text)
        self.assertFalse(chunker.in_code_fence)
        prose_slices = [s for s in slices if "Now translate" in s.text or "prose" in s.text]
        self.assertTrue(prose_slices)
        for ps in prose_slices:
            self.assertFalse(ps.starts_in_code_fence)
            self.assertFalse(ps.is_pure_code)

        # 2) Idle flush right at closing fence (no trailing '\n' yet), followed by prose
        chunker2 = ReasoningChunker(buffer_min_chars=40, buffer_max_chars=120)
        chunker2.push_slices(f"{fence}py\nx = 1\n{fence}")
        flushed = chunker2.flush_slices(reset_state=False)
        self.assertEqual(len(flushed), 1)
        self.assertTrue(flushed[0].is_pure_code)
        self.assertFalse(flushed[0].ends_in_code_fence)
        self.assertFalse(chunker2.in_code_fence)

        # Subsequent prose must NOT be treated as inside a code fence or pure code
        prose_out = chunker2.push_slices("\nNow translate this prose clearly. ")
        prose_out.extend(chunker2.flush_slices())
        self.assertEqual(len(prose_out), 1)
        self.assertFalse(prose_out[0].starts_in_code_fence)
        self.assertFalse(prose_out[0].is_pure_code)


class TestAdaptiveChunking(unittest.TestCase):
    def test_default_buffer_max_chars_is_600_and_adaptive_default_true(self) -> None:
        self.assertEqual(DEFAULT_BUFFER_MAX_CHARS, 600)
        chunker = ReasoningChunker()
        self.assertEqual(chunker.buffer_max_chars, 600)
        self.assertTrue(chunker.adaptive_chunking)
        self.assertIsNone(chunker.ewma_rate)
        self.assertEqual(chunker.chunks_emitted, 0)

    def test_chunk_0_uses_base_min_even_with_fast_rate_and_high_latency(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        # Stream 100 chars over 200ms (0.5 chars/ms) without yet reaching 120 chars.
        chunker.push("A" * 10, now_ms=0.0)
        for step in range(1, 10):
            self.assertEqual(
                chunker.push("a" * 10, now_ms=step * 25.0, translator_latency_ms=600.0),
                [],
            )
        # Rate is now established (>=200ms elapsed), yet Chunk 0 has NOT emitted.
        self.assertIsNotNone(chunker.ewma_rate)
        self.assertEqual(chunker.chunks_emitted, 0)
        self.assertEqual(chunker.effective_min_chars(translator_latency_ms=600.0), 120)

        # Reaching 120 chars + sentence boundary emits Chunk 0 immediately (0ms TTFC penalty).
        emitted = chunker.push(" " + "b" * 25 + ". Next", now_ms=250.0, translator_latency_ms=600.0)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(chunker.chunks_emitted, 1)
        self.assertGreater(chunker.effective_min_chars(translator_latency_ms=600.0), 120)

    def test_synchronous_pushes_stay_deterministic_below_200ms_window(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=30, buffer_max_chars=300)
        s1 = "First complete sentence with enough chars. "
        s2 = "Second complete sentence with enough chars. "
        out1 = chunker.push(s1, now_ms=100.0, translator_latency_ms=500.0)
        out2 = chunker.push(s2, now_ms=100.0, translator_latency_ms=500.0)
        self.assertEqual(out1, [s1])
        self.assertEqual(out2, [s2])
        self.assertIsNone(chunker.ewma_rate)
        self.assertEqual(chunker.chunks_emitted, 2)
        self.assertEqual(chunker.effective_min_chars(translator_latency_ms=500.0), 30)

    def test_progressive_ramp_and_littles_law_fast_vs_slow_clocks(self) -> None:
        # 1. Fast producer: 600 chars/s = 0.6 chars/ms
        fast = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        fast.push("S" * 120 + ". ", now_ms=0.0)  # Chunk 0 emitted, anchors window at t=0
        self.assertEqual(fast.chunks_emitted, 1)
        # Feed 120 chars over 200ms -> sample_rate = 120/200 = 0.6 chars/ms
        fast.push("x" * 120, now_ms=200.0)
        assert fast.ewma_rate is not None
        self.assertAlmostEqual(fast.ewma_rate, 0.6, places=4)

        # Without translator latency: progressive ramp 1.5x -> 2.0x -> 2.5x -> 2.5x
        self.assertEqual(fast.effective_min_chars(None), 180)
        fast._chunks_emitted = 2
        self.assertEqual(fast.effective_min_chars(None), 240)
        fast._chunks_emitted = 3
        self.assertEqual(fast.effective_min_chars(None), 300)
        fast._chunks_emitted = 4
        self.assertEqual(fast.effective_min_chars(None), 300)

        # With translator latency: Little's Law = 1.2 * 0.6 * 500 = 360
        fast._chunks_emitted = 1
        self.assertEqual(fast.effective_min_chars(500.0), 360)
        # Very high latency clamps to soft_cap = int(0.75 * 600) = 450
        self.assertEqual(fast.effective_min_chars(1000.0), 450)

        # 2. Slow producer: 50 chars/s = 0.05 chars/ms
        slow = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        slow.push("S" * 120 + ". ", now_ms=0.0)
        slow.push("y" * 10, now_ms=200.0)  # 10 / 200 = 0.05 chars/ms
        assert slow.ewma_rate is not None
        self.assertAlmostEqual(slow.ewma_rate, 0.05, places=4)
        # ramp_target = min(180, 0.05 * 1800 = 90) = 90; little_target = 1.2 * 0.05 * 450 = 27
        # -> clamps to base_min (120) so slow models add 0ms latency!
        self.assertEqual(slow.effective_min_chars(450.0), 120)

        # 3. End-to-end streaming comparison: fast clock produces fewer, larger chunks than slow clock
        sentences = [f"Sentence number {i:02d} explains a concrete reasoning step clearly. " for i in range(18)]
        full_text = "".join(sentences)

        fast_c = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        slow_c = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        fast_out: list[str] = []
        slow_out: list[str] = []
        t_fast = 0.0
        t_slow = 0.0
        for idx in range(0, len(full_text), 12):
            piece = full_text[idx : idx + 12]
            # Fast: 12 chars / 20ms = 600 chars/s; Slow: 12 chars / 240ms = 50 chars/s
            fast_out.extend(fast_c.push(piece, now_ms=t_fast, translator_latency_ms=500.0))
            slow_out.extend(slow_c.push(piece, now_ms=t_slow, translator_latency_ms=500.0))
            t_fast += 20.0
            t_slow += 240.0
        fast_out.extend(fast_c.flush())
        slow_out.extend(slow_c.flush())

        self.assertEqual("".join(fast_out), full_text)
        self.assertEqual("".join(slow_out), full_text)
        self.assertLess(len(fast_out), len(slow_out))
        for ch in fast_out:
            self.assertLessEqual(len(ch), 600)

    def test_idle_gap_over_2000ms_is_ignored_and_ewma_updates_smoothly(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        chunker.push("A" * 120 + ". ", now_ms=0.0)
        # First window: 120 chars / 200ms = 0.6 chars/ms
        chunker.push("b" * 120, now_ms=200.0)
        assert chunker.ewma_rate is not None
        self.assertAlmostEqual(chunker.ewma_rate, 0.6, places=4)

        # Simulate a 3000ms thinking pause (> 2000ms) -> must NOT pollute ewma_rate!
        chunker.push("c" * 10, now_ms=3200.0)
        self.assertAlmostEqual(chunker.ewma_rate, 0.6, places=4)

        # Subsequent valid 200ms window at 1.0 chars/ms updates via 0.3 * 1.0 + 0.7 * 0.6 = 0.72
        chunker.push("d" * 200, now_ms=3400.0)
        self.assertAlmostEqual(chunker.ewma_rate, 0.72, places=4)

    def test_adaptive_chunking_false_disables_dynamic_threshold(self) -> None:
        chunker = ReasoningChunker(
            buffer_min_chars=120,
            buffer_max_chars=600,
            adaptive_chunking=False,
        )
        chunker.push("A" * 120 + ". ", now_ms=0.0)
        chunker.push("b" * 120, now_ms=200.0)
        self.assertEqual(chunker.chunks_emitted, 1)
        self.assertIsNotNone(chunker.ewma_rate)
        self.assertEqual(chunker.effective_min_chars(translator_latency_ms=800.0), 120)

    def test_reset_clears_rate_and_chunks_emitted(self) -> None:
        chunker = ReasoningChunker(buffer_min_chars=120, buffer_max_chars=600)
        chunker.push("A" * 120 + ". ", now_ms=0.0)
        chunker.push("b" * 120, now_ms=200.0)
        self.assertIsNotNone(chunker.ewma_rate)
        self.assertEqual(chunker.chunks_emitted, 1)
        self.assertGreater(chunker.effective_min_chars(500.0), 120)

        chunker.reset()
        self.assertIsNone(chunker.ewma_rate)
        self.assertEqual(chunker.chunks_emitted, 0)
        self.assertEqual(chunker.effective_min_chars(500.0), 120)


if __name__ == "__main__":
    unittest.main()
