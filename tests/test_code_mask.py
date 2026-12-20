"""Unit tests for thinking_to.code_mask."""

from __future__ import annotations

import pathlib
import unittest

from thinking_to.code_mask import (
    KEEP_TAG,
    has_translatable_prose,
    protect_for_xml,
    restore_from_xml,
)

BT = chr(96)
FENCE = BT * 3


class TestScannerSafety(unittest.TestCase):
    def test_code_mask_source_contains_no_raw_backticks(self) -> None:
        src_path = (
            pathlib.Path(__file__).resolve().parents[1]
            / "thinking_to"
            / "code_mask.py"
        )
        source = src_path.read_text(encoding="utf-8")
        self.assertNotIn(BT, source)
        self.assertEqual(KEEP_TAG, "keep")


class TestFencedCodeBlocks(unittest.TestCase):
    def test_backtick_fenced_code_block_protected_verbatim(self) -> None:
        code = (
            f"{FENCE}python\n"
            'def check(a: list[int]) -> bool:\n'
            '    return len(a) > 0 and "<keep>K0</keep>" != "a & b"\n'
            f"{FENCE}\n"
        )
        text = f"First check:\n{code}Then continue."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, "First check:\n<keep>K0</keep>Then continue.")
        self.assertEqual(placeholders, [code])
        self.assertTrue(has_translatable_prose(masked, placeholders))
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_tilde_and_indented_fences_and_nested_fence_lengths(self) -> None:
        outer = (
            f"   {BT * 4}markdown\n"
            f"{FENCE}python\n"
            "x = 1 < 2\n"
            f"{FENCE}\n"
            f"  {BT * 4}\n"
        )
        tilde_block = "  ~~~bash\necho 'a & b'\n~~~\n"
        text = f"Intro\n{outer}Middle\n{tilde_block}Outro"
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            masked,
            "Intro\n<keep>K0</keep>Middle\n<keep>K1</keep>Outro",
        )
        self.assertEqual(placeholders, [outer, tilde_block])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_unclosed_fenced_code_block_extends_to_eof(self) -> None:
        code = f"{FENCE}rust\nfn main() {{\n    println!(\"a & b\");\n}}"
        text = f"Code:\n{code}"
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, "Code:\n<keep>K0</keep>")
        self.assertEqual(placeholders, [code])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_starts_in_code_fence_closed_with_trailing_prose(self) -> None:
        text = f"    return x < y\n  {FENCE}  \r\nNow explain <T> & more."
        masked, placeholders = protect_for_xml(text, starts_in_code_fence=True)

        self.assertEqual(
            masked,
            "<keep>K0</keep>Now explain &lt;T&gt; &amp; more.",
        )
        self.assertEqual(placeholders, [f"    return x < y\n  {FENCE}  \r\n"])
        self.assertTrue(has_translatable_prose(masked, placeholders))
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_starts_in_code_fence_closed_with_tilde_and_new_fence_after(self) -> None:
        part0 = "x = 1\n~~~\n"
        part1 = f"{FENCE}py\ny = 2\n{FENCE}\n"
        text = f"{part0}{part1}After"
        masked, placeholders = protect_for_xml(text, starts_in_code_fence=True)

        self.assertEqual(masked, "<keep>K0</keep><keep>K1</keep>After")
        self.assertEqual(placeholders, [part0, part1])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_starts_in_code_fence_unclosed_protects_entire_text(self) -> None:
        text = f"    {FENCE}\nstill inside fence\n{FENCE}python\nx = 1 & 2"
        masked, placeholders = protect_for_xml(text, starts_in_code_fence=True)

        self.assertEqual(masked, "<keep>K0</keep>")
        self.assertEqual(placeholders, [text])
        self.assertFalse(has_translatable_prose(masked, placeholders))
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_starts_in_code_fence_empty_text(self) -> None:
        masked, placeholders = protect_for_xml("", starts_in_code_fence=True)
        self.assertEqual(masked, "")
        self.assertEqual(placeholders, [])
        self.assertFalse(has_translatable_prose(masked, placeholders))

    def test_starts_in_code_fence_closed_at_eof_without_newline(self) -> None:
        text = f"    {FENCE}\nline2\n{FENCE}  "
        masked, placeholders = protect_for_xml(text, starts_in_code_fence=True)
        self.assertEqual(masked, "<keep>K0</keep>")
        self.assertEqual(placeholders, [text])
        self.assertFalse(has_translatable_prose(masked, placeholders))

    def test_four_space_indented_fence_is_not_a_fenced_code_block(self) -> None:
        text = f"    {FENCE}\nnot a fence\n    {FENCE}"
        masked, placeholders = protect_for_xml(text)
        # Not a fenced block; the two 3-backtick runs match as an inline span.
        self.assertEqual(masked, "    <keep>K0</keep>")
        self.assertEqual(placeholders, [f"{FENCE}\nnot a fence\n    {FENCE}"])
        self.assertEqual(restore_from_xml(masked, placeholders), text)


class TestInlineBackticks(unittest.TestCase):
    def test_single_and_multi_backtick_spans(self) -> None:
        single = f"{BT}foo_bar & <T>{BT}"
        double = f"{BT * 2}nested {BT}tick{BT} here{BT * 2}"
        text = f"Use {single} and {double} safely."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, "Use <keep>K0</keep> and <keep>K1</keep> safely.")
        self.assertEqual(placeholders, [single, double])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_inline_triple_backtick_at_line_start_not_treated_as_fence(self) -> None:
        span = f"{FENCE}inline_code{FENCE}"
        text = f"{span} is inline."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, "<keep>K0</keep> is inline.")
        self.assertEqual(placeholders, [span])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_unclosed_backtick_does_not_swallow_past_blank_line(self) -> None:
        closed = f"{BT}real_code{BT}"
        text = f"Paragraph with {BT}stray tick.\n\nSecond paragraph with {closed}."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            masked,
            f"Paragraph with {BT}stray tick.\n\nSecond paragraph with <keep>K0</keep>.",
        )
        self.assertEqual(placeholders, [closed])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_unclosed_backtick_with_crlf_and_spaces_blank_line(self) -> None:
        closed = f"{BT}ok{BT}"
        text = f"Line 1 {BT}oops\r\n   \r\nLine 2 {closed}"
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(placeholders, [closed])
        self.assertIn("Line 2 <keep>K0</keep>", masked)
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_inline_backtick_can_span_single_newline(self) -> None:
        span = f"{BT}line1\nline2{BT}"
        text = f"Check {span} next."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, "Check <keep>K0</keep> next.")
        self.assertEqual(placeholders, [span])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_unclosed_multi_backtick_does_not_corrupt_following_single_span(self) -> None:
        real = f"{BT}real_fn{BT}"
        text = f"Prefix {BT * 2}unclosed then {real} end."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(masked, f"Prefix {BT * 2}unclosed then <keep>K0</keep> end.")
        self.assertEqual(placeholders, [real])
        self.assertEqual(restore_from_xml(masked, placeholders), text)


class TestUrlsAndPaths(unittest.TestCase):
    def test_urls_trim_sentence_punctuation_and_preserve_balanced_parens(self) -> None:
        text = (
            "See https://example.com/docs?a=1&b=2. "
            "Also (http://localhost:8080/v1), "
            "[wiki](https://en.wikipedia.org/wiki/Python_(programming_language)), "
            "www.example.org/test: and www.foo.co.uk/bar;"
        )
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            placeholders,
            [
                "https://example.com/docs?a=1&b=2",
                "http://localhost:8080/v1",
                "https://en.wikipedia.org/wiki/Python_(programming_language)",
                "www.example.org/test",
                "www.foo.co.uk/bar",
            ],
        )
        self.assertEqual(
            masked,
            "See <keep>K0</keep>. "
            "Also (<keep>K1</keep>), "
            "[wiki](<keep>K2</keep>), "
            "<keep>K3</keep>: and <keep>K4</keep>;",
        )
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_windows_paths_protected_with_punctuation_trimmed(self) -> None:
        text = (
            r"Open C:\Users\Erik\project\app.py. "
            r"Check (D:\Logs\a&b\out.log), "
            r'"E:\Data\file.json": done.'
        )
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            placeholders,
            [
                r"C:\Users\Erik\project\app.py",
                r"D:\Logs\a&b\out.log",
                r"E:\Data\file.json",
            ],
        )
        self.assertEqual(
            masked,
            'Open <keep>K0</keep>. Check (<keep>K1</keep>), "<keep>K2</keep>": done.',
        )
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_posix_paths_protected_and_prose_slashes_not_masked(self) -> None:
        text = (
            "Check /etc/hosts, (/usr/local/bin/python), ./foo/bar.py, "
            "~/config.yaml, and thinking_to/code_mask.py. "
            "Use and/or with HTTP/1.1, TLS/1.3, yes/no, read/write/execute, "
            "2026/12/20, and /thinking-to command."
        )
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            placeholders,
            [
                "/etc/hosts",
                "/usr/local/bin/python",
                "./foo/bar.py",
                "~/config.yaml",
                "thinking_to/code_mask.py",
            ],
        )
        self.assertIn("and/or", masked)
        self.assertIn("HTTP/1.1", masked)
        self.assertIn("TLS/1.3", masked)
        self.assertIn("yes/no", masked)
        self.assertIn("read/write/execute", masked)
        self.assertIn("2026/12/20", masked)
        self.assertIn("/thinking-to", masked)
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_posix_path_at_string_start_and_in_brackets(self) -> None:
        text = "/etc/hosts and [/var/log/syslog] and '../parent/app.sh'"
        masked, placeholders = protect_for_xml(text)
        self.assertEqual(
            placeholders,
            ["/etc/hosts", "/var/log/syslog", "../parent/app.sh"],
        )
        self.assertEqual(
            masked,
            "<keep>K0</keep> and [<keep>K1</keep>] and '<keep>K2</keep>'",
        )
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_precedence_and_non_path_false_positives(self) -> None:
        inline_url = f"{BT}https://example.com/a /etc/hosts{BT}"
        text = (
            f"Inside {inline_url}, URL https://example.com/usr/local/bin/python, "
            "paths /README.md /var/log/ ./run ~/bin ~/.hermes/config.yaml .github/workflows/ci.yml, "
            "and non-paths: nothttps://x.com foo.www.a.b http:// www. www... "
            r"fooC:\bar C:\. //comment/here e.g./i.e. foo/bar a/b.1."
        )
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            placeholders,
            [
                inline_url,
                "https://example.com/usr/local/bin/python",
                "/README.md",
                "/var/log/",
                "./run",
                "~/bin",
                "~/.hermes/config.yaml",
                ".github/workflows/ci.yml",
            ],
        )
        for prose_token in (
            "nothttps://x.com",
            "foo.www.a.b",
            "http://",
            "www.",
            "www...",
            r"fooC:\bar",
            r"C:\.",
            "//comment/here",
            "e.g./i.e.",
            "foo/bar",
            "a/b.1.",
        ):
            self.assertIn(prose_token, masked)
        self.assertEqual(restore_from_xml(masked, placeholders), text)


class TestEscapingAndMultilingualRoundTrips(unittest.TestCase):
    def test_xml_special_chars_in_both_prose_and_code(self) -> None:
        code = f"{BT}a < b && c > d &amp; <keep>K0</keep>{BT}"
        text = f"Compare x < y & z > 0 with literal <keep>K0</keep> and {code}."
        masked, placeholders = protect_for_xml(text)

        self.assertEqual(
            masked,
            "Compare x &lt; y &amp; z &gt; 0 with literal "
            "&lt;keep&gt;K0&lt;/keep&gt; and <keep>K0</keep>.",
        )
        self.assertEqual(placeholders, [code])
        self.assertEqual(restore_from_xml(masked, placeholders), text)

    def test_round_trip_russian_estonian_finnish_with_reordered_placeholders(self) -> None:
        src = (
            f"Copy {BT}foo_bar{BT} from /etc/hosts to C:\\Temp\\out.txt "
            "when x < y & z > 0."
        )
        masked, placeholders = protect_for_xml(src)
        self.assertEqual(
            placeholders,
            [f"{BT}foo_bar{BT}", "/etc/hosts", r"C:\Temp\out.txt"],
        )

        # Simulate DeepL translations in Russian, Estonian, and Finnish with
        # reordered placeholders, case/whitespace variations, and XML entities.
        cases = [
            (
                "Скопируйте <keep>K0</keep> в <KEEP> K2 </KEEP> из <keep>k1</keep>, "
                "когда x &lt; y &amp; z &gt; 0.",
                f"Скопируйте {BT}foo_bar{BT} в C:\\Temp\\out.txt из /etc/hosts, "
                "когда x < y & z > 0.",
            ),
            (
                "Kopeeri <keep>K0</keep> failist <keep>K1</keep> asukohta <keep>K2</keep>, "
                "kui x &lt; y &amp; z &gt; 0.",
                f"Kopeeri {BT}foo_bar{BT} failist /etc/hosts asukohta C:\\Temp\\out.txt, "
                "kui x < y & z > 0.",
            ),
            (
                "Kopioi <keep>K0</keep> kohteeseen <keep>K2</keep> tiedostosta <keep>K1</keep>, "
                "kun x &lt; y &amp; z &gt; 0 &quot;ok&quot;.",
                f'Kopioi {BT}foo_bar{BT} kohteeseen C:\\Temp\\out.txt tiedostosta /etc/hosts, '
                'kun x < y & z > 0 "ok".',
            ),
        ]
        for translated_xml, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(restore_from_xml(translated_xml, placeholders), expected)

    def test_restore_never_unescapes_entities_inside_placeholders(self) -> None:
        raw_code = f"{BT}&amp; &lt;T&gt; &quot;quoted&quot; \\n\\t{BT}"
        masked, placeholders = protect_for_xml(f"Use {raw_code} &amp; verify")
        # Simulate DeepL returning &amp;amp; for prose "&amp;" and leaving <keep>K0</keep>.
        restored = restore_from_xml(masked, placeholders)
        self.assertEqual(restored, f"Use {raw_code} &amp; verify")


class TestRestoreValidation(unittest.TestCase):
    def test_missing_placeholder_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing.*K1"):
            restore_from_xml("Only <keep>K0</keep> here.", ["a", "b"])

    def test_duplicate_placeholder_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate.*K0"):
            restore_from_xml("<keep>K0</keep> and <keep>K0</keep>", ["a"])

    def test_out_of_range_placeholder_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Out-of-range.*K2"):
            restore_from_xml("<keep>K0</keep> <keep>K2</keep>", ["a", "b"])

    def test_placeholder_when_none_expected_raises_value_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Out-of-range.*K0"):
            restore_from_xml("Unexpected <keep>K0</keep>", [])

    def test_empty_placeholders_restores_and_unescapes_prose(self) -> None:
        self.assertEqual(
            restore_from_xml("a &lt; b &amp; c &gt; d", []),
            "a < b & c > d",
        )


class TestHasTranslatableProse(unittest.TestCase):
    def test_returns_false_for_only_keep_tags_and_whitespace(self) -> None:
        for text in (
            "",
            "   \n\t  ",
            f"{FENCE}py\nx = 1\n{FENCE}",
            f"  {BT}code_a{BT}   \n  {BT}code_b{BT}  ",
            "https://example.com\n/etc/hosts\n" + r"C:\Users\me\a.py",
        ):
            with self.subTest(text=text):
                masked, placeholders = protect_for_xml(text)
                self.assertFalse(has_translatable_prose(masked, placeholders))

    def test_returns_true_when_any_prose_remains(self) -> None:
        for text in (
            "Hello world",
            f"{BT}code{BT} explained",
            "<keep>K0</keep>",
            f"{FENCE}py\nx = 1\n{FENCE}\nDone.",
        ):
            with self.subTest(text=text):
                masked, placeholders = protect_for_xml(text)
                self.assertTrue(has_translatable_prose(masked, placeholders))


if __name__ == "__main__":
    unittest.main()
