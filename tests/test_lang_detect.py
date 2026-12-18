"""Unit tests for thinking_to.lang_detect."""

from __future__ import annotations

import unittest

from thinking_to.lang_detect import (
    DEFAULT_MIN_LETTERS,
    DEFAULT_SKIP_RATIO,
    detect_target_language,
    is_already_target_language,
    resolve_target_script,
    strip_non_prose,
)


class TestResolveTargetScript(unittest.TestCase):
    def test_common_language_mappings(self) -> None:
        self.assertEqual(resolve_target_script("ru"), "cyrillic")
        self.assertEqual(resolve_target_script("ru-RU"), "cyrillic")
        self.assertEqual(resolve_target_script("uk"), "cyrillic")
        self.assertEqual(resolve_target_script("bg"), "cyrillic")
        self.assertEqual(resolve_target_script("en"), "latin")
        self.assertEqual(resolve_target_script("en_US"), "latin")
        self.assertEqual(resolve_target_script("de"), "latin")
        self.assertEqual(resolve_target_script("fr"), "latin")
        self.assertEqual(resolve_target_script("es"), "latin")
        self.assertEqual(resolve_target_script("zh-CN"), "cjk")
        self.assertEqual(resolve_target_script("ja"), "japanese")
        self.assertEqual(resolve_target_script("ko"), "hangul")
        self.assertEqual(resolve_target_script("ar"), "arabic")
        self.assertEqual(resolve_target_script("he"), "hebrew")
        self.assertEqual(resolve_target_script("el"), "greek")
        self.assertEqual(resolve_target_script("hi"), "devanagari")
        self.assertEqual(resolve_target_script("th"), "thai")
        self.assertEqual(resolve_target_script("xx-unknown"), "unknown")
        self.assertEqual(resolve_target_script(""), "unknown")


class TestStripNonProse(unittest.TestCase):
    def test_strips_fenced_and_inline_code(self) -> None:
        text = (
            "Проверим `ReasoningChunker.push` и блок:\n"
            "```python\n"
            "def translate_chunk(value: str) -> str:\n"
            "    return value\n"
            "```\n"
            "Затем продолжим."
        )
        stripped = strip_non_prose(text)
        self.assertNotIn("ReasoningChunker", stripped)
        self.assertNotIn("translate_chunk", stripped)
        self.assertIn("Проверим", stripped)
        self.assertIn("Затем продолжим.", stripped)

    def test_strips_tilde_and_unclosed_fences(self) -> None:
        text = "Начало размышления.\n~~~bash\necho hello world\n"
        stripped = strip_non_prose(text)
        self.assertNotIn("echo", stripped)
        self.assertIn("Начало размышления.", stripped)

    def test_strips_windows_posix_paths_and_urls(self) -> None:
        text = (
            r"Open C:\Java\go\thinking_to\plan.md and /usr/local/bin/python3, "
            r"plus \\fileserver\share\notes.txt, ~/.hermes/config.yaml, "
            "and https://example.com/docs/api?v=1&lang=en for details."
        )
        stripped = strip_non_prose(text)
        self.assertNotIn("Java", stripped)
        self.assertNotIn("python3", stripped)
        self.assertNotIn("fileserver", stripped)
        self.assertNotIn("hermes", stripped)
        self.assertNotIn("example", stripped)
        self.assertIn("Open", stripped)
        self.assertIn("for details.", stripped)

    def test_preserves_prose_slashes(self) -> None:
        text = "We should check input/output and true/false values carefully."
        stripped = strip_non_prose(text)
        self.assertIn("input/output", stripped)
        self.assertIn("true/false", stripped)


class TestDetectTargetLanguage(unittest.TestCase):
    def test_russian_prose_with_code_and_paths_is_skipped(self) -> None:
        text = (
            r"Сначала откроем C:\Java\go\thinking_to\AGENTS.md и посмотрим "
            "на функцию `detect_target_language` в /home/dev/thinking_to/lang_detect.py.\n"
            "```python\n"
            "english_identifier_one = 'hello world from code'\n"
            "english_identifier_two = 'more code letters'\n"
            "```\n"
            "Затем сравним порог."
        )
        result = detect_target_language(text, target_language="ru")
        self.assertTrue(result.already_target)
        self.assertEqual(result.script, "cyrillic")
        self.assertGreaterEqual(result.ratio, DEFAULT_SKIP_RATIO)
        self.assertEqual(result.reason, "target_script_ratio")

    def test_english_prose_with_paths_needs_translation(self) -> None:
        text = (
            r"Let us inspect C:\Java\go\thinking_to\plan.md and check "
            "how /home/user/project/chunker.py buffers streaming deltas."
        )
        result = detect_target_language(text, target_language="ru")
        self.assertFalse(result.already_target)
        self.assertEqual(result.ratio, 0.0)
        self.assertGreaterEqual(result.total_letters, DEFAULT_MIN_LETTERS)
        self.assertEqual(result.reason, "needs_translation")

    def test_english_prose_with_russian_inside_code_block_still_needs_translation(self) -> None:
        text = (
            "We need to inspect the function output and verify all edge cases:\n"
            "```python\n"
            "# Очень длинный русский комментарий внутри кода, который нельзя учитывать\n"
            "message = 'Привет мир из тестового блока кода'\n"
            "```\n"
            "After checking the implementation, we will update the documentation."
        )
        result = detect_target_language(text, target_language="ru")
        self.assertFalse(result.already_target)
        self.assertEqual(result.ratio, 0.0)
        self.assertEqual(result.reason, "needs_translation")

    def test_below_min_letters_skips_translation(self) -> None:
        for sample in (
            "",
            "   \n\t ",
            "123456.7890!",
            r"C:\Java\go\thinking_to\plan.md /usr/bin/python `foo_bar_baz`",
            "https://example.com/some/very/long/path/with/many/letters",
            "OK. Check:",
        ):
            with self.subTest(sample=sample):
                result = detect_target_language(sample, target_language="ru")
                self.assertTrue(result.already_target)
                self.assertLess(result.total_letters, DEFAULT_MIN_LETTERS)
                self.assertEqual(result.reason, "below_min_letters")

    def test_ratio_threshold_boundary(self) -> None:
        # 7 Cyrillic + 13 Latin = 20 letters -> 0.35 exactly
        exact = "Абвгдеж abcdefghijklm"
        res_exact = detect_target_language(exact, target_language="ru")
        self.assertEqual(res_exact.total_letters, 20)
        self.assertEqual(res_exact.target_letters, 7)
        self.assertAlmostEqual(res_exact.ratio, 0.35)
        self.assertTrue(res_exact.already_target)

        # 6 Cyrillic + 14 Latin = 20 letters -> 0.30 < 0.35
        below = "Абвгде abcdefghijklmN"
        res_below = detect_target_language(below, target_language="ru")
        self.assertEqual(res_below.total_letters, 20)
        self.assertEqual(res_below.target_letters, 6)
        self.assertAlmostEqual(res_below.ratio, 0.30)
        self.assertFalse(res_below.already_target)

    def test_other_target_languages(self) -> None:
        self.assertTrue(
            is_already_target_language(
                "Let us examine the streaming buffer implementation.",
                target_language="en",
            )
        )
        self.assertFalse(
            is_already_target_language(
                "Давайте проверим реализацию потокового буфера.",
                target_language="en",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "Давайте перевіримо роботу потокового буфера перекладу.",
                target_language="uk",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "我们需要检查流式缓冲区和语言检测模块的边界条件。",
                target_language="zh-CN",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "ストリーミングバッファの境界条件とコードブロックの扱いをテストします。",
                target_language="ja",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "스트리밍 버퍼와 코드 블록 처리 로직을 자세히 확인해야 합니다.",
                target_language="ko",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "نحتاج إلى فحص المخزن المؤقت والتحقق من جميع الحالات الحدية بدقة.",
                target_language="ar",
            )
        )
        self.assertTrue(
            is_already_target_language(
                "אנחנו צריכים לבדוק את החוצץ ואת טיפול בלוקי הקוד בקפידה רבה.",
                target_language="he",
            )
        )

    def test_unknown_target_language_needs_translation_when_long(self) -> None:
        res = detect_target_language(
            "This sentence has plenty of alphabetic characters to translate.",
            target_language="zz",
        )
        self.assertFalse(res.already_target)
        self.assertEqual(res.script, "unknown")
        self.assertEqual(res.reason, "unsupported_script")

    def test_custom_thresholds(self) -> None:
        text = "Привет мир and hello world today"
        self.assertFalse(
            is_already_target_language(
                text,
                target_language="ru",
                skip_if_target_script_ratio=0.80,
            )
        )
        self.assertFalse(
            is_already_target_language(
                "Short",
                target_language="ru",
                min_letters=1,
            )
        )


if __name__ == "__main__":
    unittest.main()
