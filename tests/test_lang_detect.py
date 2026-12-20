"""Unit tests for thinking_to.lang_detect."""

from __future__ import annotations

import inspect
import re
import unittest

from thinking_to import lang_detect
from thinking_to.lang_detect import (
    LANGUAGE_ALIASES,
    detect_user_language,
    extract_user_text,
    normalize_language_input,
    primary_lang,
    strip_code_spans,
)


class TestLanguageNormalization(unittest.TestCase):
    def test_primary_lang(self) -> None:
        self.assertEqual(primary_lang("ru"), "ru")
        self.assertEqual(primary_lang("  EN  "), "en")
        self.assertEqual(primary_lang("pt_BR"), "pt")
        self.assertEqual(primary_lang("zh-Hans-CN"), "zh")
        self.assertEqual(primary_lang("uk-UA"), "uk")
        self.assertEqual(primary_lang(""), "")

    def test_language_aliases_cover_common_names(self) -> None:
        expected = {
            "russian": "ru",
            "русский": "ru",
            "english": "en",
            "ukrainian": "uk",
            "українська": "uk",
            "belarusian": "be",
            "беларуская": "be",
            "bulgarian": "bg",
            "български": "bg",
            "serbian": "sr",
            "српски": "sr",
            "deutsch": "de",
            "français": "fr",
            "español": "es",
            "estonian": "et",
            "eesti": "et",
            "эстонский": "et",
            "finnish": "fi",
            "suomi": "fi",
            "финский": "fi",
            "中文": "zh",
            "日本語": "ja",
            "한국어": "ko",
        }
        for alias, code in expected.items():
            self.assertEqual(LANGUAGE_ALIASES.get(alias), code)

    def test_normalize_language_input_valid(self) -> None:
        cases = [
            ("ru", "ru"),
            ("  EN  ", "en"),
            ("Ukrainian", "uk"),
            ("українська", "uk"),
            ("русский", "ru"),
            ("Беларуская", "be"),
            ("Български", "bg"),
            ("Српски", "sr"),
            ("Deutsch", "de"),
            ("Estonian", "et"),
            ("Eesti", "et"),
            ("Эстонский", "et"),
            ("Finnish", "fi"),
            ("Suomi", "fi"),
            ("Финский", "fi"),
            ("pt_BR", "pt-br"),
            ("zh-Hans", "zh-hans"),
            ("日本語", "ja"),
        ]
        for raw, expected in cases:
            code, err = normalize_language_input(raw)
            self.assertIsNone(err, f"Unexpected error for {raw!r}: {err}")
            self.assertEqual(code, expected)

    def test_normalize_language_input_invalid(self) -> None:
        for bad in ("", "   ", None):
            code, err = normalize_language_input(bad)
            self.assertIsNone(code)
            self.assertIsNotNone(err)
            assert err is not None
            self.assertIn("empty", err.lower())

        for bad in ("not valid lang!", "???", "123", "a", "toolong", "en-subtagtoolong"):
            code, err = normalize_language_input(bad)
            self.assertIsNone(code, f"Expected None for {bad!r}, got {code!r}")
            self.assertIsNotNone(err)


class TestTextExtractionAndCodeStripping(unittest.TestCase):
    def test_strip_code_spans_inline_and_fenced(self) -> None:
        bt = chr(96)
        inline = f"Check {bt}def foo(): return 1{bt} please"
        self.assertEqual(strip_code_spans(inline).split(), ["Check", "please"])

        double_inline = f"Use {bt * 2}nested {bt}tick{bt} code{bt * 2} here"
        self.assertEqual(strip_code_spans(double_inline).split(), ["Use", "here"])

        fenced = f"Intro\n{bt * 3}python\ndef bar():\n    return 2\n{bt * 3}\nOutro"
        self.assertEqual(strip_code_spans(fenced).split(), ["Intro", "Outro"])

        nested_fence = (
            f"Before\n{bt * 4}md\n{bt * 3}python\nx = 1\n{bt * 3}\n{bt * 4}\nAfter"
        )
        self.assertEqual(strip_code_spans(nested_fence).split(), ["Before", "After"])

        plain = "No code spans in this sentence."
        self.assertEqual(strip_code_spans(plain), plain)

    def test_module_has_no_backtick_in_regexes(self) -> None:
        bt = chr(96)
        for name, value in vars(lang_detect).items():
            if isinstance(value, re.Pattern):
                self.assertNotIn(bt, value.pattern, f"Regex {name} contains raw backtick")
        source = inspect.getsource(lang_detect.strip_code_spans)
        self.assertNotIn(bt, source)

    def test_extract_user_text(self) -> None:
        self.assertEqual(extract_user_text("hello world"), "hello world")
        self.assertEqual(
            extract_user_text(
                [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                    {"type": "text", "text": "First line"},
                    "Second line",
                    {"type": "text", "text": ""},
                    {"type": "other", "text": "ignored"},
                    123,
                ]
            ),
            "First line\nSecond line",
        )
        self.assertEqual(extract_user_text(None), "")
        self.assertEqual(extract_user_text({"type": "text", "text": "not a list"}), "")


class TestDetectUserLanguage(unittest.TestCase):
    def test_ignores_short_code_url_path_and_ambiguous_messages(self) -> None:
        bt = chr(96)
        ambiguous = (
            "",
            "   ",
            "ok",
            "yes",
            "12345",
            "https://example.com/some/very/long/path",
            "www.example.org/docs/reference",
            "C:\\Users\\test\\project\\main.py",
            "/usr/local/bin/python3",
            f"{bt}def explain_how_the_parser_works(value): return value{bt}",
            f"{bt * 3}python\ndef foo(x):\n    return x + 1\n{bt * 3}\nfix",
            "fix bug",
            "tests fail, see error",
            "Ок",
            "Да",
            "Тест",
        )
        for msg in ambiguous:
            self.assertIsNone(
                detect_user_language(msg),
                f"Expected None for ambiguous message {msg!r}",
            )

    def test_russian_detection(self) -> None:
        bt = chr(96)
        cases = (
            f"Исправь, пожалуйста, ошибку в этом файле {bt}app.py{bt}.",
            "Объясни, как работает эта функция и проверь тесты.",
            "Помоги разобраться с проблемой в парсере.",
            "Привет, можешь посмотреть логи?",
            # Generic Cyrillic fallback (>= 6 Cyrillic chars, no competing signals)
            "Анализ архитектуры базы",
            "Тестирование парсера",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "ru", f"Failed on {msg!r}")

    def test_ukrainian_detection(self) -> None:
        cases = (
            "Перевір, будь ласка, цей файл і поясни що потрібно змінити.",
            # uk_score >= 1 and ru_score == 0 without exclusive chars
            "Зроби тест для файлу",
            "Зроби тест для парсера",
            "Дякую за швидку відповідь",
            "Дякую",
            "Будь ласка",
            "Чому ця функція повертає помилку?",
            "Допоможи виправити помилку в модулі.",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "uk", f"Failed on {msg!r}")

    def test_belarusian_detection_not_misclassified_as_ru(self) -> None:
        cases = (
            # Exclusive letter ў
            "Правер гэты файл і выпраў памылку.",
            "Прыклад тэксту ў дакуменце",
            # Stopwords without ў (калі, ласка, што, гэта, дзякуй)
            "Калі ласка, растлумач, што гэта азначае, дзякуй.",
            "Калі ласка, правер гэты тэкст.",
            "Што гэта?",
            "Дзякуй за дапамогу",
            "Прывітанне, растлумач гэта.",
            "Чаму гэты код не працуе?",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "be", f"Failed on {msg!r}")

    def test_serbian_detection_not_misclassified_as_ru(self) -> None:
        cases = (
            # Distinctive Serbian letters ђ, ј, љ, њ, ћ, џ
            "Молим те, објасни како ради ова функција.",
            "Пронађи проблем у овом модулу.",
            "Побољшај перформансе овог кода.",
            "Имам питање о систему.",
            "Треба ми помоћ око теста.",
            "Џаваскрипт модул не ради.",
            # Serbian stopwords without ђ/ј/љ/њ/ћ/џ
            "Зашто ово не ради?",
            "Молим те провери ово, хвала пуно.",
            "Шта ова датотека ради?",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "sr", f"Failed on {msg!r}")

    def test_bulgarian_detection_not_misclassified_as_ru(self) -> None:
        cases = (
            # Bulgarian stopwords without ъ
            "Моля, обясни как работи тази функция и провери дали има грешка.",
            "Здравей, помогни ми да оправим този проблем.",
            "Защо това не работи сега?",
            # Bulgarian with ъ (must not be hijacked by Russian hard-sign heuristic)
            "Проблемът е в този файл, провери какъв е.",
            "Българският текст не работи.",
            "Не съм сигурен дали това работи.",
            "Във файла няма грешка, но кодът не работи.",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "bg", f"Failed on {msg!r}")

    def test_cyrillic_tie_does_not_override_with_ru(self) -> None:
        # 1 Ukrainian stopword ("зроби") vs 1 Serbian stopword ("хвала"), no other signals
        self.assertIsNone(detect_user_language("Зроби хвала тест"))

    def test_cjk_and_rtl_scripts(self) -> None:
        self.assertEqual(
            detect_user_language("请解释一下这个函数是如何工作的。"),
            "zh",
        )
        self.assertEqual(
            detect_user_language("この関数がどのように動作するか説明してください。"),
            "ja",
        )
        self.assertEqual(
            detect_user_language("이 함수가 어떻게 작동하는지 설명해 주세요."),
            "ko",
        )
        self.assertEqual(
            detect_user_language("من فضلك اشرح كيف تعمل هذه الدالة"),
            "ar",
        )
        self.assertEqual(
            detect_user_language("בבקשה תסביר איך הפונקציה הזו עובדת"),
            "he",
        )

    def test_latin_languages(self) -> None:
        cases = [
            ("Please explain how this function works and check the tests.", "en"),
            ("What is the difference between these two views?", "en"),
            ("Please see why this function fails.", "en"),
            ("Bitte erkläre mir, wie diese Funktion funktioniert.", "de"),
            ("Bonjour, peux-tu expliquer comment cette fonction fonctionne ?", "fr"),
            ("Hola, por favor explica cómo funciona este archivo y revisa el código.", "es"),
            ("Ciao, puoi spiegare come funziona questo file e controlla il codice?", "it"),
            ("Olá, por favor explica como esta função funciona e verifique o código.", "pt"),
            ("Cześć, proszę wyjaśnij jak działa ta funkcja i sprawdź ten plik.", "pl"),
            ("Kun je uitleggen hoe deze functie werkt en het bestand controleren?", "nl"),
        ]
        for msg, expected in cases:
            self.assertEqual(
                detect_user_language(msg),
                expected,
                f"Expected {expected!r} for {msg!r}",
            )

    def test_estonian_detection(self) -> None:
        bt = chr(96)
        cases = (
            # Exact user test phrase
            "2+2 arutluskäigu kontrollimine",
            # Prompts with õ
            "Palun tõlgi see tekst ja kontrolli põhjust.",
            "Kas kõik testid on õige tulemusega või mitte?",
            "Tööriistade võrdlemine",
            "Käivitamise põhimõte",
            # General Estonian prompts (with and without diacritics)
            "Tere, kuidas see funktsioon töötab ja miks see viga tekib?",
            "Palun selgita, kuidas kood toimib ja paranda see viga failis.",
            "Kontrolli faili ja näita, mida peab muutma.",
            "Paranda koodi ja lisa uus test.",
            f"Aitäh! Palun vaata {bt}parser.py{bt} ja selgita seda funktsiooni.",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "et", f"Failed on {msg!r}")

    def test_finnish_detection(self) -> None:
        bt = chr(96)
        cases = (
            # Prompts with ä/ö
            "Moi, voitko selittää miten tämä funktio toimii ja tarkistaa virheet?",
            "Kiitos, näytä myös mitä tiedostossa pitää muuttaa.",
            "Lisää uusi testi tai poista vanha koodi.",
            "Miksi päättelyketju ei toimi täällä oikein?",
            # Prompts without ä/ö
            "Korjaa virhe tiedostossa ja suorita testit.",
            "Miten funktio toimii kun tiedosto on tyhja?",
            "Kerro miksi tiedosto ei toimi.",
            f"Hei, voitko korjata {bt}app.py{bt} ja kirjoittaa testin?",
        )
        for msg in cases:
            self.assertEqual(detect_user_language(msg), "fi", f"Failed on {msg!r}")

    def test_disambiguation_et_fi_de_pt(self) -> None:
        # Estonian vs Finnish (including near-cognate prompts)
        et_vs_fi = [
            ("Selgita koodi", "et"),
            ("Selitä koodi", "fi"),
            ("Paranda koodi", "et"),
            ("Korjaa koodi", "fi"),
            ("Kontrolli faili", "et"),
            ("Tarkista tiedosto", "fi"),
            ("Miks see ei toimi?", "et"),
            ("Miksi tämä ei toimi?", "fi"),
            ("Funktsioon ei toimi", "et"),
            ("Funktio ei toimi", "fi"),
            ("Palun näita erinevust nende vahel.", "et"),
            ("Voitko näyttää eron näiden välillä?", "fi"),
        ]
        for msg, expected in et_vs_fi:
            self.assertEqual(
                detect_user_language(msg),
                expected,
                f"Expected {expected!r} for {msg!r}",
            )

        # Truly shared et/fi phrase remains ambiguous (None)
        self.assertIsNone(detect_user_language("Ei toimi koodi"))

        # German vs Estonian / Finnish (shared ä/ö/ü)
        de_cases = (
            "Bitte prüfe das",
            "Erkläre diesen Code",
            "Bitte erkläre mir, wie diese Funktion funktioniert.",
            "Kannst du mir über diesen Fehler helfen?",
        )
        for msg in de_cases:
            self.assertEqual(detect_user_language(msg), "de", f"Failed on {msg!r}")

        # Common short German phrase with "Ja" + umlaut must not be misclassified as et/fi
        self.assertNotEqual(detect_user_language("Ja, natürlich"), "et")
        self.assertNotEqual(detect_user_language("Ja, natürlich"), "fi")

        # Portuguese vs Estonian (shared õ)
        pt_cases = (
            "Verifique informações sobre isso.",
            "Não pode alterar essas informações sem ajuda.",
            "Olá, por favor explica como esta função funciona e verifique o código.",
        )
        for msg in pt_cases:
            self.assertEqual(detect_user_language(msg), "pt", f"Failed on {msg!r}")

        # Estonian with õ must not be misclassified as Portuguese
        et_tilde_cases = (
            "Palun tõlgi see lause.",
            "Kontrolli sõna või paranda viga.",
            "Mis on selle vea põhjus?",
        )
        for msg in et_tilde_cases:
            self.assertEqual(detect_user_language(msg), "et", f"Failed on {msg!r}")

    def test_prose_detected_when_code_and_paths_present(self) -> None:
        bt = chr(96)
        msg = (
            f"Please check C:\\repo\\app.py and https://example.com/docs "
            f"for {bt}def foo(): pass{bt} and explain why it fails."
        )
        self.assertEqual(detect_user_language(msg), "en")

        uk_msg = (
            f"Зроби тест для /src/app.py і {bt}class Parser: pass{bt}"
        )
        self.assertEqual(detect_user_language(uk_msg), "uk")


if __name__ == "__main__":
    unittest.main()
