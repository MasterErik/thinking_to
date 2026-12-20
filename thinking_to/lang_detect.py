"""Language normalization and lightweight stdlib user-message language detection.

Pure stdlib implementation used by the ``thinking-to`` plugin to normalize
language codes/aliases and detect the language of incoming user messages
without network calls or external dependencies.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from thinking_to.settings import validate_language_code

_BACKTICK = chr(96)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\[^\s,;()\"']+")
_POSIX_PATH_RE = re.compile(r"(?:^|\s)/[^\s,;()\"']+")

LANGUAGE_ALIASES: dict[str, str] = {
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
    "болгарский": "bg",
    "serbian": "sr",
    "српски": "sr",
    "сербский": "sr",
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
    "estonian": "et",
    "eesti": "et",
    "эстонский": "et",
    "finnish": "fi",
    "suomi": "fi",
    "финский": "fi",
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

# Cyrillic character markers:
# - Exclusive markers uniquely identify a single Cyrillic language among ru/uk/be/sr/bg.
# - Shared markers ("і" in uk/be; "ы/э/ё" in ru/be; "ъ" in ru/bg) are disambiguated
#   using the surrounding language signals.
_UK_EXCLUSIVE_CHARS = frozenset("їєґ")
_BE_EXCLUSIVE_CHARS = frozenset("ў")
_SR_EXCLUSIVE_CHARS = frozenset("ђјљњћџ")
_RU_BE_CHARS = frozenset("ыэё")

_UK_STOPWORDS = frozenset({
    "що", "це", "який", "яка", "які", "також", "чи", "якщо", "потрібно",
    "зроби", "зробити", "перевір", "перевірити", "дякую", "привіт", "чому",
    "цей", "ця", "цього", "цьому", "від", "під", "після", "працює",
    "змінити", "допоможи", "допоможіть", "виправ", "виправити", "помилка",
    "помилку", "помилки", "ще", "вже", "щоб", "дуже", "завжди", "тільки",
    "між", "немає", "навіщо", "коли", "він", "вона", "вони", "було",
    "мені", "тобі", "його", "її", "їх", "додай", "видали",
})

_RU_STOPWORDS = frozenset({
    "что", "это", "этот", "эта", "эти", "этого", "этом", "этой",
    "пожалуйста", "нужно", "надо", "можно", "сделай", "сделать",
    "проверь", "проверить", "привет", "спасибо", "или", "если",
    "только", "почему", "объясни", "объяснить", "работает", "помоги",
    "помогите", "между", "после", "здесь", "когда", "уже", "еще", "ещё",
    "тоже", "давай", "ошибка", "ошибку", "ошибки", "исправь", "исправить",
    "покажи", "напиши", "добавь", "удали", "измени", "найди", "расскажи",
    "очень", "всегда", "сейчас", "чтобы", "потому", "хорошо", "теперь",
})

_BE_STOPWORDS = frozenset({
    "калі", "ласка", "што", "гэта", "гэты", "гэтая", "гэтае", "гэтыя",
    "гэтым", "гэтага", "дзякуй", "прывітанне", "чаму", "трэба", "таксама",
    "растлумач", "растлумачце", "правер", "праверце", "праверыць",
    "зрабі", "зрабіць", "зрабіце", "дапамажы", "дапамажыце", "выпраў",
    "выправіць", "памылка", "памылку", "памылкі", "працуе", "пасля",
    "паміж", "вельмі", "толькі", "ёсць", "каб", "таму", "цяпер", "заўсёды",
    "яшчэ", "ужо", "навошта", "нельга", "павінен", "павінна", "можаце",
    "можаш", "скажы", "скажыце", "пакажы", "пакажыце",
})

_SR_STOPWORDS = frozenset({
    "шта", "ово", "ова", "ове", "ови", "овај", "овог", "овом", "зашто",
    "молим", "хвала", "објасни", "помози", "исправи", "грешку",
    "датотека", "датотеку", "није", "јесте", "такође", "али", "него",
    "већ", "јер", "када", "који", "која", "које", "више", "овде",
    "сада", "увек", "пуно", "здраво", "можемо", "додај", "обриши",
})

_BG_STOPWORDS = frozenset({
    "това", "този", "тази", "тези", "какъв", "каква", "какво", "какви",
    "кой", "коя", "кое", "кои", "който", "която", "което", "които",
    "моля", "благодаря", "здравей", "здравейте", "защо", "дали", "също",
    "работи", "работят", "обясни", "обяснете", "обясниш", "помогни",
    "помогнете", "оправи", "трябва", "няма", "съм", "сме", "са", "беше",
    "бъде", "обаче", "защото", "когато", "къде", "където", "винаги",
    "сега", "вече", "още", "тук", "преди", "във", "със", "български",
    "българският", "грешката", "файлът", "проблемът", "кодът", "функцията",
    "проверите", "провериш", "използва", "използвай", "добави", "изтрий",
    "намери", "търся", "въпрос", "връзка", "първо", "бързо",
})

_CYRILLIC_STOPWORDS: dict[str, frozenset[str]] = {
    "ru": _RU_STOPWORDS,
    "uk": _UK_STOPWORDS,
    "be": _BE_STOPWORDS,
    "sr": _SR_STOPWORDS,
    "bg": _BG_STOPWORDS,
}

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
    "et": frozenset({
        "kui", "kas", "mis", "see", "seda", "selle", "sellest", "selles",
        "sellele", "sellel", "neid", "nende", "palun", "aitäh", "tere",
        "miks", "kuidas", "kus", "selgita", "selgitada", "selgitus",
        "kontrolli", "kontrollida", "kontrollimine", "paranda", "parandada",
        "parandus", "viga", "vea", "vead", "veateade", "faili", "failis",
        "failid", "failist", "funktsioon", "funktsiooni", "funktsioonid",
        "töötab", "tööta", "toimib", "toimi", "vahel", "pärast", "enne",
        "või", "aga", "ning", "siis", "väga", "saab", "saad", "saaks",
        "peab", "pead", "peaks", "näita", "näidata", "lisa", "lisada",
        "kustuta", "kustutada", "muuda", "muuta", "arutluskäik",
        "arutluskäigu", "arutluskäiku", "arutluskäigud", "ei", "kood",
        "koodi", "koodis", "koodist", "mida", "mille", "midagi", "kõik",
        "kõiki", "tõlgi", "tõlkida", "tõlge", "õige", "põhjus", "mõtle",
        "võib", "võid", "võiks", "nüüd", "küsimus", "ütle", "käivita",
        "lõpeta", "näide", "näiteks", "räägi", "läbi", "siin", "oleks",
        "olid", "vaja", "vajalik", "aita", "aidata", "kirjuta", "kirjutada",
        "vaata", "leia", "otsi", "salvesta", "uuenda", "arvuta", "lahenda",
        "lahendus", "erinevus", "muudatus", "muudatused", "tulemus", "teha",
        "kelle", "milline", "millised", "millal", "kuhu", "ainult", "juba",
        "alati", "rohkem", "vähem", "palju", "jaoks", "peale", "proovi",
        "vastus", "kasuta", "kasutada", "eesti", "keeles", "uus", "uue",
        "vana", "lihtne", "kiire", "tahan", "tahaks",
    }),
    "fi": frozenset({
        "kun", "jos", "mitä", "mikä", "tämä", "tätä", "tämän", "tässä",
        "tästä", "nämä", "näitä", "kiitos", "moi", "hei", "miksi", "miten",
        "selitä", "selittää", "selitys", "tarkista", "tarkistaa",
        "tarkistus", "tarkistaminen", "korjaa", "korjata", "virhe",
        "virheen", "virhettä", "virheet", "tiedosto", "tiedoston",
        "tiedostoa", "tiedostossa", "tiedostot", "funktio", "funktion",
        "funktiota", "toimii", "toimi", "välillä", "jälkeen", "ennen",
        "myös", "tai", "mutta", "että", "sekä", "sitten", "hyvin", "voi",
        "voit", "voiko", "voisitko", "voitko", "pitää", "täytyy", "näytä",
        "näyttää", "lisää", "lisätä", "poista", "poistaa", "muuta",
        "muuttaa", "auta", "auttaa", "kuinka", "ei", "koodi", "koodia",
        "koodissa", "koodin", "kerro", "kirjoita", "kirjoittaa", "etsi",
        "löydä", "tehdä", "käytä", "käyttää", "käännä", "kääntää",
        "käännös", "suomi", "suomeksi", "ongelma", "ratkaise", "ratkaisu",
        "vastaus", "kysymys", "esimerkki", "muutos", "muutokset", "tulos",
        "syy", "oikein", "väärin", "uusi", "vanha", "parempi", "helppo",
        "nopea", "täällä", "siellä", "ilman", "kanssa", "varten", "mukaan",
        "kautta", "missä", "mihin", "mistä", "milloin", "kuka", "kenen",
        "joka", "jotka", "jossa", "jonka", "jotain", "kaikki", "paljon",
        "enemmän", "vähemmän", "aina", "nyt", "vielä", "eikä", "olisi",
        "ovat", "haluan", "haluaisin", "tarvitsen", "tarvitsee", "tallenna",
        "suorita", "päivitä", "katso", "kokeile", "päättely",
        "päättelyketju",
    }),
}

_LATIN_DIACRITICS: dict[str, frozenset[str]] = {
    "de": frozenset("äöüß"),
    "fr": frozenset("éèêëàâçîïôùûœ"),
    "es": frozenset("ñ¿¡"),
    "pl": frozenset("łąęćńśźż"),
    "pt": frozenset("ãõç"),
    "et": frozenset("äöüõ"),
    "fi": frozenset("äö"),
}


def primary_lang(code: str) -> str:
    """Return the lowercase primary language subtag of a BCP-47/ISO code."""
    return (code or "").strip().lower().replace("_", "-").split("-", 1)[0]


def normalize_language_input(raw: Any) -> tuple[Optional[str], Optional[str]]:
    """Normalize a language code or common name; return ``(code, error)``."""
    text = str(raw or "").strip()
    if not text:
        return None, "language must not be empty."
    low = text.lower()
    if low in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[low], None
    normalized = low.replace("_", "-")
    err = validate_language_code(normalized)
    if err is not None:
        return None, err
    return normalized, None


def strip_code_spans(text: str) -> str:
    """Remove fenced and inline code spans without regex backtick literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    fence_len = 0
    inline_len = 0

    while i < n:
        ch = text[i]
        if ch == _BACKTICK:
            run_end = i + 1
            while run_end < n and text[run_end] == _BACKTICK:
                run_end += 1
            run_len = run_end - i

            if fence_len > 0:
                if run_len >= fence_len:
                    fence_len = 0
                    out.append(" ")
                i = run_end
                continue

            if inline_len > 0:
                if run_len == inline_len:
                    inline_len = 0
                    out.append(" ")
                i = run_end
                continue

            if run_len >= 3:
                fence_len = run_len
            else:
                inline_len = run_len
            out.append(" ")
            i = run_end
            continue

        if fence_len == 0 and inline_len == 0:
            out.append(ch)
        i += 1

    return "".join(out)


def extract_user_text(user_message: Any) -> str:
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


def _detect_cyrillic_language(
    cleaned: str,
    words: list[str],
    cyrillic_count: int,
) -> Optional[str]:
    low_chars = {ch.lower() for ch in cleaned}
    scores: dict[str, int] = {
        lang: sum(1 for w in words if w in stopwords)
        for lang, stopwords in _CYRILLIC_STOPWORDS.items()
    }

    # Common multi-word politeness phrases distinguish Ukrainian vs Belarusian
    for idx in range(len(words) - 1):
        pair = (words[idx], words[idx + 1])
        if pair == ("будь", "ласка"):
            scores["uk"] += 2
        elif pair == ("калі", "ласка"):
            scores["be"] += 2

    uk_excl = sum(1 for ch in low_chars if ch in _UK_EXCLUSIVE_CHARS)
    be_excl = sum(1 for ch in low_chars if ch in _BE_EXCLUSIVE_CHARS)
    sr_excl = sum(1 for ch in low_chars if ch in _SR_EXCLUSIVE_CHARS)

    scores["uk"] += uk_excl * 3
    scores["be"] += be_excl * 3
    scores["sr"] += sr_excl * 3

    has_i = "і" in low_chars
    ru_be_count = sum(1 for ch in low_chars if ch in _RU_BE_CHARS)
    has_hard_sign = "ъ" in low_chars

    if has_i:
        if be_excl > 0 or (uk_excl == 0 and (ru_be_count > 0 or scores["be"] > scores["uk"])):
            scores["be"] += 2
        else:
            scores["uk"] += 2

    if ru_be_count > 0:
        if be_excl > 0 or (uk_excl == 0 and (has_i or scores["be"] > scores["ru"])):
            scores["be"] += ru_be_count
        else:
            scores["ru"] += ru_be_count * 2

    if has_hard_sign:
        if scores["bg"] > scores["ru"]:
            scores["bg"] += 2
        else:
            scores["ru"] += 2

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lang, best_score = ranked[0]
    runner_up = ranked[1][1]

    if best_score > runner_up and best_score >= 1:
        return best_lang

    # Generic Cyrillic fallback: only when no Cyrillic language scored positive
    # (never override a clear or tied non-Russian Cyrillic signal).
    if best_score == 0 and cyrillic_count >= 6:
        return "ru"
    return None


def detect_user_language(text: str) -> Optional[str]:
    """Lightweight stdlib language detector for incoming user messages.

    Returns a normalized ISO 639-1 code when confident, or ``None`` for short,
    code-only, URL-only, numeric, or ambiguous messages.
    """
    if not text or not text.strip():
        return None

    cleaned = strip_code_spans(text)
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

    # Cyrillic: distinguish ru / uk / be / sr / bg
    if cyrillic_count >= 4 and cyrillic_count >= latin_count:
        return _detect_cyrillic_language(cleaned, words, cyrillic_count)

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

    # Estonian is uniquely identified among supported Latin languages when
    # combining "õ" with "ä"/"ö"/"ü" (not used together in de, fi, or pt).
    if "õ" in low_text and any(ch in low_text for ch in ("ä", "ö", "ü")):
        scores["et"] += 1

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lang, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0

    if best_score < 2 or best_score <= runner_up:
        return None
    return best_lang


__all__ = [
    "LANGUAGE_ALIASES",
    "detect_user_language",
    "extract_user_text",
    "normalize_language_input",
    "primary_lang",
    "strip_code_spans",
]
