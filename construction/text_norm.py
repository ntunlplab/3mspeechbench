"""Text normalisation and tokenisation for ASR scoring (pure Python).

The reference text and the ASR transcript go through the same steps:

1. numbers and symbols are written out where a rule exists for the language
   (English digits, ``$`` and ``%`` as words; Korean ``%`` and unit symbols;
   Chinese decimal points and ``%``);
2. Unicode NFKC and lower-casing;
3. numerals written in Chinese or Sino-Korean number words become Arabic digits;
4. punctuation is removed: replaced by a space for word-scored languages, deleted
   together with all whitespace for character-scored languages.

A *scoring profile* switches on language-specific refinements of these steps (see
``PROFILES``). ``config.RELEASE_PROFILE`` says which profile scored each dataset and
language of the release.

Languages are identified by ISO 639-1 code. Japanese character tokens are the hiragana
reading (optional ``pykakasi``), Chinese phonetic profiles compare tonal pinyin (optional
``pypinyin``); both packages are imported on first use.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal
from typing import FrozenSet, List, Tuple

import number_words
from config import CER_LANGUAGES, WER_LANGUAGES

DEFAULT_PROFILE = "unified_sym_num"

# Profile flags
#   num_words:<lang>      digits, decimals and percentages of that language written out as words on both sides
#   acronym_letters       French, German: all-caps initialisms and lone capitals spelled with letter names
#   fold_accents          diacritics removed (options that are proper nouns from many languages)
#   join_compounds        texts that are equal once every separator is removed count as identical
#   short_ref_cer         a reference of one or two words is scored by CER (capped at 1), keeping its word count
#   chat_spelling         English: informal chat spellings rewritten to the spoken standard form
#   ja_num_v2             Japanese: glosses dropped; digits, % and decimals written as kanji numerals before the kana reading
#   ja_strip_source_note  Japanese: drop the trailing "(English article ...)" source note of news articles
#   zh_phonetic           Chinese CER on tonal pinyin instead of characters
#   zh_syllable           ... one token per syllable (per character) instead of per pinyin letter
#   zh_num_v2             Chinese: section-aware numeral parser (knows simplified forms, digit-by-digit runs)
#   zh_num_canon          Chinese: every written form of a number is canonicalised first
#   ko_num_v2             Korean: section-aware Sino-Korean numeral parser, decimals, minus, fractions
#   strip_latin_gloss     Korean: parenthesised Latin glosses are dropped
#   ko_vowel_merge        Korean: vowels that are pronounced alike are merged
_KO_V2 = frozenset({"ko_num_v2", "strip_latin_gloss", "ko_vowel_merge"})
_SHORT_OPTIONS = frozenset({"fold_accents", "join_compounds", "short_ref_cer"})
PROFILES = {
    "unified_sym_num": frozenset(),
    "unified_sym_num_es": frozenset({"num_words:es"}),
    "unified_sym_num_pt": frozenset({"num_words:pt"}),
    "unified_sym_num_fr": frozenset({"num_words:fr", "acronym_letters"}),
    "unified_sym_num_it": frozenset({"num_words:it"}),
    "unified_sym_num_de": frozenset({"num_words:de", "acronym_letters"}),
    "unified_sym_num_hi": frozenset({"num_words:hi"}),
    # French and German as scored before the acronym rule was added; most released rows that
    # contain an acronym still carry this value (see README)
    "unified_sym_num_fr_no_acronyms": frozenset({"num_words:fr"}),
    "unified_sym_num_de_no_acronyms": frozenset({"num_words:de"}),
    "unified_sym_num_cvqa": _SHORT_OPTIONS - {"short_ref_cer"},   # first CVQA regeneration rounds
    "unified_sym_num_cvqa_v2": _SHORT_OPTIONS,
    "unified_sym_num_cvqa_es": _SHORT_OPTIONS | {"num_words:es"},
    "unified_sym_num_cvqa_pt": _SHORT_OPTIONS | {"num_words:pt"},
    "unified_sym_num_cvqa_hi": _SHORT_OPTIONS | {"num_words:hi"},
    "unified_sym_num_samsum": _SHORT_OPTIONS,
    "unified_sym_num_samsum_v2": _SHORT_OPTIONS | {"chat_spelling"},
    "unified_sym_num_ja": frozenset({"ja_num_v2"}),
    "unified_sym_num_jasrc": frozenset({"ja_strip_source_note"}),
    "unified_sym_num_zh_phonetic": frozenset({"zh_phonetic", "zh_num_v2"}),
    "unified_sym_num_zhph": frozenset({"zh_phonetic", "zh_syllable", "zh_num_canon"}),
    "unified_sym_num_ko_v2": _KO_V2,
    # variant used by the transliteration-tolerant Korean scorer (ko_translit.py)
    "unified_sym_num_ko_v2__keep_latin_gloss": _KO_V2 - {"strip_latin_gloss"},
}
TRANSLIT_SUFFIX = "+translit"


def base_profile(profile: str) -> str:
    name = profile or DEFAULT_PROFILE
    return name[:-len(TRANSLIT_SUFFIX)] if name.endswith(TRANSLIT_SUFFIX) else name


def profile_flags(profile: str) -> FrozenSet[str]:
    try:
        return PROFILES[base_profile(profile)]
    except KeyError:
        raise ValueError(f"unknown scoring profile {profile!r}; available: {sorted(PROFILES)}") from None


# ---------------------------------------------------------------------------
# Number words -> digits (applied after lower-casing)
# ---------------------------------------------------------------------------

_CN_DIGITS = {"零": 0, "〇": 0, "○": 0, "Ｏ": 0, "一": 1, "二": 2, "兩": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "萬": 10000, "亿": 100000000, "億": 100000000}
_CN_NUMERAL_CLASS = "[零〇○Ｏ一二兩三四五六七八九十百千萬亿億]"
_CN_NUMERAL_RUN = re.compile(_CN_NUMERAL_CLASS + "+")

_KO_DIGITS = {"공": 0, "영": 0, "일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7,
              "팔": 8, "구": 9}
_KO_UNITS = {"십": 10, "백": 100, "천": 1000, "만": 10000}
_KO_JOIN = re.compile(r"([일이삼사오육칠팔구십백천만])\s+(?=[일이삼사오육칠팔구십백천만])")
_KO_NUMERAL_CLASS = "[공영일이삼사오육칠팔구십백천만]"
_KO_NUMERAL_RUN = re.compile(_KO_NUMERAL_CLASS + "+")


def _numeral_run_to_int(run: str, digits: dict, units: dict) -> int:
    value = 0
    current = 0
    for ch in run:
        if ch in digits:
            current = digits[ch]
        elif ch in units:
            value += (current if current > 0 else 1) * units[ch]
            current = 0
    return value + current


def _normalize_chinese_numbers(text: str) -> str:
    return _CN_NUMERAL_RUN.sub(lambda m: str(_numeral_run_to_int(m.group(0), _CN_DIGITS, _CN_UNITS)), text)


def _normalize_korean_numbers(text: str) -> str:
    text = _KO_JOIN.sub(r"\1", text)
    return _KO_NUMERAL_RUN.sub(lambda m: str(_numeral_run_to_int(m.group(0), _KO_DIGITS, _KO_UNITS)), text)


def _normalize_english_numbers(text: str) -> str:
    """Drop leading zeros of digit-only tokens; word boundaries are kept."""
    return " ".join(str(int(tok)) if re.fullmatch(r"\d+", tok) else tok for tok in text.split())


# Section-aware parsers ("v2"): the ten-thousand and hundred-million units are sections, a run
# without any unit is read digit by digit (1-9-9-0 = 1990), leading zeros are kept.
_CN_DIGITS_V2 = dict(_CN_DIGITS, **{"两": 2})
_CN_SMALL_V2 = {"十": 10, "百": 100, "千": 1000}
_CN_SECTION_V2 = {"万": 10000, "萬": 10000, "亿": 100000000, "億": 100000000}
_CN_RUN_V2 = re.compile("[零〇○Ｏ一二两兩三四五六七八九十百千万萬亿億]+")


def _cn_run_to_str_v2(run: str) -> str:
    if not any(ch in _CN_SMALL_V2 or ch in _CN_SECTION_V2 for ch in run):
        return "".join(str(_CN_DIGITS_V2[ch]) for ch in run if ch in _CN_DIGITS_V2)
    total = section = num = 0
    for ch in run:
        if ch in _CN_DIGITS_V2:
            num = _CN_DIGITS_V2[ch]
        elif ch in _CN_SMALL_V2:
            section += (num if num > 0 else 1) * _CN_SMALL_V2[ch]
            num = 0
        elif ch in _CN_SECTION_V2:
            unit = _CN_SECTION_V2[ch]
            section += num
            num = 0
            if unit == 100000000:
                total = (total + section) * unit
            else:
                total += (section if section > 0 else 1) * unit
            section = 0
    return str(total + section + num)


def _normalize_chinese_numbers_v2(text: str) -> str:
    text = _CN_RUN_V2.sub(lambda m: _cn_run_to_str_v2(m.group(0)), text)
    text = re.sub(r"(?<=\d)[點点](?=\d)", "点", text)
    text = re.sub(r"[负負](?=\d)", "", text)
    return re.sub(r"(\d+)分之(\d+)", r"\2/\1", text)


_KO_SMALL_V2 = {"십": 10, "백": 100, "천": 1000}
_KO_SECTION_V2 = {"만": 10000, "억": 100000000, "조": 1000000000000}
_KO_CHARS_V2 = "공영일이삼사오육칠팔구십백천만억조"


def _ko_run_to_str_v2(run: str) -> str:
    if not any(ch in _KO_SMALL_V2 or ch in _KO_SECTION_V2 for ch in run):
        return "".join(str(_KO_DIGITS[ch]) for ch in run if ch in _KO_DIGITS)
    total = section = num = 0
    for ch in run:
        if ch in _KO_DIGITS:
            num = _KO_DIGITS[ch]
        elif ch in _KO_SMALL_V2:
            section += (num if num > 0 else 1) * _KO_SMALL_V2[ch]
            num = 0
        elif ch in _KO_SECTION_V2:
            section += num
            num = 0
            unit = _KO_SECTION_V2[ch]
            if unit > 10000:
                total = (total + section) * unit if total else (section if section > 0 else 1) * unit
            else:
                total += (section if section > 0 else 1) * unit
            section = 0
    return str(total + section + num)


def _normalize_korean_numbers_v2(text: str) -> str:
    # the word for "minus" contains a numeral syllable: turn it into the sign first
    text = re.sub(f"마이너스\\s*(?=[{_KO_CHARS_V2}\\d])", "-", text)
    text = re.sub(f"([{_KO_CHARS_V2}])\\s+(?=[{_KO_CHARS_V2}])", r"\1", text)
    text = re.sub(f"[{_KO_CHARS_V2}]+", lambda m: _ko_run_to_str_v2(m.group(0)), text)
    text = re.sub(r"(?<=\d)\s*점\s*(?=\d)", ".", text)
    return re.sub(r"(\d+)\s*분의\s*(\d+)", r"\2/\1", text)


def normalize_numbers(text: str, lang: str, profile: str = DEFAULT_PROFILE) -> str:
    """Each basic rule also fires when its script occurs in a text of another language."""
    if not text:
        return text
    flags = profile_flags(profile)
    if lang == "zh" and "zh_num_v2" in flags:
        text = _normalize_chinese_numbers_v2(text)
    elif lang == "zh" or re.search(_CN_NUMERAL_CLASS, text):
        text = _normalize_chinese_numbers(text)
    if lang == "ko" and "ko_num_v2" in flags:
        text = _normalize_korean_numbers_v2(text)
    elif lang == "ko" or re.search(_KO_NUMERAL_CLASS, text):
        text = _normalize_korean_numbers(text)
    if lang == "en" or re.search(r"[A-Za-z]", text):
        text = _normalize_english_numbers(text)
    return text


# ---------------------------------------------------------------------------
# Chinese: Mandarin reading of integers and canonical form of numbers (zh_num_canon)
# ---------------------------------------------------------------------------

_ZH_DIGIT_CHARS = "零一二三四五六七八九"


def _zh_below_10k(n: int, leading: bool) -> str:
    out, zero = [], False
    for unit_value, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        d, n = divmod(n, unit_value)
        if d:
            if zero and out:
                out.append("零")
            zero = False
            if unit == "十" and d == 1 and leading and not out:
                out.append("十")
            else:
                out.append(("两" if d == 2 and unit in ("千", "百") and not out else _ZH_DIGIT_CHARS[d]) + unit)
        elif out:
            zero = True
    return "".join(out)


def _zh_below_1e8(n: int, leading: bool) -> str:
    if n < 10**4:
        return _zh_below_10k(n, leading)
    hi, lo = divmod(n, 10**4)
    s = ("两" if hi == 2 else _zh_below_10k(hi, leading)) + "万"
    if lo:
        s += ("零" if lo < 1000 else "") + _zh_below_10k(lo, False)
    return s


def zh_cardinal(n: int) -> str:
    """Non-negative integer -> Mandarin reading (2005 -> 两千零五)."""
    if n == 0:
        return "零"
    if n < 10**8:
        return _zh_below_1e8(n, True)
    hi, lo = divmod(n, 10**8)
    s = ("两" if hi == 2 else zh_cardinal(hi)) + "亿"
    if lo:
        s += ("零" if lo < 10**7 else "") + _zh_below_1e8(lo, False)
    return s


_ZHC_DIG = {"零": 0, "〇": 0, "○": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4,
            "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZHC_SMALL = {"十": 10, "百": 100, "千": 1000}
_ZHC_BIG = {"万": 10**4, "萬": 10**4, "亿": 10**8, "億": 10**8}
_ZHC_UNITS = "十百千万萬亿億"
_ZHC_RUN = re.compile("[零〇○一二两兩三四五六七八九十百千万萬亿億]+")
_ZHC_NUM = r"\d+(?:\.\d+)?"


def _zhc_render(value: int) -> str:
    if value < 10**4:
        return str(value)
    yi, rest = divmod(value, 10**8)
    wan, low = divmod(rest, 10**4)
    return (_zhc_render(yi) + "亿" if yi else "") + (f"{wan}万" if wan else "") + (str(low) if low else "")


def _zhc_render_decimal(value: Decimal) -> str:
    if value == value.to_integral_value():
        return _zhc_render(int(value))
    return format(value.normalize(), "f")


def _zhc_parse_run(run: str) -> str:
    """One numeral run -> canonical Arabic; a unit not smaller than the previous one multiplies what precedes it."""
    if not any(ch in _ZHC_SMALL or ch in _ZHC_BIG for ch in run):
        return "".join(str(_ZHC_DIG[ch]) for ch in run)
    total, section, num = 0, 0, 0
    last_small, last_big = 10**9, 10**9
    for ch in run:
        if ch in _ZHC_DIG:
            num = _ZHC_DIG[ch]
        elif ch in _ZHC_SMALL:
            unit = _ZHC_SMALL[ch]
            if unit >= last_small and num == 0 and section:
                section *= unit
            else:
                section += (num if num else 1) * unit
            num, last_small = 0, unit
        else:
            unit = _ZHC_BIG[ch]
            section += num
            num = 0
            if unit >= last_big and section == 0 and total:
                total *= unit
            elif unit == 10**8:
                total = (total + (section if section else 1)) * unit
            else:
                total = total + (section if section else 1) * unit
            section, last_small, last_big = 0, 10**9, unit
    return _zhc_render(total + section + num)


def _zhc_decimal_units(match: re.Match) -> str:
    value = Decimal(match.group(1))
    for ch in match.group(2):
        value *= _ZHC_SMALL.get(ch) or _ZHC_BIG[ch]
    return _zhc_render_decimal(value)


def _zhc_expr_to_int(canonical: str) -> int:
    total = 0
    for number, unit in re.findall(r"(\d+)([亿万]?)", canonical):
        total += int(number) * {"亿": 10**8, "万": 10**4, "": 1}[unit]
    return total


def _zhc_chinese_decimal(integer: str, fraction: str, units: str) -> str:
    if any(c in _ZHC_BIG for c in integer):
        value = Decimal(_zhc_expr_to_int(_zhc_parse_run(integer)))
    else:
        value = Decimal(_zhc_parse_run(integer).replace("亿", "").replace("万", ""))
    value += Decimal("0." + "".join(str(_ZHC_DIG[c]) for c in fraction))
    for ch in units:
        value *= _ZHC_SMALL.get(ch) or _ZHC_BIG[ch]
    return _zhc_render_decimal(value)


def zh_num_canon(text: str) -> str:
    """Make every written form of a number agree (digits, number words, mixed forms, percentages)."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"([零〇○一二两兩三四五六七八九十百千]+)[点點]([零〇○一二两兩三四五六七八九]+)(?![十百千])([万萬亿億]*)",
                  lambda m: _zhc_chinese_decimal(m.group(1), m.group(2), m.group(3)), text)
    text = re.sub(rf"(\d+\.\d+)([{_ZHC_UNITS}]+)", _zhc_decimal_units, text)
    text = re.sub(rf"(?<![\d.])\d+(?=[{_ZHC_UNITS}])|(?<=[{_ZHC_UNITS}])\d+(?![\d.])",
                  lambda m: m.group(0) if m.group(0).startswith("0") else zh_cardinal(int(m.group(0))), text)
    text = _ZHC_RUN.sub(lambda m: _zhc_parse_run(m.group(0)), text)
    text = re.sub(r"(?<=\d)[點点．.](?=\d)", ".", text)
    text = re.sub(rf"(\d+\.\d+)([{_ZHC_UNITS}]+)", _zhc_decimal_units, text)
    text = re.sub(r"(?<![\d.])\d{5,12}(?![\d.])",
                  lambda m: m.group(0) if m.group(0).startswith("0") else _zhc_render(int(m.group(0))), text)
    text = re.sub(r"(?<![\d.])(\d+\.\d+)(?![\d.])", lambda m: _zhc_render_decimal(Decimal(m.group(1))), text)
    text = re.sub(rf"({_ZHC_NUM})\s*[%％]", r"\1/100", text)
    return re.sub(rf"(\d+)分之({_ZHC_NUM})", r"\2/\1", text)


# ---------------------------------------------------------------------------
# Symbols and digits -> words (applied before lower-casing, to both sides)
# ---------------------------------------------------------------------------

_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
            "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_SCALES = [(10**18, "quintillion"), (10**15, "quadrillion"), (10**12, "trillion"),
              (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]


def _en_below_100(x: int) -> str:
    if x < 20:
        return _EN_ONES[x]
    tens, rest = divmod(x, 10)
    return _EN_TENS[tens] if rest == 0 else f"{_EN_TENS[tens]} {_EN_ONES[rest]}"


def _en_below_1000(x: int) -> str:
    if x < 100:
        return _en_below_100(x)
    hundreds, rest = divmod(x, 100)
    head = f"{_EN_ONES[hundreds]} hundred"
    return head if rest == 0 else f"{head} {_en_below_100(rest)}"


def int_to_english_words(n: int) -> str:
    if n < 0:
        return f"minus {int_to_english_words(-n)}"
    if n < 1000:
        return _en_below_1000(n)
    for value, name in _EN_SCALES:
        if n >= value:
            left, right = divmod(n, value)
            head = f"{int_to_english_words(left)} {name}"
            return head if right == 0 else f"{head} {int_to_english_words(right)}"
    return str(n)


_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_EN_DOLLAR = re.compile(r"\$(\d[\d,]*)")
_EN_NUMBER = re.compile(r"\b\d+\b")


def _expand_english(text: str) -> str:
    text = _DECIMAL_POINT.sub(" point ", text)

    def money(match: re.Match) -> str:
        return f"{int_to_english_words(int(match.group(1).replace(',', '')))} dollars"

    text = _EN_DOLLAR.sub(money, text)
    text = _EN_NUMBER.sub(lambda m: int_to_english_words(int(m.group(0))), text)
    return text.replace("%", " percent ")


_KO_UNIT_SYMBOLS = [
    (re.compile(r"\bkm\b", re.IGNORECASE), " 킬로미터 "),
    (re.compile(r"\bmm\b", re.IGNORECASE), " 밀리미터 "),
    (re.compile(r"\bnm\b", re.IGNORECASE), " 나노미터 "),
    (re.compile(r"\bm\b", re.IGNORECASE), " 미터 "),
    (re.compile(r"cm\b", re.IGNORECASE), " 센티미터 "),
    (re.compile(r"\bkg\b", re.IGNORECASE), " 킬로그램 "),
]


def _expand_korean(text: str) -> str:
    text = text.replace("%", " 퍼센트 ")
    for pattern, replacement in _KO_UNIT_SYMBOLS:
        text = pattern.sub(replacement, text)
    return text


def _expand_chinese(text: str) -> str:
    text = _DECIMAL_POINT.sub("點", text)
    text = re.sub(r"(\d+)\s*%", r"百分之\1", text)
    return text.replace("%", " 百分之 ")


_NUM_WORDS = {"es": number_words.map_symbols_spanish, "pt": number_words.map_symbols_portuguese,
              "fr": number_words.map_symbols_french, "it": number_words.map_symbols_italian,
              "de": number_words.map_symbols_german, "hi": number_words.map_symbols_hindi}


def expand_symbols(text: str, lang: str, profile: str = DEFAULT_PROFILE) -> str:
    """Write digits and symbols the way they are read; identity where the profile has no rule for the language."""
    if not text:
        return text
    flags = profile_flags(profile)
    if f"num_words:{lang}" in flags:
        if lang in ("fr", "de"):
            return _NUM_WORDS[lang](text, acronyms="acronym_letters" in flags)
        return _NUM_WORDS[lang](text)
    if lang == "en":
        return _expand_english(text)
    if lang == "ko":
        return _expand_korean(text)
    if lang == "zh":
        return _expand_chinese(text)
    return text


# ---------------------------------------------------------------------------
# Korean and Japanese refinements
# ---------------------------------------------------------------------------

LATIN_GLOSS = re.compile(r"\s*[\(（][A-Za-z][A-Za-z0-9 .,'\-/&]*[\)）]")
_KO_VOWEL_MERGE = {1: 5, 3: 7, 10: 15, 11: 15}   # vowel indices: ae->e, yae->ye, wae->we, oe->we


def strip_latin_gloss(text: str) -> str:
    return LATIN_GLOSS.sub("", text)


def ko_vowel_merge(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:
            index = code - 0xAC00
            lead, vowel, tail = index // 588, (index % 588) // 28, index % 28
            out.append(chr(0xAC00 + lead * 588 + _KO_VOWEL_MERGE.get(vowel, vowel) * 28 + tail))
        else:
            out.append(ch)
    return "".join(out)


def _ja_num_normalize(text: str) -> str:
    """Digits become kanji numerals (not the reverse): the kana converter reads kanji numerals, not digits."""
    return number_words.ja_verbalize_numbers(strip_latin_gloss(text))


_JA_SOURCE_NOTE = re.compile(r"\s*[（(]\s*英語記事")


def strip_ja_source_note(text: str) -> str:
    """Drop a "(English article <headline>)" note; the closing bracket is found by nesting depth."""
    out = []
    pos = 0
    for match in _JA_SOURCE_NOTE.finditer(text):
        if match.start() < pos:
            continue
        depth, end = 0, None
        for i in range(match.start(), len(text)):
            ch = text[i]
            if ch in "(（":
                depth += 1
            elif ch in ")）":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            end = len(text)
        out.append(text[pos:match.start()])
        pos = end
    out.append(text[pos:])
    return "".join(out)


# ---------------------------------------------------------------------------
# Normalisation and tokenisation
# ---------------------------------------------------------------------------

def normalize_text(text: str, lang: str, profile: str = DEFAULT_PROFILE, numbers: bool = True) -> str:
    """``numbers=False`` skips the numeral rewrite, for callers that canonicalised numbers already."""
    if text is None:
        return ""
    flags = profile_flags(profile)
    text = unicodedata.normalize("NFKC", text)
    if "fold_accents" in flags:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
        text = unicodedata.normalize("NFC", text)
    if "acronym_letters" in flags and lang in ("fr", "de"):   # before lower-casing: keyed on capitals
        text = number_words.expand_acronyms(text, {"fr": "French", "de": "German"}[lang])
    text = text.lower()
    if "chat_spelling" in flags and lang == "en":
        text = number_words.expand_chat_spelling(text)
    ko_flags = flags if lang == "ko" else frozenset()
    if "strip_latin_gloss" in ko_flags:
        text = strip_latin_gloss(text)
    if numbers:
        text = normalize_numbers(text, lang, profile)
    if "ko_vowel_merge" in ko_flags:
        text = ko_vowel_merge(text)
    if lang in WER_LANGUAGES:
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        text = re.sub(r"\s+", " ", text).strip()
        return text.replace("_", " ")
    text = re.sub(r"\s+", "", text)
    return re.sub(r"[^\w]", "", text)


def _normalized(text: str, lang: str, profile: str, numbers: bool = True) -> str:
    return normalize_text(expand_symbols(text, lang, profile), lang, profile, numbers)


def prepare(reference: str, hypothesis: str, lang: str, profile: str = DEFAULT_PROFILE) -> Tuple[str, str]:
    """Profile steps applied to the raw texts before any tokenisation."""
    reference, hypothesis = reference or "", hypothesis or ""
    if lang == "ja" and "ja_strip_source_note" in profile_flags(profile):
        return strip_ja_source_note(reference), strip_ja_source_note(hypothesis)
    return reference, hypothesis


def word_tokens(ref: str, hyp: str, lang: str, profile: str = DEFAULT_PROFILE) -> Tuple[List[str], List[str]]:
    """Tokens of the "WER" figure: words, or characters for character-scored languages."""
    ref_n, hyp_n = _normalized(ref, lang, profile), _normalized(hyp, lang, profile)
    if "join_compounds" in profile_flags(profile):
        squashed = [re.sub(r"[^\w]", "", t.replace(" ", "")) for t in (ref_n, hyp_n)]
        if squashed[0] and squashed[0] == squashed[1]:
            return ref_n.split() or [ref_n], ref_n.split() or [ref_n]
    if lang in CER_LANGUAGES:
        return list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", ""))
    return ref_n.split(), hyp_n.split()


_JA_PUNCT = re.compile(r"[^\w぀-ゟ゠-ヿ一-鿿\s]")


def japanese_reading(text: str) -> str:
    """Hiragana reading of mixed kanji / kana / Latin text, without whitespace."""
    try:
        from pykakasi import kakasi
    except ImportError as exc:
        raise RuntimeError("Japanese CER needs pykakasi: pip install pykakasi") from exc
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"\s+", " ", _JA_PUNCT.sub(" ", text)).strip()
    converter = kakasi()
    converter.setMode("H", "H")
    converter.setMode("K", "H")
    converter.setMode("J", "H")
    converter.setMode("a", "a")
    return re.sub(r"\s+", "", converter.getConverter().do(text))


def _pinyin(text: str, per_syllable: bool) -> List[str]:
    """Tonal pinyin (TONE3): one token per syllable, or the letters of the joined string."""
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise RuntimeError("Chinese phonetic CER needs pypinyin: pip install pypinyin") from exc
    if per_syllable:
        return lazy_pinyin(text or "", style=Style.TONE3, errors=lambda x: list(x))
    return list("".join(lazy_pinyin(text or "", style=Style.TONE3, errors=lambda x: x)))


def char_tokens(ref: str, hyp: str, lang: str, profile: str = DEFAULT_PROFILE) -> Tuple[List[str], List[str]]:
    """Tokens of the CER figure (kana reading for Japanese, pinyin under the Chinese phonetic profiles)."""
    flags = profile_flags(profile)
    if lang == "ja":
        if "ja_num_v2" in flags:
            ref, hyp = _ja_num_normalize(ref), _ja_num_normalize(hyp)
        return list(japanese_reading(ref)), list(japanese_reading(hyp))
    if lang == "zh" and "zh_phonetic" in flags:
        numbers = True
        if "zh_num_canon" in flags:
            ref, hyp, numbers = zh_num_canon(ref or ""), zh_num_canon(hyp or ""), False
        ref_n = _normalized(ref, lang, profile, numbers).replace(" ", "")
        hyp_n = _normalized(hyp, lang, profile, numbers).replace(" ", "")
        per_syllable = "zh_syllable" in flags
        return _pinyin(ref_n, per_syllable), _pinyin(hyp_n, per_syllable)
    return (list(_normalized(ref, lang, profile).replace(" ", "")),
            list(_normalized(hyp, lang, profile).replace(" ", "")))
