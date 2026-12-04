"""Text normalisation and tokenisation for ASR scoring (pure Python).

The reference text and the ASR transcript go through the same steps:

1. numbers and symbols are written out where a rule exists for the language
   (English digits, ``$`` and ``%`` as words; Korean ``%`` and unit symbols;
   Chinese decimal points and ``%``);
2. Unicode NFKC and lower-casing;
3. numerals written in Chinese or Sino-Korean number words become Arabic digits;
4. punctuation is removed: replaced by a space for word-scored languages, deleted
   together with all whitespace for character-scored languages.

Languages are identified by ISO 639-1 code. Japanese character tokens are the hiragana
reading of the text (needs the optional ``pykakasi`` package, imported on first use),
so a kanji / kana spelling difference is not an error.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Tuple

from config import CER_LANGUAGES, WER_LANGUAGES

_JA_PUNCT = re.compile(r"[^\w぀-ゟ゠-ヿ一-鿿\s]")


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


def normalize_numbers(text: str, lang: str) -> str:
    """Each rule also fires when its script occurs in a text of another language."""
    if not text:
        return text
    if lang == "zh" or re.search(_CN_NUMERAL_CLASS, text):
        text = _normalize_chinese_numbers(text)
    if lang == "ko" or re.search(_KO_NUMERAL_CLASS, text):
        text = _normalize_korean_numbers(text)
    if lang == "en" or re.search(r"[A-Za-z]", text):
        text = _normalize_english_numbers(text)
    return text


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
_EN_DOLLAR = re.compile(r"\$([\d,]+)")
_EN_NUMBER = re.compile(r"\b\d+\b")


def _expand_english(text: str) -> str:
    text = _DECIMAL_POINT.sub(" point ", text)

    def money(match: re.Match) -> str:
        digits = match.group(1).replace(",", "")
        return f"{int_to_english_words(int(digits))} dollars" if digits else match.group(0)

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


def expand_symbols(text: str, lang: str) -> str:
    """Write digits and symbols the way they are read; identity for other languages."""
    if not text:
        return text
    if lang == "en":
        return _expand_english(text)
    if lang == "ko":
        return _expand_korean(text)
    if lang == "zh":
        return _expand_chinese(text)
    return text


# ---------------------------------------------------------------------------
# Normalisation and tokenisation
# ---------------------------------------------------------------------------

def normalize_text(text: str, lang: str) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = normalize_numbers(text, lang)
    if lang in WER_LANGUAGES:
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        text = re.sub(r"\s+", " ", text).strip()
        return text.replace("_", " ")
    text = re.sub(r"\s+", "", text)
    return re.sub(r"[^\w]", "", text)


def _normalized(text: str, lang: str) -> str:
    return normalize_text(expand_symbols(text or "", lang), lang)


def word_tokens(ref: str, hyp: str, lang: str) -> Tuple[List[str], List[str]]:
    """Tokens of the "WER" figure: words, or characters for character-scored languages."""
    ref_n, hyp_n = _normalized(ref, lang), _normalized(hyp, lang)
    if lang in CER_LANGUAGES:
        return list(ref_n.replace(" ", "")), list(hyp_n.replace(" ", ""))
    return ref_n.split(), hyp_n.split()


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


def char_tokens(ref: str, hyp: str, lang: str) -> Tuple[List[str], List[str]]:
    """Tokens of the CER figure; Japanese is compared on its hiragana reading."""
    if lang == "ja":
        return list(japanese_reading(ref)), list(japanese_reading(hyp))
    return list(_normalized(ref, lang).replace(" ", "")), list(_normalized(hyp, lang).replace(" ", ""))
