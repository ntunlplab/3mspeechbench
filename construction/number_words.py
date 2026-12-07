"""Number words, letter names and chat spellings used by the scoring profiles (pure Python).

Each ``map_symbols_<language>`` function rewrites digits, decimals and percentages to the words a
speaker says, and folds spelling variants of numerals to one form. The scorer applies it to the
reference and to the transcript alike, so a correct reading scores 0 whether the recogniser writes
digits or words. The verbalisers are also what the regeneration step uses to write numbers out
before synthesis.
"""

from __future__ import annotations

import re
from typing import Dict

# --- Japanese ------------------------------------------------------------------------------------
_JA_DIGITS = "〇一二三四五六七八九"
_JA_SMALL_UNITS = ("", "十", "百", "千")


def _ja_section(n: int) -> str:
    out = []
    digits = [int(ch) for ch in str(n)]
    for pos, digit in enumerate(digits):
        unit = _JA_SMALL_UNITS[len(digits) - 1 - pos]
        if digit == 0:
            continue
        if not (digit == 1 and unit):
            out.append(_JA_DIGITS[digit])
        out.append(unit)
    return "".join(out)


def ja_number_words(text: str) -> str:
    """Arabic digit string → Japanese kanji numerals (十百千 within 万/億/兆; 一 dropped before
    十/百/千 but kept before 万/億/兆; no 零 inside numbers). Leading zeros or >16 digits are
    read digit by digit with 〇. Shared by the TTS verbaliser and the ``ja_num_v2`` scorer so
    both sides of the CER land on the same kanji, hence the same kana reading."""
    if text.startswith("0") or len(text) > 16:
        return "".join(_JA_DIGITS[int(ch)] for ch in text)
    n = int(text)
    if n == 0:
        return "ゼロ"
    sections = []
    while n:
        sections.append(n % 10000)
        n //= 10000
    out = []
    for index in range(len(sections) - 1, -1, -1):
        value = sections[index]
        if value == 0:
            continue
        unit = ("", "万", "億", "兆")[index]
        words = "一" if (value == 1 and unit) else _ja_section(value)
        out.append(words + unit)
    return "".join(out)


_JA_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?P<pct>\s*%)?")
_JA_FRACTION = re.compile(r"(?<![\d.,])(\d+)\s*/\s*(\d+)(?![\d.,/])")


def ja_verbalize_numbers(text: str) -> str:
    """Digits/percent/decimals/fractions → kanji reading (the TTS text and the scorer share it)."""
    def fraction(m: re.Match) -> str:
        return f"{ja_number_words(m.group(2))}分の{ja_number_words(m.group(1))}"

    def number(m: re.Match) -> str:
        words = ja_number_words(m.group("int").replace(",", ""))
        if m.group("frac"):
            words += "点" + "".join(_JA_DIGITS[int(ch)] for ch in m.group("frac")[1:])
        if m.group("pct"):
            words += "パーセント"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("マイナス" + words) if (not before or before[-1] in "(（=，,、：:；;") else m.group("neg") + words
        return words

    text = _JA_FRACTION.sub(fraction, text)
    return _JA_NUMBER.sub(number, text)

# --- Chinese and Korean (used to write numbers out before synthesis) -------------------------------
_ZH_DIGITS = "零一二三四五六七八九"
_ZH_SMALL_UNITS = ("", "十", "百", "千")
_ZH_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?(?P<pct>\s*%)?")
_ZH_FRACTION = re.compile(r"(?<![\d.,])(\d+)\s*/\s*(\d+)(?![\d.,/])")


def _zh_section(n: int) -> str:
    """0 < n < 10000 -> Mandarin reading (a zero is read between non-adjacent digits; ten is not prefixed by one)."""
    """0 < n < 10000 → 中文讀法（105 → 一百零五, 1050 → 一千零五十, 15 → 十五）。"""
    out = []
    digits = [int(ch) for ch in str(n)]
    pending_zero = False
    for pos, digit in enumerate(digits):
        unit = _ZH_SMALL_UNITS[len(digits) - 1 - pos]
        if digit == 0:
            pending_zero = bool(out)
            continue
        if pending_zero:
            out.append("零")
            pending_zero = False
        if not (digit == 1 and unit == "十" and not out):
            out.append(_ZH_DIGITS[digit])
        out.append(unit)
    return "".join(out)


def zh_number_words(text: str) -> str:
    """Arabic digit string → Chinese numerals the scorer reads back exactly (二 never 两)."""
    if text.startswith("0") or len(text) > 12:
        return "".join(_ZH_DIGITS[int(ch)] for ch in text)
    n = int(text)
    if n == 0:
        return "零"
    sections = []
    while n:
        sections.append(n % 10000)
        n //= 10000
    out = []
    for index in range(len(sections) - 1, -1, -1):
        value = sections[index]
        if value == 0:
            continue
        if out and value < 1000:
            out.append("零")
        out.append(_zh_section(value))
        out.append(("", "万", "亿", "万亿")[index])
    return "".join(out)


def zh_verbalize_numbers(reference: str) -> str:
    def fraction(m: re.Match) -> str:
        return f"{zh_number_words(m.group(2))}分之{zh_number_words(m.group(1))}"

    def number(m: re.Match) -> str:
        words = zh_number_words(m.group("int").replace(",", ""))
        if m.group("frac"):
            words += "点" + "".join(_ZH_DIGITS[int(ch)] for ch in m.group("frac")[1:])
        if m.group("pct"):
            words = "百分之" + words
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("负" + words) if (not before or before[-1] in "(（=，,、：:；;") else m.group("neg") + words
        return words

    text = _ZH_FRACTION.sub(fraction, reference)
    text = _ZH_NUMBER.sub(number, text)
    return re.sub(r"(?<=[一-鿿]),(?=[一-鿿])", "，", text)


_KO_DIGIT_WORDS = "영일이삼사오육칠팔구"
_KO_SMALL_UNIT_WORDS = ("", "십", "백", "천")


def _ko_section(n: int) -> str:
    out = []
    digits = [int(ch) for ch in str(n)]
    for pos, digit in enumerate(digits):
        unit = _KO_SMALL_UNIT_WORDS[len(digits) - 1 - pos]
        if digit == 0:
            continue
        if not (digit == 1 and unit):
            out.append(_KO_DIGIT_WORDS[digit])
        out.append(unit)
    return "".join(out)


def ko_number_words(text: str) -> str:
    """Arabic digit string → Sino-Korean numerals (일 dropped before 십/백/천 and a leading 만)."""
    if text.startswith("0") or len(text) > 16:
        return "".join(_KO_DIGIT_WORDS[int(ch)] for ch in text)
    n = int(text)
    if n == 0:
        return "영"
    sections = []
    while n:
        sections.append(n % 10000)
        n //= 10000
    out = []
    for index in range(len(sections) - 1, -1, -1):
        value = sections[index]
        if value == 0:
            continue
        words = _ko_section(value)
        unit = ("", "만", "억", "조")[index]
        if value == 1 and unit == "만" and index == len(sections) - 1:
            words = ""
        elif value == 1 and unit in ("억", "조"):
            words = "일"
        out.append(words + unit)
    return "".join(out)


def ko_verbalize_numbers(reference: str) -> str:
    def fraction(m: re.Match) -> str:
        return f"{ko_number_words(m.group(2))}분의 {ko_number_words(m.group(1))}"

    def number(m: re.Match) -> str:
        words = ko_number_words(m.group("int").replace(",", ""))
        if m.group("frac"):
            words += " 점 " + " ".join(_KO_DIGIT_WORDS[int(ch)] for ch in m.group("frac")[1:])
        if m.group("pct"):
            words += " 퍼센트"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("마이너스 " + words) if (not before or before[-1] in "(（=，,、：:；;") else m.group("neg") + words
        end = m.end()
        if end < len(m.string) and "가" <= m.string[end] <= "힣":
            words += " "
        return words

    text = _ZH_FRACTION.sub(fraction, reference)
    text = _ZH_NUMBER.sub(number, text)
    return re.sub(r"[ \t]+", " ", text).strip()


# --- Spanish -------------------------------------------------------------------------------------
_ES_UNITS = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
             "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte",
             "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete",
             "veintiocho", "veintinueve"]
_ES_TENS = {30: "treinta", 40: "cuarenta", 50: "cincuenta", 60: "sesenta", 70: "setenta", 80: "ochenta", 90: "noventa"}
_ES_HUNDREDS = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
                6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}


def _es_below_1000(n: int) -> str:
    if n == 100:
        return "cien"
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(_ES_HUNDREDS[h])
    if r:
        if r < 30:
            parts.append(_ES_UNITS[r])
        else:
            t, u = divmod(r, 10)
            parts.append(_ES_TENS[t * 10] + (f" y {_ES_UNITS[u]}" if u else ""))
    return " ".join(parts)


def es_number_words(text: str) -> str:
    """Digit string → Spanish words (0 … 999 999 999 999). Leading zeros / >12 digits: digit by digit."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_ES_UNITS[int(ch)] for ch in text)
    n = int(text)
    if n < 1000:
        return _ES_UNITS[n] if n < 30 else _es_below_1000(n)
    parts = []
    millions, rest = divmod(n, 1_000_000)
    if millions:
        parts.append("un millón" if millions == 1 else f"{es_number_words(str(millions))} millones")
    thousands, units = divmod(rest, 1000)
    if thousands:
        parts.append("mil" if thousands == 1 else f"{_es_below_1000(thousands)} mil")
    if units:
        parts.append(_es_below_1000(units) if units >= 30 else _ES_UNITS[units])
    return " ".join(parts)


# "4 524 491" / "4.524.491" thousands groups, "0,4" decimals (Spanish comma), "71 %" percents
_ES_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:[ .]\d{3})+|\d+)(?P<frac>,\d+)?(?P<pct>\s*%)?")


def es_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = es_number_words(re.sub(r"[ .]", "", m.group("int")))
        if m.group("frac"):
            words += " coma " + es_number_words(m.group("frac")[1:])
        if m.group("pct"):
            words += " por ciento"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("menos " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _ES_NUMBER.sub(number, text)


def map_symbols_spanish(s: str) -> str:
    s = es_verbalize_numbers(s)
    s = s.replace("%", " por ciento ")
    # "un" (article / apocopated uno) ↔ "uno": applied to both sides, so it never creates an error
    return re.sub(r"\bun\b", "uno", s)

# --- Portuguese (Brazilian spelling, as the recognisers write it: dezesseis, catorze) ---------------
_PT_UNITS = ["zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove", "dez", "onze", "doze",
             "treze", "catorze", "quinze", "dezesseis", "dezessete", "dezoito", "dezenove"]
_PT_TENS = {20: "vinte", 30: "trinta", 40: "quarenta", 50: "cinquenta", 60: "sessenta", 70: "setenta", 80: "oitenta", 90: "noventa"}
_PT_HUNDREDS = {1: "cento", 2: "duzentos", 3: "trezentos", 4: "quatrocentos", 5: "quinhentos", 6: "seiscentos",
                7: "setecentos", 8: "oitocentos", 9: "novecentos"}


def _pt_below_1000(n: int) -> str:
    if n == 100:
        return "cem"
    parts = []
    h, r = divmod(n, 100)
    if h:
        parts.append(_PT_HUNDREDS[h])
    if r:
        if r < 20:
            parts.append(_PT_UNITS[r])
        else:
            t, u = divmod(r, 10)
            parts.append(_PT_TENS[t * 10] + (f" e {_PT_UNITS[u]}" if u else ""))
    return " e ".join(parts)


def pt_number_words(text: str) -> str:
    """Digit string → Portuguese words (0 … 999 999 999 999). Leading zeros / >12 digits: digit by digit."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_PT_UNITS[int(ch)] for ch in text)
    n = int(text)
    if n < 1000:
        return _pt_below_1000(n) if n >= 20 else _PT_UNITS[n]
    parts = []
    millions, rest = divmod(n, 1_000_000)
    if millions:
        parts.append("um milhão" if millions == 1 else f"{pt_number_words(str(millions))} milhões")
    thousands, units = divmod(rest, 1000)
    if thousands:
        parts.append("mil" if thousands == 1 else f"{_pt_below_1000(thousands) if thousands >= 20 else _PT_UNITS[thousands]} mil")
    if units:
        words = _pt_below_1000(units) if units >= 20 else _PT_UNITS[units]
        # "mil e duzentos", "dois mil e vinte", but "mil duzentos e trinta"
        if parts and (units < 100 or units % 100 == 0):
            words = "e " + words
        parts.append(words)
    return " ".join(parts)


# "179.912" / "4 524 491" thousands, "0,313" comma decimals, "120.0" dot decimals (short fraction), "19%"
_PT_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:[ .]\d{3})+(?![\d])|\d+)(?P<frac>,\d+|\.\d{1,2}(?!\d))?(?P<pct>\s*%)?")


def pt_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = pt_number_words(re.sub(r"[ .]", "", m.group("int")))
        if m.group("frac"):
            words += " vírgula " + pt_number_words(m.group("frac")[1:])
        if m.group("pct"):
            words += " por cento"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("menos " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _PT_NUMBER.sub(number, text)


def map_symbols_portuguese(s: str) -> str:
    s = pt_verbalize_numbers(s)
    s = s.replace("%", " por cento ")
    # feminine / variant forms → one canonical spelling on both sides
    s = re.sub(r"\buma\b", "um", s)
    s = re.sub(r"\bduas\b", "dois", s)
    s = re.sub(r"\bquatorze\b", "catorze", s)
    s = re.sub(r"\bdezasseis\b", "dezesseis", s)
    s = re.sub(r"\bdezassete\b", "dezessete", s)
    s = re.sub(r"\bdezanove\b", "dezenove", s)
    return re.sub(r"\bponto\b", "vírgula", s)

# --- French --------------------------------------------------------------------------------------
_FR_UNITS = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix", "onze", "douze",
             "treize", "quatorze", "quinze", "seize", "dix-sept", "dix-huit", "dix-neuf"]
_FR_TENS = {2: "vingt", 3: "trente", 4: "quarante", 5: "cinquante", 6: "soixante"}


def _fr_below_100(n: int) -> str:
    if n < 20:
        return _FR_UNITS[n]
    if n < 70:
        t, u = divmod(n, 10)
        base = _FR_TENS[t]
        if u == 0:
            return base
        if u == 1:
            return f"{base} et un"
        return f"{base}-{_FR_UNITS[u]}"
    if n < 80:                      # 70-79: soixante-dix …
        rest = n - 60
        return "soixante et onze" if rest == 11 else f"soixante-{_FR_UNITS[rest]}"
    rest = n - 80
    if rest == 0:
        return "quatre-vingts"
    return f"quatre-vingt-{_FR_UNITS[rest]}" if rest < 20 else f"quatre-vingt-{_fr_below_100(rest)}"


def _fr_below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    parts = []
    if h == 1:
        parts.append("cent")
    elif h:
        parts.append(f"{_FR_UNITS[h]} cents" if r == 0 else f"{_FR_UNITS[h]} cent")
    if r:
        parts.append(_fr_below_100(r))
    return " ".join(parts) if parts else "zéro"


def fr_number_words(text: str) -> str:
    """Digit string → French words (0 … 999 999 999 999). Leading zeros / >12 digits: digit by digit."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_FR_UNITS[int(ch)] for ch in text)
    n = int(text)
    if n < 1000:
        return _fr_below_1000(n)
    parts = []
    milliards, rest = divmod(n, 1_000_000_000)
    if milliards:
        parts.append(f"{fr_number_words(str(milliards))} milliard" + ("s" if milliards > 1 else ""))
    millions, rest = divmod(rest, 1_000_000)
    if millions:
        parts.append(f"{fr_number_words(str(millions))} million" + ("s" if millions > 1 else ""))
    thousands, units = divmod(rest, 1000)
    if thousands:
        parts.append("mille" if thousands == 1 else f"{_fr_below_1000(thousands)} mille")
    if units:
        parts.append(_fr_below_1000(units))
    return " ".join(parts)


# "4 524 491" / "4.524.491" thousands (also U+202F/U+00A0), "0,313" comma decimals, "79 %" percents
_FR_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:[ \u00a0\u202f.]\d{3})+(?![\d])|\d+)(?P<frac>,\d+)?(?P<pct>[\s\u00a0\u202f]*%)?")


def fr_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = fr_number_words(re.sub(r"[ \u00a0\u202f.]", "", m.group("int")))
        if m.group("frac"):
            words += " virgule " + fr_number_words(m.group("frac")[1:])
        if m.group("pct"):
            words += " pour cent"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("moins " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _FR_NUMBER.sub(number, text)


def map_symbols_french(s: str, acronyms: bool = True) -> str:
    if acronyms:
        s = expand_acronyms(s, "French")
    s = fr_verbalize_numbers(s)
    s = s.replace("%", " pour cent ")
    # spelling variants on both sides: hyphens/spaces in compound numerals, Belgian/Swiss forms,
    # "cents"/"cent", elision spellings the ASR produces
    s = re.sub(r"\bseptante\b", "soixante-dix", s)
    s = re.sub(r"\bhuitante\b|\boctante\b", "quatre-vingts", s)
    s = re.sub(r"\bnonante\b", "quatre-vingt-dix", s)
    s = re.sub(r"(?<=[a-zéèêà])-(?=[a-zéèêà])", " ", s)     # dix-sept → dix sept (both sides)
    s = re.sub(r"\bcents\b", "cent", s)
    s = re.sub(r"\bvingts\b", "vingt", s)
    return s

# --- Italian -------------------------------------------------------------------------------------
_IT_UNITS = ["zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci", "undici",
             "dodici", "tredici", "quattordici", "quindici", "sedici", "diciassette", "diciotto", "diciannove"]
_IT_TENS = {2: "venti", 3: "trenta", 4: "quaranta", 5: "cinquanta", 6: "sessanta", 7: "settanta", 8: "ottanta", 9: "novanta"}


def _it_below_100(n: int) -> str:
    if n < 20:
        return _IT_UNITS[n]
    t, u = divmod(n, 10)
    base = _IT_TENS[t]
    if u == 0:
        return base
    if u in (1, 8):                       # elision: ventuno, ventotto, trentuno …
        base = base[:-1]
    return base + _IT_UNITS[u]


def _it_below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    if h == 0:
        return _it_below_100(r)
    head = "cento" if h == 1 else _IT_UNITS[h] + "cento"
    if r == 0:
        return head
    if r in (1, 8):                       # centouno, centotto
        head = head[:-1] if r == 8 else head
    return head + _it_below_100(r)


def it_number_words(text: str) -> str:
    """Digit string → Italian words (written as one word, as Italian does)."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_IT_UNITS[int(ch)] for ch in text)
    n = int(text)
    if n < 1000:
        return _it_below_1000(n)
    parts = []
    millions, rest = divmod(n, 1_000_000)
    if millions:
        parts.append("un milione" if millions == 1 else f"{it_number_words(str(millions))} milioni")
    thousands, units = divmod(rest, 1000)
    tail = ""
    if thousands:
        tail = "mille" if thousands == 1 else f"{_it_below_1000(thousands)}mila"
    if units:
        tail += _it_below_1000(units)     # Italian writes it as one word: novemilacinquecento…
    if tail:
        parts.append(tail)
    return " ".join(parts)


_IT_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:[ .]\d{3})+(?![\d])|\d+)(?P<frac>,\d+)?(?P<pct>\s*%)?")


def it_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = it_number_words(re.sub(r"[ .]", "", m.group("int")))
        if m.group("frac"):
            words += " virgola " + it_number_words(m.group("frac")[1:])
        if m.group("pct"):
            words += " per cento"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("meno " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _IT_NUMBER.sub(number, text)


_IT_NUM_WORD = ("zero|uno|due|tre|quattro|cinque|sei|sette|otto|nove|dieci|undici|dodici|tredici|quattordici|"
                "quindici|sedici|diciassette|diciotto|diciannove|vent[ei]?|trent[ai]?|quarant[ai]?|cinquant[ai]?|"
                "sessant[ai]?|settant[ai]?|ottant[ai]?|novant[ai]?|cent[oi]|mille|mila|milion[ei]")
_IT_GLUE = re.compile(rf"\b({_IT_NUM_WORD})\s+(?=({_IT_NUM_WORD})\b)")


def map_symbols_italian(s: str) -> str:
    s = it_verbalize_numbers(s)
    s = s.replace("%", " per cento ")
    s = re.sub(r"\bun\b", "uno", s)
    s = re.sub(r"\buna\b", "uno", s)
    # Italian spells a numeral as one word; ASR sometimes splits it. Glue on both sides.
    for _ in range(4):
        s = _IT_GLUE.sub(r"\1", s)
    return s

# --- Acronyms and initialisms (French, German) ----------------------------------------------------
# The TTS model mis-reads initialisms, so they are spelled out with the language's letter names;
# the same expansion runs on reference and transcript, so scoring stays symmetric whether the
# recogniser writes the acronym or its letter names.
_FR_LETTER = {
    "A": "a", "B": "bé", "C": "cé", "D": "dé", "E": "e", "F": "effe", "G": "gé", "H": "ache",
    "I": "i", "J": "ji", "K": "ka", "L": "elle", "M": "emme", "N": "enne", "O": "o", "P": "pé",
    "Q": "ku", "R": "erre", "S": "esse", "T": "té", "U": "u", "V": "vé", "W": "double vé",
    "X": "ixe", "Y": "i grec", "Z": "zède",
}
_DE_LETTER = {
    "A": "a", "B": "be", "C": "ce", "D": "de", "E": "e", "F": "ef", "G": "ge", "H": "ha",
    "I": "i", "J": "jot", "K": "ka", "L": "el", "M": "em", "N": "en", "O": "o", "P": "pe",
    "Q": "ku", "R": "er", "S": "es", "T": "te", "U": "u", "V": "vau", "W": "we", "X": "iks",
    "Y": "ypsilon", "Z": "zett", "Ä": "ä", "Ö": "ö", "Ü": "ü",
}
# Only unambiguous multi-letter Roman numerals; single letters and forms that double as common
# initialisms (MD, CD, DC, MI, ...) are deliberately excluded.
_ROMAN_SAFE = {"II": 2, "III": 3, "IV": 4, "VI": 6, "VII": 7, "VIII": 8, "IX": 9, "XI": 11, "XII": 12}
_ACRONYM_RE = re.compile(r"(?:\b(?:[A-ZÄÖÜ]\.){2,})|(?:\b[A-ZÄÖÜ]{2,}(?:-[A-ZÄÖÜ]+)?\b)")
_SINGLE_CAP_RE = re.compile(r"(?<![A-Za-zÀ-ÿ])[A-ZÄÖÜ](?![A-Za-zÀ-ÿ])")


def expand_acronyms(text: str, language: str) -> str:
    """Spell out initialisms so the TTS reads them letter by letter.

    Applied symmetrically to reference and hypothesis. A run of all-caps letters becomes the
    language's letter names; a safe Roman numeral becomes its number word instead. Text that is
    predominantly upper case is left alone (it is a shouted sentence, not an acronym).
    """
    if not text:
        return text
    letters = _FR_LETTER if language == "French" else _DE_LETTER if language == "German" else None
    if letters is None:
        return text
    alpha = [c for c in text if c.isalpha()]
    if alpha and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.8 and len(alpha) > 12:
        return text

    def repl(m: re.Match) -> str:
        token = m.group(0).replace(".", "")
        if token in _ROMAN_SAFE:
            n = _ROMAN_SAFE[token]
            return fr_number_words(str(n)) if language == "French" else de_number_words(str(n))
        return " ".join(letters.get(ch, ch) for ch in token if ch != "-")

    text = _ACRONYM_RE.sub(repl, text)

    # A capital standing alone is read as its letter name too ("vitamine D" -> "vitamine dé",
    # "45,X" -> "quarante-cinq ixe"). Multi-letter words are excluded by the look-arounds, so German
    # nouns are untouched.
    def repl_single(m: re.Match) -> str:
        name = letters.get(m.group(0), m.group(0))
        # keep a separator when a digit follows ("B8" -> "bé 8"), or the number verbaliser downstream
        # sees "bé8" and leaves the digit unspoken.
        tail = m.string[m.end():m.end() + 1]
        return name + " " if tail.isdigit() else name

    text = _SINGLE_CAP_RE.sub(repl_single, text)
    return re.sub(r"[ \t]+", " ", text).strip()

# --- German --------------------------------------------------------------------------------------
_DE_UNITS = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "elf",
             "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn", "neunzehn"]
_DE_TENS = {2: "zwanzig", 3: "dreißig", 4: "vierzig", 5: "fünfzig", 6: "sechzig", 7: "siebzig", 8: "achtzig", 9: "neunzig"}


def _de_below_100(n: int) -> str:
    if n < 20:
        return _DE_UNITS[n]
    t, u = divmod(n, 10)
    if u == 0:
        return _DE_TENS[t]
    unit = "ein" if u == 1 else _DE_UNITS[u]      # einundzwanzig, not einsund…
    return f"{unit}und{_DE_TENS[t]}"


def _de_below_1000(n: int) -> str:
    h, r = divmod(n, 100)
    head = "" if h == 0 else ("einhundert" if h == 1 else _DE_UNITS[h] + "hundert")
    return head + (_de_below_100(r) if r else "")


def de_number_words(text: str) -> str:
    """Digit string → German words (one word, units before tens)."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_DE_UNITS[int(ch)] for ch in text)
    n = int(text)
    if n < 1000:
        return _de_below_1000(n) or "null"
    parts = []
    millions, rest = divmod(n, 1_000_000)
    if millions:
        parts.append("eine Million" if millions == 1 else f"{de_number_words(str(millions))} Millionen")
    thousands, units = divmod(rest, 1000)
    if thousands:
        parts.append("eintausend" if thousands == 1 else f"{_de_below_1000(thousands)}tausend")
    if units:
        parts.append(_de_below_1000(units))
    return " ".join(parts)


_DE_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:[ .\u00a0]\d{3})+(?![\d])|\d+)(?P<frac>[,.]\d+)?(?P<pct>[\s\u00a0]*%)?")


def de_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = de_number_words(re.sub(r"[ .\u00a0]", "", m.group("int")))
        if m.group("frac"):
            words += " Komma " + " ".join(_DE_UNITS[int(ch)] for ch in m.group("frac")[1:])
        if m.group("pct"):
            words += " Prozent"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("minus " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _DE_NUMBER.sub(number, text)


def map_symbols_german(s: str, acronyms: bool = True) -> str:
    if acronyms:
        s = expand_acronyms(s, "German")
    s = de_verbalize_numbers(s)
    s = s.replace("%", " Prozent ")
    s = s.replace("ß", "ss")                       # dreißig / dreissig on both sides
    return re.sub(r"\beins(?=und)", "ein", s)

# --- Hindi ---------------------------------------------------------------------------------------
_HI_ONES = ("शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
            "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस "
            "सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
            "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ "
            "अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी "
            "बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे "
            "सत्तानवे अट्ठानवे निन्यानवे").split()


def hi_number_words(text: str) -> str:
    """Digit string → Hindi words (सौ / हज़ार / लाख / करोड़ system)."""
    if text.startswith("0") and len(text) > 1 or len(text) > 12:
        return " ".join(_HI_ONES[int(ch)] for ch in text)
    n = int(text)
    if n < 100:
        return _HI_ONES[n]
    parts = []
    for value, name in ((10_000_000, "करोड़"), (100_000, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        count, n = divmod(n, value)
        if count:
            parts.append(f"{hi_number_words(str(count))} {name}")
    if n:
        parts.append(_HI_ONES[n])
    return " ".join(parts)


_HI_NUMBER = re.compile(r"(?P<neg>(?<![\d.,])-\s*)?(?P<int>\d{1,3}(?:,\d{2,3})+(?![\d])|\d+)(?P<frac>\.\d+)?(?P<pct>\s*%)?")


def hi_verbalize_numbers(text: str) -> str:
    def number(m: re.Match) -> str:
        words = hi_number_words(m.group("int").replace(",", ""))
        if m.group("frac"):
            words += " दशमलव " + " ".join(_HI_ONES[int(ch)] for ch in m.group("frac")[1:])
        if m.group("pct"):
            words += " प्रतिशत"
        if m.group("neg"):
            before = m.string[:m.start()].rstrip()
            words = ("माइनस " + words) if (not before or before[-1] in "(=,;:") else m.group("neg") + words
        return words
    return _HI_NUMBER.sub(number, text)


_HI_NUKTA = str.maketrans({"\u093c": None, "\u0929": "\u0928", "\u0931": "\u0930", "\u0934": "\u0933"})


def map_symbols_hindi(s: str) -> str:
    s = hi_verbalize_numbers(s)
    s = s.replace("%", " प्रतिशत ")
    s = s.translate(_HI_NUKTA)                    # ज़ → ज, ड़ → ड … (ASR spelling varies)
    s = s.replace("\u0949", "\u094b")           # ऑ → ओ
    return s

# --- Chat spelling (English dialogue turns) -------------------------------------------------------
# Informal spellings are read aloud as the standard words and transcribed as the standard words;
# each token is rewritten to the form that is pronounced identically, on both sides.
CHAT_SPELLING: Dict[str, str] = {
    "im": "i'm", "ive": "i've", "ill": "i'll", "id": "i'd", "dont": "don't", "doesnt": "doesn't",
    "didnt": "didn't", "cant": "can't", "couldnt": "couldn't", "wont": "won't", "wouldnt": "wouldn't",
    "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't", "youre": "you're",
    "youve": "you've", "youll": "you'll", "youd": "you'd", "hes": "he's", "shes": "she's",
    "thats": "that's", "theres": "there's", "whats": "what's", "weve": "we've", "theyre": "they're",
    "theyve": "they've", "lets": "let's", "havent": "haven't", "hasnt": "hasn't", "hadnt": "hadn't",
    "shouldnt": "shouldn't", "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "ok": "okay", "yea": "yeah", "yeh": "yeah", "ya": "you", "u": "you", "ur": "your", "r": "are",
    "thx": "thanks", "pls": "please", "plz": "please", "idk": "i don't know", "btw": "by the way",
    "tmrw": "tomorrow", "tmr": "tomorrow", "cuz": "because", "coz": "because", "bc": "because",
    "omg": "oh my god", "lol": "laughing out loud", "brb": "be right back", "b4": "before",
    "2day": "today", "2moro": "tomorrow", "ppl": "people", "msg": "message", "min": "minutes",
    "gr8": "great", "thanx": "thanks", "np": "no problem", "nvm": "never mind", "k": "okay",
    "kk": "okay", "okk": "okay", "okey": "okay", "yup": "yes", "yep": "yes", "nope": "no",
}
_CHAT_TOKEN = re.compile(r"^([^\w]*)([\w']+)([^\w]*)$")


def expand_chat_spelling(text: str) -> str:
    """Rewrite chat spellings to their spoken standard form, token by token, keeping punctuation."""
    out = []
    for token in str(text).split():
        m = _CHAT_TOKEN.match(token)
        if not m:
            out.append(token); continue
        lead, core, trail = m.groups()
        repl = CHAT_SPELLING.get(core.lower())
        out.append(f"{lead}{repl if repl is not None else core}{trail}")
    return " ".join(out)
