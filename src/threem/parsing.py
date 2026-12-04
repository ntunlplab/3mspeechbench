"""Answer extraction for multiple-choice replies.

Two parsers are provided:

* :func:`parse_mcqa_answer` -- the rule-based parser used for Spoken Global MMLU in
  the paper (internally "parser v2", extended with English option-text matching and
  recorded as ``PARSER_VERSION = 3``). It prefers an explicit ``Answer: X`` line,
  takes the LAST match of a rule (the prompt asks for the answer on the last line),
  respects word boundaries, understands localized answer keywords, ``$A$`` /
  ``\\boxed{X}`` and replies that quote the option text instead of the letter, and
  leaves multi-letter answers ("Answer: B, C") unparsed.
* :func:`parse_mcqa_answer_v1` -- the earlier, simpler parser. The paper's Spoken
  CVQA numbers were produced with it; it is kept so they can be reproduced.

``parse_mcqa_answer`` returns ``(letter or None, method)``; ``method`` names the rule
that fired so analyses can separate letter-based parses from option-text ones.
"""
import re
import unicodedata

PARSER_VERSION = 3

# Stored by some back-ends in place of an empty reply; scored as unanswered.
NO_TEXT_OUTPUT = "[[no-text-output]]"

# Option-text matching is for short answers that quote the option instead of the
# letter. In long reasoning a single quoted option is usually discussion, not a pick.
OPTION_TEXT_MAX_CHARS = 1500

# markdown / LaTeX / quote / bracket / list-bullet noise before the letter
_P = r"[\s\*_\(\[\{\"'“”「『（$\\\-•]*"

# Latin keywords need a left boundary ("dans", "sans"); CJK ones follow other CJK text.
_ANS_KW = (
    r"(?<!\w)(?i:final\s+answer|answer|ans|respuesta|r[ée]ponse|antwort|risposta|resposta)"
    r"|答案|答え|回答|解答|正解|정답|답|उत्तर"
)
_OPT_KW = r"(?<!\w)(?i:option|choice|opci[óo]n|opzione|op[çc][ãa]o)|选项|選項|選択肢|선택지|विकल्प"

# A choice letter. Uppercase must not start a word; lowercase only with option
# markup: "(d)", "a)", or "option b" followed by punctuation / end of text.
_LETTER = (
    r"(?:\(\s*([ABCDabcd])\s*\)"
    r"|([abcd])\)"
    r"|([ABCD])(?![A-Za-z0-9]))"
)
_OPT_LETTER = (
    rf"(?:(?:{_OPT_KW})\s*{_P}([abcd])(?=\s*[\)\.,:;]|\s*$)"
    rf"|(?:(?:{_OPT_KW})\s*{_P})?{_LETTER})"
)

# Tried in order; within a rule the LAST match wins.
_RULES = [
    ("double_bracket", re.compile(r"\[\[\s*([ABCDabcd])\s*\]\]")),
    ("boxed", re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*(?:([ABCD])\b|([abcd])[\.\)])")),
    # the format the prompt asks for: "Answer: X"
    ("answer_line", re.compile(rf"(?:{_ANS_KW})\s*[\*_]*\s*[:：\-–—=]\s*{_P}{_OPT_LETTER}")),
    # prose: "the (correct) answer is X", "The answer is: (B) Bartholin." (phi-4), "答えは(d)です"
    ("answer_is", re.compile(
        rf"(?:{_ANS_KW})\s*(?:(?i:is|would\s+be|should\s+be|es|est|è|é|ist)(?!\w)|是|为|為|は)"
        rf"\s*[:：\-–—]?\s*{_P}{_OPT_LETTER}")),
    ("correct_option", re.compile(
        rf"(?<!\w)(?i:(?:correct|right|best)\s+(?:option|choice))\s*(?i:is)?\s*[:：]?\s*{_P}{_LETTER}")),
]
# "the answer is A, B, C, and D" / "Answer: B e C": a multi-select, not one pick
_MULTI = re.compile(
    r"\s*(?:[,/&、，]|(?i:and|or|et|ou|y|o|e|und|oder)(?!\w)|和|或|及|与|と)"
    r"\s*[\(\*]*[ABCD](?![A-Za-z0-9])")
# Kimi copies the prompt's "$LETTER$" placeholder into its answer
_TEMPLATE = re.compile(r"\$?\bLETTER\b\$?")
_ANS_CUE = re.compile(_ANS_KW)
_OPTION_MENTION = re.compile(
    rf"(?:{_OPT_KW})\s*{_P}(?:([abcd])(?=\s*[\)\.,:;]|\s*$)|{_LETTER})")
_LEADING = re.compile(r"^\s*[\*\(]*([ABCD])[\)\.:：]\s", re.M)
_BRACKET = re.compile(r"\[\s*([ABCD])\s*\]")
_TRAILING = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z]).{0,10}$", re.S)
_STANDALONE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")


def _letter(m):
    return next(g for g in m.groups() if g).upper()


def _norm(s):
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _match_options(text, options):
    t = _norm(text)
    hits = {k: o for k, o in options.items() if len(o) >= 3 and o in t}
    # "zero" must not count when "zero has no inverse" also matched
    return [k for k, o in hits.items() if not any(o != o2 and o in o2 for o2 in hits.values())]


def _last(rx, s):
    m = None
    for m in rx.finditer(s):
        pass
    return m


def parse_mcqa_answer(text, options=None, cross_options=None):
    """options: {'A': text, ...} in the question's language, or None.
    cross_options: the same item's English options when the question is not English."""
    if not text:
        return None, "empty"
    s = _TEMPLATE.sub(" ", text).strip()
    for name, rx in _RULES:
        m = _last(rx, s)
        if m:
            if name in ("answer_line", "answer_is") and _MULTI.match(s, m.end()):
                return None, "multi_letter"
            return _letter(m), name

    mentions = {_letter(m) for m in _OPTION_MENTION.finditer(s)}
    if len(mentions) == 1:
        return mentions.pop(), "option_mention"

    leads = [m.group(1) for m in _LEADING.finditer(s)]
    if len(set(leads)) == 1 and _LEADING.match(s):
        return leads[0], "leading_letter"

    m = _last(_BRACKET, s)
    if m:
        return m.group(1), "bracket"

    m = _TRAILING.search(s)
    # "not A, B, C, or D." lists several letters at the end -> not an answer
    if m and len(set(_STANDALONE.findall(s[-60:]))) == 1:
        return m.group(1), "trailing_letter"

    if len(s) > OPTION_TEXT_MAX_CHARS:
        return None, "none"
    # Only after an answer keyword: phi-4 often just repeats the question (and
    # with it one option's wording) without answering at all.
    cue = _last(_ANS_CUE, s)
    if options and cue:
        hits = _match_options(s[cue.end():], {k: _norm(v) for k, v in options.items() if v})
        if len(hits) == 1:
            return hits[0], "option_text"
    # English wording of a non-English item's option. No keyword gate here: phi-4
    # usually just states its pick ("The first known use of bronze was in the Indus
    # Valley Civilization."), and on phi-4 the ungated picks were as accurate as the
    # gated ones (51% vs 49%) while the gate dropped 60% of them.
    if cross_options:
        hits = _match_options(s[cue.end():] if cue else s,
                              {k: _norm(v) for k, v in cross_options.items() if v})
        if len(hits) == 1:
            return hits[0], "option_text_en"
    return None, "none"


def parse_mcqa_response(text, finish_reason=None, options=None, cross_options=None):
    """Parse one model reply.

    A reply cut off at the output-token limit (``finish_reason == "length"``) counts
    as no answer: it never reached the "Answer: X" line, and what the parser would
    find instead is a mid-reasoning guess ("perhaps the answer is B").
    """
    if finish_reason == "length":
        return None, "truncated"
    return parse_mcqa_answer(text, options, cross_options)


def parse_mcqa_answer_v1(text):
    """Earlier parser (used for the paper's Spoken CVQA numbers).

    Upper-cases the reply and returns the FIRST match of: ``[[X]]``, ``[X]``,
    ``Answer: X``, ``(the) correct answer is X``, or a stand-alone letter within the
    last ten characters. Returns ``(letter or None, "v1")``.
    """
    if not text:
        return None, "empty"
    norm = text.strip().upper()
    for pattern in (
        r"\[\[\s*([ABCD])\s*\]\]",
        r"\[\s*([ABCD])\s*\]",
        r"(?:ANSWER|ANS|答案)\s*[:：\-–]\s*([ABCD])",
        r"(?:THE\s+)?CORRECT\s+ANSWER\s+(?:IS|[:：\-–])\s*([ABCD])",
        r"(?<![A-Z])([ABCD])(?![A-Z]).{0,10}$",
    ):
        match = re.search(pattern, norm)
        if match:
            return match.group(1), "v1"
    return None, "none"


def options_dict(choices):
    """``["...", "...", "...", "..."] -> {"A": ..., "B": ..., "C": ..., "D": ...}``."""
    if not choices:
        return None
    return {letter: text for letter, text in zip("ABCD", choices)}
