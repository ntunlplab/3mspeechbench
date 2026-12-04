"""ROUGE-1 / ROUGE-2 / ROUGE-L F1 with a multilingual tokenizer.

Tokens are lower-cased runs of letters, marks and digits; Chinese, Japanese and
Korean characters are one token each, and combining marks stay attached (Hindi).
(The default tokenizer of the ``rouge_score`` package drops every non-ASCII
character, which zeroes the scores of these languages.) No stemming.
The score of a language is the mean over all rows, times 100.
"""
from __future__ import annotations

import collections
import re
import unicodedata

# Character ranges exactly as used for the paper's ROUGE table.
_CJK = re.compile("[぀-ゟ゠-ヿ㐀-䶿一-鿿豈-﫿가-힯]")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    buffer: list[str] = []
    for ch in str(text).lower():
        if _CJK.match(ch):
            if buffer:
                tokens.append("".join(buffer))
                buffer = []
            tokens.append(ch)
        elif unicodedata.category(ch)[0] in ("L", "M", "N"):
            buffer.append(ch)
        elif buffer:
            tokens.append("".join(buffer))
            buffer = []
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _f1(match: int, n_candidate: int, n_reference: int) -> float:
    if not match or not n_candidate or not n_reference:
        return 0.0
    precision, recall = match / n_candidate, match / n_reference
    return 2 * precision * recall / (precision + recall)


def rouge_n(candidate: list[str], reference: list[str], n: int) -> float:
    if len(candidate) < n or len(reference) < n:
        return 0.0
    c = collections.Counter(tuple(candidate[i:i + n]) for i in range(len(candidate) - n + 1))
    r = collections.Counter(tuple(reference[i:i + n]) for i in range(len(reference) - n + 1))
    return _f1(sum((c & r).values()), sum(c.values()), sum(r.values()))


def rouge_l(candidate: list[str], reference: list[str]) -> float:
    if not candidate or not reference:
        return 0.0
    previous = [0] * (len(reference) + 1)
    for a in candidate:
        current = [0] * (len(reference) + 1)
        for j, b in enumerate(reference, 1):
            current[j] = previous[j - 1] + 1 if a == b else max(previous[j], current[j - 1])
        previous = current
    return _f1(previous[-1], len(candidate), len(reference))


def rouge(candidate: str, reference: str) -> dict[str, float]:
    """ROUGE-1/2/L F1 (0-1) of one summary against its reference."""
    c, r = tokenize(candidate), tokenize(reference)
    return {"rouge1": rouge_n(c, r, 1), "rouge2": rouge_n(c, r, 2), "rougeL": rouge_l(c, r)}
