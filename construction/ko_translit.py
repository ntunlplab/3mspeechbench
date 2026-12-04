"""Transliteration-tolerant Korean CER (profile suffix ``+translit``).

Korean references keep Latin-script names and terms, while the ASR systems write what
they hear in Hangul. Plain CER counts every such span as wrong even when the audio said
the word correctly. This scorer tokenises exactly like the base profile (a row with
nothing to forgive gets the identical value), aligns reference and transcript characters,
and forgives the edits of a span whose reference side is Latin script when the Hangul
written there sounds like it:

* words and mixed tokens: the consonant skeleton of the Latin (vowels dropped, voicing and
  l/r merged; all-caps parts spelled with Korean letter names) against the skeleton of the
  romanised Hangul; normalised edit distance <= ``SKELETON_TOL``;
* acronyms (one all-caps token of at most ``ACRONYM_MAX`` letters, or one or two letters):
  the Hangul must match the Korean letter-name reading within ``LETTER_TOL``.

Profiles that drop a parenthesised Latin gloss from the reference treat the gloss as
optional: the row is also scored with the gloss kept, and the lower rate wins. The kept
gloss lengthens the reference, so rows are weighted by ``base_N``, the reference length
under the profile itself.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import text_norm

SKELETON_TOL = 0.34
FUZZY_MIN_LEN = 4   # shorter consonant skeletons must match exactly
LETTER_TOL = 0.34
ACRONYM_MAX = 6
LETTER_NAMES = {
    "a": "에이", "b": "비", "c": "씨", "d": "디", "e": "이", "f": "에프", "g": "지", "h": "에이치",
    "i": "아이", "j": "제이", "k": "케이", "l": "엘", "m": "엠", "n": "엔", "o": "오", "p": "피",
    "q": "큐", "r": "알", "s": "에스", "t": "티", "u": "유", "v": "브이", "w": "더블유", "x": "엑스",
    "y": "와이", "z": "제트",
}
VOWEL_READINGS = {"a": "아"}   # a single "a" read as the plain vowel counts too
DIGIT_READINGS = {"0": "yeong", "1": "il", "2": "i", "3": "sam", "4": "sa", "5": "o", "6": "yuk",
                  "7": "chil", "8": "pal", "9": "gu"}
_INITIALS = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
_VOWELS = ["a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we",
           "wi", "yu", "eu", "ui", "i"]
_FINALS = ["", "k", "k", "ks", "n", "nj", "nh", "t", "l", "lk", "lm", "lp", "ls", "lt", "lp", "lh", "m", "p",
           "ps", "t", "t", "ng", "t", "t", "k", "t", "p", "t"]
_LATIN_TOKEN = re.compile(r"[A-Za-z]+")
_KEEP_GLOSS_SUFFIX = "__keep_latin_gloss"


def _edit_distance(a, b) -> int:
    from asr_metrics import edit_distance
    return edit_distance(a, b)


def romanize(text: str) -> str:
    """Revised-Romanization-like reading of Hangul syllables; digits read as Sino-Korean."""
    out = []
    for ch in text:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out.append(_INITIALS[code // 588] + _VOWELS[(code % 588) // 28] + _FINALS[code % 28])
        else:
            out.append(DIGIT_READINGS.get(ch, ch.lower()))
    return "".join(out)


def _collapse(s: str) -> str:
    return re.sub(r"(.)\1+", r"\1", s)


def korean_skeleton(romanized: str) -> str:
    s = romanized.replace("ng", "N").replace("ch", "J")
    table = str.maketrans({"g": "K", "k": "K", "d": "T", "t": "T", "b": "P", "p": "P", "s": "S", "j": "J",
                           "r": "R", "l": "R", "m": "M", "n": "N"})
    return _collapse("".join(c for c in s.translate(table) if c.isupper()))


def english_skeleton(word: str) -> str:
    s = word.lower()
    for a, b in (("ph", "p"), ("th", "t"), ("sh", "s"), ("ch", "j"), ("ck", "k"), ("qu", "k"), ("x", "ks"),
                 ("ng", "n")):
        s = s.replace(a, b)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("q", "k")
    table = str.maketrans({"g": "K", "k": "K", "d": "T", "t": "T", "b": "P", "p": "P", "f": "P", "v": "P",
                           "s": "S", "z": "J", "j": "J", "r": "R", "l": "R", "m": "M", "n": "N"})
    return _collapse("".join(c for c in s.translate(table) if c.isupper()))


def _norm_dist(a: str, b: str) -> float:
    if not a and not b:
        return 0.0
    return _edit_distance(list(a), list(b)) / max(len(a), len(b))


def _align(ref: List[str], hyp: List[str]) -> List[Tuple[str, int, int]]:
    """Levenshtein alignment as (op, ref_index, hyp_index); op in E/S/D/I (index -1 = none)."""
    R, H = len(ref), len(hyp)
    dp = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(1, R + 1):
        dp[i][0] = i
    for j in range(1, H + 1):
        dp[0][j] = j
    for i in range(1, R + 1):
        ri, row, prev = ref[i - 1], dp[i], dp[i - 1]
        for j in range(1, H + 1):
            row[j] = prev[j - 1] if ri == hyp[j - 1] else 1 + min(prev[j - 1], prev[j], row[j - 1])
    ops, i, j = [], R, H
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("E", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("S", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", i - 1, -1))
            i -= 1
        else:
            ops.append(("I", -1, j - 1))
            j -= 1
    return ops[::-1]


def _latin_runs(ref: List[str]) -> List[Tuple[int, int]]:
    runs, start = [], None
    for i, ch in enumerate(ref + [""]):
        latin = "a" <= ch <= "z"
        if latin and start is None:
            start = i
        elif not latin and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _original_parts(reference: str) -> List[Tuple[str, bool]]:
    """Latin letters of the original reference in order, each with an all-caps-token flag."""
    parts = []
    for tok in _LATIN_TOKEN.findall(reference):
        caps = tok.isupper() and len(tok) <= ACRONYM_MAX
        parts.extend((c.lower(), caps) for c in tok)
    return parts


def _score_one(reference: str, hypothesis: str, profile: str) -> Dict:
    ref, hyp = text_norm.char_tokens(reference or "", hypothesis or "", "ko", profile)
    plain_dist = float(_edit_distance(ref, hyp))
    n_ref = float(len(ref))
    plain_value = plain_dist / max(1.0, n_ref)
    result = {"value": plain_value, "value_N": n_ref, "dist": plain_dist, "plain_value": plain_value,
              "forgiven": 0.0}
    runs = _latin_runs(ref)
    if not runs or not hyp:
        return result

    ops = _align(ref, hyp)
    parts = _original_parts(reference or "")
    orig_seq = [c for c, _ in parts]
    # a stripped gloss removes letters from the normalised reference; match the rest in order
    caps_of: Dict[int, bool] = {}
    k = 0
    for i, c in enumerate(ref):
        if "a" <= c <= "z":
            while k < len(orig_seq) and orig_seq[k] != c:
                k += 1
            caps_of[i] = parts[k][1] if k < len(orig_seq) else False
            k += 1

    def normalise_like_hyp(text: str) -> str:
        return "".join(text_norm.char_tokens(text, text, "ko", profile)[1])

    forgiven = 0
    for r0, r1 in runs:
        idx = [n for n, (op, i, _) in enumerate(ops) if r0 <= i < r1]
        lo, hi = idx[0], idx[-1]
        while lo > 0 and ops[lo - 1][0] == "I":
            lo -= 1
        while hi + 1 < len(ops) and ops[hi + 1][0] == "I":
            hi += 1
        region = ops[lo:hi + 1]
        cost = sum(op != "E" for op, _, _ in region)
        if cost == 0:
            continue
        latin = "".join(ref[r0:r1])
        heard = "".join(hyp[j] for op, _, j in region if j >= 0)
        caps = [caps_of.get(i, False) for i in range(r0, r1)]
        if all(caps) or len(latin) <= 2:
            expected = normalise_like_hyp("".join(LETTER_NAMES[c] for c in latin))
            ok = heard == latin or (bool(heard) and _norm_dist(expected, heard) <= LETTER_TOL)
            if not ok and latin in VOWEL_READINGS:
                ok = heard == normalise_like_hyp(VOWEL_READINGS[latin])
        else:
            ref_skel, pieces, n = "", [], 0
            while n < len(latin):              # split into all-caps and lower-case pieces
                m = n
                while m < len(latin) and caps[m] == caps[n]:
                    m += 1
                pieces.append((latin[n:m], caps[n]))
                n = m
            for piece, is_caps in pieces:
                ref_skel += (korean_skeleton(romanize("".join(LETTER_NAMES[c] for c in piece)))
                             if is_caps else english_skeleton(piece))
            ref_skel = _collapse(ref_skel)
            hyp_skel = korean_skeleton(romanize(heard))
            if len(ref_skel) < FUZZY_MIN_LEN:   # short words need an exact skeleton
                ok = bool(ref_skel) and ref_skel == hyp_skel
            else:
                ok = _norm_dist(ref_skel, hyp_skel) <= SKELETON_TOL
        if ok:
            forgiven += cost

    dist = plain_dist - forgiven
    result.update(dist=dist, forgiven=float(forgiven), value=dist / max(1.0, n_ref))
    return result


def _keep_gloss_twin(profile: str) -> Optional[str]:
    if "strip_latin_gloss" not in text_norm.profile_flags(profile):
        return None
    twin = f"{profile}{_KEEP_GLOSS_SUFFIX}"
    return twin if twin in text_norm.PROFILES else None


@lru_cache(maxsize=500_000)
def score(reference: str, hypothesis: str, profile: str = "unified_sym_num_ko_v2") -> Dict:
    """Transliteration-tolerant CER of one Korean row.

    Returns ``value`` (tolerant rate), ``base_N`` (reference length under the profile itself;
    the row weight), ``strict_value`` (rate under the profile with nothing forgiven) and
    ``forgiven`` (number of forgiven edits). Results are cached; treat the dict as read-only.
    """
    profile = text_norm.base_profile(profile)
    base = best = _score_one(reference, hypothesis, profile)
    twin = _keep_gloss_twin(profile)
    if twin and text_norm.LATIN_GLOSS.search(reference or ""):
        alt = _score_one(reference, hypothesis, twin)
        if alt["value"] < best["value"] - 1e-12:
            best = alt
    return {**best, "base_N": base["value_N"], "strict_value": base["plain_value"]}
