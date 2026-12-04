#!/usr/bin/env python3
"""WER / CER, the two-system merge and the item-level ASR error (pure Python).

* ``compute_wer_cer``  error rates of one transcript against its reference;
* ``primary_error``    CER for Chinese, Japanese and Korean, WER for every other language;
* ``merge_backends``   per segment, the lower error of the two ASR systems;
* ``item_error``       reference-length-weighted mean of the segment errors of one item.

Run ``python asr_metrics.py --selftest`` to check the normalisation and the metrics.
"""

from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Optional, Sequence

import text_norm
from config import ASR_ERROR_THRESHOLD, CER_LANGUAGES, get_language


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Unit-cost Levenshtein distance with a rolling row (memory O(min(len)))."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    a, b = (ref, hyp) if len(hyp) <= len(ref) else (hyp, ref)
    prev = list(range(len(b) + 1))
    cur = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur[0] = i
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            cur[j] = prev[j - 1] if ai == b[j - 1] else 1 + min(prev[j - 1], prev[j], cur[j - 1])
        prev, cur = cur, prev
    return prev[len(b)]


def error_rate(ref: Sequence[str], hyp: Sequence[str]) -> float:
    """Edit distance over the reference length (an empty reference counts as length 1)."""
    return edit_distance(ref, hyp) / max(1, len(ref))


def compute_wer_cer(reference: str, hypothesis: str, lang: str) -> Dict[str, float]:
    """``wer``/``cer`` and their reference lengths ``wer_N``/``cer_N``."""
    get_language(lang)
    ref_w, hyp_w = text_norm.word_tokens(reference, hypothesis, lang)
    ref_c, hyp_c = text_norm.char_tokens(reference, hypothesis, lang)
    return {
        "wer": error_rate(ref_w, hyp_w), "wer_N": float(len(ref_w)),
        "cer": error_rate(ref_c, hyp_c), "cer_N": float(len(ref_c)),
    }


def primary_metric(lang: str) -> str:
    return "cer" if lang in CER_LANGUAGES else "wer"


def primary_error(reference: str, hypothesis: str, lang: str) -> Dict[str, float]:
    """``{"error", "n"}`` under the primary metric of the language."""
    scores = compute_wer_cer(reference, hypothesis, lang)
    metric = primary_metric(lang)
    return {"error": scores[metric], "n": scores[f"{metric}_N"]}


def merge_backends(qwen: Optional[dict], omni: Optional[dict]) -> dict:
    """Per-segment merge: the system with the lower error wins, Qwen3-ASR on ties.

    Each argument is ``{"error", "n", "hypothesis"}`` or ``None`` when that system returned
    no transcript. ``ok`` is True only when both systems returned one.
    """
    available = [(name, score) for name, score in (("qwen", qwen), ("omni", omni)) if score is not None]
    if not available:
        return {"error": 1.0, "n": 0.0, "backend": None, "hypothesis": "", "ok": False}
    name, best = min(available, key=lambda pair: pair[1]["error"])
    return {"error": float(best["error"]), "n": max(float(best["n"]), 0.0), "backend": name,
            "hypothesis": best.get("hypothesis", ""), "ok": len(available) == 2}


def item_error(segments: Iterable[dict]) -> Dict[str, float]:
    """Length-weighted item error: ``sum(error * n) / sum(n)`` over the item's segments."""
    segments = list(segments)
    total_n = sum(float(seg["n"]) for seg in segments)
    if total_n == 0:
        return {"error": float("nan"), "n": 0.0}
    distance = sum(float(seg["error"]) * float(seg["n"]) for seg in segments)
    return {"error": distance / total_n, "n": total_n}


def item_passes(error: float, all_ok: bool, threshold: float = ASR_ERROR_THRESHOLD) -> bool:
    """An item passes when both systems transcribed every segment and its error is below the threshold."""
    return bool(all_ok) and error == error and error < threshold


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def selftest() -> None:
    checks: List[tuple] = []

    def check(name: str, got, want) -> None:
        ok = abs(got - want) < 1e-9 if isinstance(want, float) else got == want
        checks.append((name, ok, got, want))

    check("edit distance kitten/sitting", edit_distance(list("kitten"), list("sitting")), 3)
    check("edit distance empty ref", edit_distance([], list("abc")), 3)
    check("edit distance symmetric", edit_distance(list("abcdef"), list("azced")),
          edit_distance(list("azced"), list("abcdef")))

    check("en normalise", text_norm.normalize_text("Hello, World!  It's agent 007 .", "en"),
          "hello world it s agent 7")
    check("en digits to words", text_norm.expand_symbols("It costs $1,200 or 50%.", "en"),
          "It costs one thousand two hundred dollars or fifty percent .")
    check("en int words", text_norm.int_to_english_words(2_000_015), "two million fifteen")
    check("zh normalise", text_norm.normalize_text("你好，世界！", "zh"), "你好世界")
    check("zh numerals", text_norm.normalize_text("三百二十五", "zh"), "325")
    check("ko numerals", text_norm.normalize_text("삼십 오", "ko"), "35")
    check("ko percent", text_norm.expand_symbols("5%", "ko"), "5 퍼센트 ")

    check("en wer identical", compute_wer_cer("The cat sat.", "the cat sat", "en")["wer"], 0.0)
    check("en wer one sub", compute_wer_cer("the cat sat on the mat", "the cat sat on a mat", "en")["wer"], 1 / 6)
    check("en wer digits vs words", compute_wer_cer("I have 6 apples", "I have six apples", "en")["wer"], 0.0)
    check("en wer percent", compute_wer_cer("50% of them", "fifty percent of them", "en")["wer"], 0.0)
    check("en wer deletion", compute_wer_cer("a b c d", "a b d", "en")["wer"], 0.25)
    check("en wer insertion", compute_wer_cer("a b", "a x b", "en")["wer"], 0.5)
    check("en cer", compute_wer_cer("abcd", "abed", "en")["cer"], 0.25)
    check("fr wer accents kept", compute_wer_cer("l'été est chaud", "l'ete est chaud", "fr")["wer"], 1 / 4)
    # Devanagari vowel signs are not word characters for ``re``; they act as separators (see README).
    check("hi tokens split at vowel signs", text_norm.word_tokens("यह एक परीक्षण है", "", "hi")[0],
          ["यह", "एक", "पर", "क", "षण", "ह"])
    check("hi wer", compute_wer_cer("यह एक परीक्षण है", "यह एक परीक्षण", "hi")["wer"], 1 / 6)
    check("zh cer one sub", compute_wer_cer("今天天气很好。", "今天天汽很好", "zh")["cer"], 1 / 6)
    check("zh wer equals cer", compute_wer_cer("今天天气很好", "今天天汽很好", "zh")["wer"], 1 / 6)
    check("ko cer spacing ignored", compute_wer_cer("안녕하세요 여러분", "안녕하세요여러분", "ko")["cer"], 0.0)
    check("empty hypothesis", compute_wer_cer("one two", "", "en")["wer"], 1.0)

    check("primary metric zh", primary_metric("zh"), "cer")
    check("primary metric ja", primary_metric("ja"), "cer")
    check("primary metric ko", primary_metric("ko"), "cer")
    check("primary metric de", primary_metric("de"), "wer")
    check("primary error en", primary_error("a b c d", "a b d", "en"), {"error": 0.25, "n": 4.0})

    merged = merge_backends({"error": 0.2, "n": 10, "hypothesis": "q"}, {"error": 0.1, "n": 10, "hypothesis": "o"})
    check("merge takes lower", (merged["error"], merged["backend"], merged["ok"]), (0.1, "omni", True))
    tie = merge_backends({"error": 0.1, "n": 10, "hypothesis": "q"}, {"error": 0.1, "n": 10, "hypothesis": "o"})
    check("merge tie prefers qwen", tie["backend"], "qwen")
    check("merge one missing not ok", merge_backends({"error": 0.0, "n": 3, "hypothesis": "q"}, None)["ok"], False)

    item = item_error([{"error": 0.0, "n": 90}, {"error": 1.0, "n": 10}])
    check("item error weighted", item["error"], 0.1)
    check("item at threshold fails", item_passes(0.1, True), False)
    check("item below threshold passes", item_passes(0.0999, True), True)
    check("item missing backend fails", item_passes(0.0, False), False)

    try:
        import pykakasi  # noqa: F401
    except ImportError:
        print("[skip] Japanese kana CER (pykakasi not installed)")
    else:
        check("ja kana cer kanji vs kana", compute_wer_cer("猫が好き", "ねこがすき", "ja")["cer"], 0.0)

    failed = [c for c in checks if not c[1]]
    for name, ok, got, want in checks:
        print(f"[{'ok' if ok else 'FAIL'}] {name}" + ("" if ok else f": got {got!r}, want {want!r}"))
    print(f"{len(checks) - len(failed)}/{len(checks)} checks passed")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="run the built-in checks")
    parser.add_argument("--lang", help="ISO code, with --reference and --hypothesis")
    parser.add_argument("--reference")
    parser.add_argument("--hypothesis")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.lang and args.reference is not None and args.hypothesis is not None:
        print(compute_wer_cer(args.reference, args.hypothesis, args.lang))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
