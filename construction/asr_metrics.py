#!/usr/bin/env python3
"""WER / CER, the two-system merge and the item-level ASR error (pure Python).

* ``compute_wer_cer``     error rates of one transcript against its reference under a scoring profile;
* ``primary_error``       CER for Chinese, Japanese and Korean, WER for every other language;
* ``merge_backends``      per clip, the lower error of the ASR systems;
* ``item_error``          reference-length-weighted mean of the clip errors of one item;
* ``dialogue_mix_error``  the same over the turns of one rendered dialogue.

Run ``python asr_metrics.py --selftest`` to check the normalisation and the metrics.
"""

from __future__ import annotations

import argparse
from typing import Dict, Iterable, List, Optional, Sequence

import text_norm
from config import ASR_ERROR_THRESHOLD, CER_LANGUAGES, RELEASE_PROFILE, get_language, release_profile


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Unit-cost Levenshtein distance; pure Python with a rolling row unless ``editdistance`` is installed."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    try:  # optional C implementation of the same distance, much faster on whole articles
        import editdistance
    except ImportError:
        pass
    else:
        return int(editdistance.eval(ref, hyp))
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


def compute_wer_cer(reference: str, hypothesis: str, lang: str,
                    profile: str = text_norm.DEFAULT_PROFILE) -> Dict[str, float]:
    """``wer``/``cer`` and their reference lengths ``wer_N``/``cer_N`` under a scoring profile."""
    get_language(lang)
    reference, hypothesis = text_norm.prepare(reference, hypothesis, lang, profile)
    ref_w, hyp_w = text_norm.word_tokens(reference, hypothesis, lang, profile)
    ref_c, hyp_c = text_norm.char_tokens(reference, hypothesis, lang, profile)
    scores = {
        "wer": error_rate(ref_w, hyp_w), "wer_N": float(len(ref_w)),
        "cer": error_rate(ref_c, hyp_c), "cer_N": float(len(ref_c)),
    }
    # WER on one or two words only takes the values 0, 0.5, 1, ...; such references are scored on
    # characters, capped at 1, and keep their word count as weight.
    if "short_ref_cer" in text_norm.profile_flags(profile) and 0 < len(ref_w) <= 2:
        scores["wer"] = min(scores["cer"], 1.0)
    return scores


def primary_metric(lang: str) -> str:
    return "cer" if lang in CER_LANGUAGES else "wer"


def primary_error(reference: str, hypothesis: str, lang: str,
                  profile: str = text_norm.DEFAULT_PROFILE) -> Dict[str, float]:
    """``{"error", "n"}`` under the primary metric of the language.

    A Korean profile ending in ``+translit`` forgives Latin-script terms the recogniser wrote
    in Hangul (``ko_translit.py``); ``strict_error`` then keeps the rate without that tolerance.
    """
    if lang == "ko" and (profile or "").endswith(text_norm.TRANSLIT_SUFFIX):
        import ko_translit
        scored = ko_translit.score(reference or "", hypothesis or "", profile)
        return {"error": scored["value"], "n": scored["base_N"], "strict_error": scored["strict_value"]}
    scores = compute_wer_cer(reference, hypothesis, lang, profile)
    metric = primary_metric(lang)
    return {"error": scores[metric], "n": scores[f"{metric}_N"]}


def merge_backends(scores: Dict[str, Optional[dict]], weight: str = "winner") -> dict:
    """Per-clip merge over the ASR systems: the lower error wins, the first listed system on ties.

    ``scores`` maps a system name to ``{"error", "n", "hypothesis"}`` or to ``None`` when that
    system returned no transcript; list Qwen3-ASR first. A single available transcript is used
    as it is. ``weight`` chooses the reference length that weights the clip inside its item:
    ``"winner"`` (the winning transcript's count) or ``"qwen"`` (the Qwen3-ASR count whenever
    Qwen3-ASR returned a transcript, so a lower clip error can never raise the item error).
    ``ok`` is True only when every listed system returned a transcript.
    """
    available = [(name, score) for name, score in scores.items() if score is not None]
    if not available:
        return {"error": 1.0, "n": 0.0, "backend": None, "hypothesis": "", "ok": False}
    name, best = min(available, key=lambda pair: pair[1]["error"])
    n_source = scores["qwen"] if weight == "qwen" and scores.get("qwen") is not None else best
    return {"error": float(best["error"]), "n": max(float(n_source["n"]), 0.0), "backend": name,
            "hypothesis": best.get("hypothesis", ""), "ok": len(available) == len(scores)}


def item_error(segments: Iterable[dict]) -> Dict[str, float]:
    """Length-weighted item error: ``sum(error * n) / sum(n)`` over the item's clips."""
    segments = list(segments)
    total_n = sum(float(seg["n"]) for seg in segments)
    if total_n == 0:
        return {"error": float("nan"), "n": 0.0}
    distance = sum(float(seg["error"]) * float(seg["n"]) for seg in segments)
    return {"error": distance / total_n, "n": total_n}


def dialogue_mix_error(turns: Iterable[dict], turn_scores: Dict[tuple, dict],
                       male: str, female: str) -> Dict[str, float]:
    """Error of one rendered dialogue (one male-female pairing).

    ``turns`` are ``{"turn_id", "gender"}``; ``turn_scores`` maps ``(turn_id, speaker)`` to the
    ``{"error", "n"}`` of that speaker's recording of the turn. Each turn contributes the
    recording of the voice that reads it in this pairing; turns without a score or with an
    empty reference are left out.
    """
    used = []
    for turn in turns:
        speaker = male if turn["gender"] == "male" else female
        score = turn_scores.get((turn["turn_id"], speaker))
        if score is not None and float(score["n"]) > 0:
            used.append(score)
    return item_error(used)


def item_passes(error: float, all_ok: bool, threshold: float = ASR_ERROR_THRESHOLD) -> bool:
    """An item passes when every system transcribed every clip and its error is below the threshold."""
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

    q, o = {"error": 0.2, "n": 10, "hypothesis": "q"}, {"error": 0.1, "n": 12, "hypothesis": "o"}
    merged = merge_backends({"qwen": q, "omni": o})
    check("merge takes lower", (merged["error"], merged["backend"], merged["n"], merged["ok"]),
          (0.1, "omni", 12.0, True))
    check("merge qwen weight", merge_backends({"qwen": q, "omni": o}, weight="qwen")["n"], 10.0)
    tie = merge_backends({"qwen": {**q, "error": 0.1}, "omni": o})
    check("merge tie prefers qwen", tie["backend"], "qwen")
    one = merge_backends({"qwen": {"error": 0.0, "n": 3, "hypothesis": "q"}, "omni": None})
    check("merge one missing", (one["error"], one["ok"]), (0.0, False))
    check("merge single system", merge_backends({"qwen": q})["ok"], True)
    mix = dialogue_mix_error([{"turn_id": "00", "gender": "male"}, {"turn_id": "01", "gender": "female"}],
                             {("00", "1"): {"error": 0.0, "n": 6}, ("01", "6"): {"error": 0.5, "n": 2},
                              ("01", "1"): {"error": 1.0, "n": 2}}, "1", "6")
    check("dialogue mix error", mix, {"error": 0.125, "n": 8.0})

    item = item_error([{"error": 0.0, "n": 90}, {"error": 1.0, "n": 10}])
    check("item error weighted", item["error"], 0.1)
    check("item at threshold fails", item_passes(0.1, True), False)
    check("item below threshold passes", item_passes(0.0999, True), True)
    check("item missing backend fails", item_passes(0.0, False), False)

    # Scoring profiles: numeral parsers and refinements.
    check("zh v2 digit run", text_norm.normalize_numbers("一九九零年", "zh", "unified_sym_num_zh_phonetic"), "1990年")
    check("zh v2 sections", text_norm.normalize_numbers("三亿五千万", "zh", "unified_sym_num_zh_phonetic"), "350000000")
    check("zh canon year", text_norm.zh_num_canon("二零一六年"), text_norm.zh_num_canon("2016年"))
    check("zh canon mixed unit", text_norm.zh_num_canon("1000万"), text_norm.zh_num_canon("一千万"))
    check("zh canon percent", text_norm.zh_num_canon("17.4%"), text_norm.zh_num_canon("百分之十七点四"))
    check("zh cardinal", text_norm.zh_cardinal(2005), "两千零五")
    check("ko v2 numerals", text_norm.normalize_text("삼억 오천만", "ko", "unified_sym_num_ko_v2"), "350000000")
    check("ko v2 gloss and vowels", text_norm.normalize_text("개루프(open loop)", "ko", "unified_sym_num_ko_v2"), "게루프")
    check("ja source note", text_norm.strip_ja_source_note("本文です。（英語記事 Some (nested) headline）"), "本文です。")
    check("release profile table", (release_profile("crosssum", "ja"), release_profile("global_mmlu", "de")),
          ("unified_sym_num_jasrc", "unified_sym_num_de"))
    check("release profiles implemented", sorted(p for p in set(RELEASE_PROFILE.values())
                                                 if text_norm.base_profile(p) not in text_norm.PROFILES), [])

    # Real reference/transcript pairs of released clips; the expected values are the released ones.
    check("release en 1", primary_error("150 years", "One hundred and fifty years.", "en")["error"], 1 / 4)
    check("release en 2", primary_error("7000 K", "7,000 k.", "en")["error"], 1 / 3)
    check("release en 3", primary_error("20000 years from now ...", "Two thousand years from now.", "en")["error"], 1 / 5)
    ko = "unified_sym_num_ko_v2+translit"
    scored = primary_error("글리코겐 또는 포도당에서 피부르산염 또는 아세틸 CoA.",
                           "글리코겐 또는 포도당에서 피브르산염 또는 아세틸코아.", "ko", ko)
    check("release ko acronym forgiven", (scored["error"], scored["n"], scored["strict_error"]), (1 / 24, 24.0, 4 / 24))
    scored = primary_error("굴곡(Flexion)", "불곡 플렉션.", "ko", ko)
    check("release ko optional gloss", (scored["error"], scored["n"]), (1 / 9, 2.0))
    check("release ko numeral", primary_error("다음 근육 중 제1새궁에서 파생된 것은 어느 것입니까?",
                                              "다음 근육 중 제이세공에서 파생된 것은 어느 것입니까?", "ko", ko)["error"], 2 / 22)
    check("ko translit off", primary_error("굴곡(Flexion)", "불곡 플렉션.", "ko", "unified_sym_num_ko_v2")["error"], 2.0)

    def released(name, reference, hypothesis, lang, profile, error, n=None):
        scored = primary_error(reference, hypothesis, lang, profile)
        check(name, scored["error"], float(error))
        if n is not None:
            check(name + " (weight)", scored["n"], float(n))

    released("release es", "1,3,4", "uno como tres cuatro", "es", "unified_sym_num_es", 1 / 4, 4)
    released("release pt", "48 horas", "Quarente e oito horas.", "pt", "unified_sym_num_pt", 1 / 4, 4)
    released("release fr", "96 heures.", "Neuf ans seize heures.", "fr", "unified_sym_num_fr", 2 / 4, 4)
    released("release fr letter", "B12 icosaèdres", "b 12 icosaèdre", "fr", "unified_sym_num_fr", 2 / 3, 3)
    fr_pair = ("L'individu SCNT n'a pas de matériel génétique.", "L'individu sain n'a pas de matériel génétique.")
    released("release fr earlier revision", *fr_pair, "fr", "unified_sym_num_fr_no_acronyms", 1 / 9, 9)
    released("fr acronym spelled", *fr_pair, "fr", "unified_sym_num_fr", 4 / 12, 12)
    released("release it", "1:05", "uno cinco", "it", "unified_sym_num_it", 1 / 2, 2)
    released("release de", "Glukose-6-Phosphat.", "glukose sechs fosfat", "de", "unified_sym_num_de", 1 / 3, 3)
    released("release de decimal", "2,3", "zwei Komma.", "de", "unified_sym_num_de", 1 / 3, 3)
    released("release hi", "अब से 20000 वर्ष बाद...", "अब से दो हजार वर्ष बाद.", "hi", "unified_sym_num_hi", 2 / 10, 10)
    released("release samsum short turn", "heeey", "He.", "en", "unified_sym_num_samsum_v2", 0.6, 1)
    released("samsum chat spelling", "im ok, u?", "I'm okay, you?", "en", "unified_sym_num_samsum_v2", 0.0, 4)
    released("release cvqa short option", "King Gwanggaeto", "King Guangde.", "en", "unified_sym_num_cvqa_v2", 5 / 14, 2)
    released("cvqa accents and compounds", "Bogotá Hongkong", "bogota hong kong", "en", "unified_sym_num_cvqa_v2", 0.0, 2)

    try:
        import pypinyin  # noqa: F401
    except ImportError:
        print("[skip] Chinese pinyin CER (pypinyin not installed)")
    else:
        zh = "unified_sym_num_zh_phonetic"
        check("release zh pinyin letters", primary_error("咀嚼肌、二腹肌前腹、二腹肌后腹", "雪娟机二夫机前赴二夫机后复", "zh", zh),
              {"error": 7 / 39, "n": 39.0})
        check("zh homophone letters", primary_error("她做了", "他作了", "zh", zh)["error"], 0.0)
        check("zh homophone syllables", primary_error("她做了", "他作了", "zh", "unified_sym_num_zhph")["error"], 0.0)
        check("zh syllable tokens", primary_error("今天天气很好", "今天天汽很好", "zh", "unified_sym_num_zhph"),
              {"error": 0.0, "n": 6.0})
        check("zh syllable misread", primary_error("今天天气很好", "今天天七很好", "zh", "unified_sym_num_zhph")["error"], 1 / 6)
        check("zh syllable numbers", primary_error("2016年有1000万人", "二零一六年有一千万人", "zh", "unified_sym_num_zhph")["error"], 0.0)

    try:
        import pykakasi  # noqa: F401
    except ImportError:
        print("[skip] Japanese kana CER (pykakasi not installed)")
    else:
        check("ja kana cer kanji vs kana", compute_wer_cer("猫が好き", "ねこがすき", "ja")["cer"], 0.0)
        ja = "unified_sym_num_ja"
        check("release ja 1", primary_error("管内の電流は波長の一次関数である", "管内の電流は波長の1時間数である。", "ja", ja),
              {"error": 2 / 26, "n": 26.0})
        check("release ja 2", primary_error("二酸化炭素分圧の低下と水素イオン濃度の上昇",
                                            "二酸化炭素分圧の低下と水素イオン濃度の上昇を。", "ja", ja)["error"], 1 / 32)
        released("release ja digit", "第5脳神経", "第五の神経。", "ja", ja, 1 / 9, 9)
        check("ja source note ignored", primary_error("雨です。（英語記事 Rain today）", "雨です", "ja",
                                                      "unified_sym_num_jasrc")["error"], 0.0)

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
    parser.add_argument("--dataset", help="score with the profile of this dataset (config.RELEASE_PROFILE)")
    parser.add_argument("--profile", help="score with this profile (see text_norm.PROFILES)")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.lang and args.reference is not None and args.hypothesis is not None:
        profile = args.profile or (release_profile(args.dataset, args.lang) if args.dataset
                                   else text_norm.DEFAULT_PROFILE)
        print({"profile": profile, **primary_error(args.reference, args.hypothesis, args.lang, profile)})
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
