#!/usr/bin/env python3
"""Regenerate the items flagged by the ASR gate, re-validate them and promote the passing ones.

For one speaker and every flagged item (``passed: false`` in the ``--items`` file written
by ``asr_gate.py``):

1. The clips of the item are ordered by their error mass (error x reference length), worst first.
2. For each recipe in turn (lower-temperature settings with a fixed seed, see
   ``config.REGEN_RECIPES``), the clips are re-synthesised one at a time. Digits, ``$`` and
   ``%`` in the text are written out as words first. Every candidate is transcribed by the
   ASR systems and its speaker similarity is measured. After each candidate the item error
   is recomputed with the candidates so far in place of the originals; the search stops as
   soon as the item passes: every system returned a transcript for every candidate, and
   the item error is below the threshold and below the original item error.
3. Speaker gate, per speaker (``config.ASV_GATE``): either the median speaker similarity of the
   selected candidates must be at least the median similarity of all original clips of the
   items that passed, minus 0.03; or ("paired") the median of (candidate - the clip it replaces)
   must be at least -0.03, counting only clips long enough for the similarity to be reliable.
4. With ``--promote`` and a passing speaker gate, each selected candidate replaces its
   original clip (the original is copied to ``<work-dir>/backups`` first). Items without a
   passing candidate keep their original audio.

The search is resumable: finished items are read back from ``<work-dir>/results.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
from pathlib import Path
from typing import Dict

import asr_gate
import asr_metrics
import asv_gate
import config as C
import number_words
import text_norm
import tts_common as T

_DIGIT_OR_SYMBOL = re.compile(r"[0-9$%]")


_VERBALISERS = {
    "zh": number_words.zh_verbalize_numbers, "es": number_words.es_verbalize_numbers,
    "pt": number_words.pt_verbalize_numbers, "fr": number_words.fr_verbalize_numbers,
    "it": number_words.it_verbalize_numbers, "de": number_words.de_verbalize_numbers,
    "hi": number_words.hi_verbalize_numbers,
}


def tts_text(reference: str, lang: str, chat_spelling: bool = False) -> str:
    """Text handed to the TTS model for one clip.

    The model reads digits unreliably, so a text with digits, ``$`` or ``%`` is written out with the
    expansion the scorer applies to both sides. French and German initialisms are spelled with
    letter names, Korean and Japanese parenthesised Latin glosses are dropped, and (for profiles
    with chat spelling) informal English spellings are replaced by the spoken form.
    """
    reference = str(reference)
    if lang == "en" and chat_spelling:
        reference = number_words.expand_chat_spelling(reference)
    if lang in ("fr", "de"):
        reference = number_words.expand_acronyms(reference, {"fr": "French", "de": "German"}[lang])
    has_gloss = bool(text_norm.LATIN_GLOSS.search(reference))
    if lang == "ko" and (has_gloss or _DIGIT_OR_SYMBOL.search(reference)):
        return number_words.ko_verbalize_numbers(text_norm.strip_latin_gloss(reference))
    if lang == "ja" and (has_gloss or _DIGIT_OR_SYMBOL.search(reference)):
        return number_words.ja_verbalize_numbers(text_norm.strip_latin_gloss(reference))
    if not _DIGIT_OR_SYMBOL.search(reference):
        return reference
    if lang == "zh":
        return number_words.zh_verbalize_numbers(reference)
    if lang in _VERBALISERS:
        return re.sub(r"[ \t]+", " ", _VERBALISERS[lang](reference)).strip()
    if lang != "en":
        return reference
    expanded = text_norm.expand_symbols(reference, lang)
    expanded = re.sub(r",(?=\S)", ", ", expanded)   # "four,five hundred" -> a natural pause
    return re.sub(r"[ \t]+", " ", expanded).strip()


def stable_seed(run_id: str, speaker: str, item_id: str, segment: str, recipe: str) -> int:
    """Seed derived from the clip identity and the recipe, so every candidate can be reproduced."""
    identity = "\0".join((run_id, speaker, item_id, segment, recipe)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(identity).digest()[:4], "big")


def candidate_passes(original_error: float, new_error: float, all_ok: bool, threshold: float) -> bool:
    return bool(all_ok) and new_error == new_error and new_error < threshold and new_error < original_error


def current_item_error(item: dict, replacements: Dict[str, dict]) -> float:
    rows = [replacements.get(seg["segment"], seg) for seg in item["segments"]]
    return asr_metrics.item_error(rows)["error"]


def search_item(item: dict, args: argparse.Namespace, model, backends, verifier, reference_emb) -> dict:
    """Run the recipe ladder for one flagged item and return its result record."""
    speaker, item_id, lang = str(item["speaker"]), str(item["item_id"]), item["lang"]
    original_error = float(item["error"])
    ordered = sorted(item["segments"], key=lambda seg: (-float(seg["error"]) * float(seg["n"]), seg["segment"]))
    recipes = C.REGEN_RECIPES[args.recipe]
    if original_error < C.REGEN_SINGLE_RECIPE_BELOW[args.dataset]:
        recipes = recipes[:1]
    silence = C.MCQA_SEGMENT_SILENCE_SEC if args.task == "mcqa" else C.ARTICLE_SEGMENT_SILENCE_SEC

    result = {"lang": lang, "speaker": speaker, "item_id": item_id, "original_error": original_error,
              "status": "exhausted", "new_error": None, "recipe": None, "selected": [],
              "original_cosines": {seg["segment"]: verifier.similarity(reference_emb, Path(seg["wav"]))
                                   for seg in item["segments"]}}
    chat_spelling = "chat_spelling" in text_norm.profile_flags(args.scoring.profile(lang))

    for rank, tts_config in enumerate(recipes):
        recipe = f"P{rank + 1}-full"
        replacements: Dict[str, dict] = {}
        for seg in ordered:
            candidate = (args.work_dir / "candidates" / speaker / hashlib.sha256(item_id.encode()).hexdigest()[:16]
                         / recipe / f"{seg['segment']}.wav")
            seed = stable_seed(args.run_id, speaker, item_id, seg["segment"], recipe)
            try:
                written = T.synthesize(model, lang, tts_text(seg["reference"], lang, chat_spelling), candidate,
                                     tts_config.with_seed(seed), silence)
            except Exception as exc:
                print(f"[error] synthesis failed for {item_id}/{seg['segment']}: {exc}")
                written = False
            if not written:
                replacements[seg["segment"]] = {**seg, "error": 1.0, "ok": False, "candidate": None}
                continue
            row = {"lang": lang, "speaker": speaker, "item_id": item_id, "segment": seg["segment"],
                   "wav": str(candidate), "reference": seg["reference"]}
            scored = asr_gate.transcribe_and_score([row], backends, args.scoring)[0]
            replacements[seg["segment"]] = {
                "segment": seg["segment"], "reference": seg["reference"], "error": scored["error"],
                "n": scored["n"], "ok": scored["ok"], "candidate": str(candidate), "target": seg["wav"],
                "seed": seed, "cosine": verifier.similarity(reference_emb, candidate),
            }
            new_error = current_item_error(item, replacements)
            if candidate_passes(original_error, new_error, all(r["ok"] for r in replacements.values()),
                                args.threshold):
                result.update(status="passed", new_error=new_error, recipe=recipe,
                              selected=list(replacements.values()))
                return result
    return result


def wav_seconds(path) -> float:
    import soundfile as sf
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


def promote(result: dict, args: argparse.Namespace) -> None:
    """Replace each original clip by its selected candidate, keeping a backup of the original."""
    for choice in result["selected"]:
        target, candidate = Path(choice["target"]), Path(choice["candidate"])
        digest = hashlib.sha256(str(target).encode()).hexdigest()[:16]
        backup = args.work_dir / "backups" / str(result["speaker"]) / f"{target.name}.{digest}.bak"
        if target.exists() and not backup.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, backup)
        temporary = target.with_name(f".{target.name}.promote.{os.getpid()}")
        shutil.copy2(candidate, temporary)
        os.replace(temporary, target)
        if args.task == "mcqa":
            for stale in target.parent.glob("prompt*.wav"):
                stale.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, required=True, help="the --out-items file of asr_gate.py")
    parser.add_argument("--speakers-dir", type=Path, required=True,
                        help="directory with reference clips: <speakers-dir>/<lang>/<speaker>.wav")
    parser.add_argument("--lang", required=True, choices=sorted(C.LANGUAGES))
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--dataset", required=True, choices=sorted(C.DATASET_LANGUAGES),
                        help="selects the synthesis settings, the scoring profile and the ASR systems")
    parser.add_argument("--profile", help="score with this profile instead of the dataset's")
    parser.add_argument("--work-dir", type=Path, required=True, help="candidates, backups and results.jsonl")
    parser.add_argument("--run-id", default="regen", help="mixed into the seeds; keep it fixed to reproduce a run")
    parser.add_argument("--recipe", default="default", choices=sorted(C.REGEN_RECIPES))
    parser.add_argument("--threshold", type=float, default=C.ASR_ERROR_THRESHOLD)
    parser.add_argument("--max-asv-drop", type=float, default=C.ASV_MAX_MEDIAN_DROP)
    parser.add_argument("--asv-gate-mode", choices=["all_rows", "paired"], help="default: by dataset (config.ASV_GATE)")
    parser.add_argument("--asv-min-row-sec", type=float,
                        help="paired gate: only compare clips of at least this duration (default: by dataset)")
    parser.add_argument("--promote", action="store_true", help="install the passing candidates over the originals")
    parser.add_argument("--device", default="cuda")
    asv_gate.add_model_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.task = C.DATASET_TASK[args.dataset]
    args.scoring = asr_gate.Scoring(args.dataset, args.profile)
    default_mode, default_min_sec = C.ASV_GATE[args.dataset]
    args.asv_gate_mode = args.asv_gate_mode or default_mode
    args.asv_min_row_sec = default_min_sec if args.asv_min_row_sec is None else args.asv_min_row_sec
    flagged = [item for item in T.read_jsonl(args.items)
               if item["lang"] == args.lang and str(item["speaker"]) == args.speaker and not item["passed"]]
    results_path = args.work_dir / "results.jsonl"
    results: Dict[str, dict] = ({r["item_id"]: r for r in T.read_jsonl(results_path)}
                                if results_path.exists() else {})
    todo = [item for item in flagged if item["item_id"] not in results]
    print(f"[regen] flagged={len(flagged)} already searched={len(flagged) - len(todo)} to do={len(todo)}")

    if todo:
        reference = T.reference_clip(args.speakers_dir, args.lang, args.speaker)
        model = T.load_tts_model(args.lang, args.device)
        T.prepare_speaker(model, reference)
        backends = asr_gate.load_backends(list(C.RELEASE_BACKENDS[args.dataset]),
                                          "cuda:0" if args.device == "cuda" else args.device)
        verifier = asv_gate.SpeakerVerifier(args.sv_repo, args.sv_config, args.sv_ckpt, args.device)
        reference_emb = verifier.embed(reference)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open("a", encoding="utf-8") as handle:
            for item in todo:
                result = search_item(item, args, model, backends, verifier, reference_emb)
                results[result["item_id"]] = result
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()

    searched = [results[item["item_id"]] for item in flagged if item["item_id"] in results]
    passed = [r for r in searched if r["status"] == "passed"]
    print(f"[regen] passed the ASR gate: {len(passed)}/{len(searched)}")
    if not passed:
        return

    mode, min_sec = args.asv_gate_mode, args.asv_min_row_sec
    if mode == "paired":
        pairs = [(choice["cosine"], r["original_cosines"][choice["segment"]], choice["candidate"], choice["target"])
                 for r in passed for choice in r["selected"]]
        long_enough = [p for p in pairs if min(wav_seconds(p[2]), wav_seconds(p[3])) >= min_sec] if min_sec > 0 else pairs
        used = long_enough if len(long_enough) >= C.ASV_GATE_MIN_PAIRS or min_sec <= 0 else pairs
        gate = asv_gate.paired_gate_passes([(c, o) for c, o, _, _ in used], args.max_asv_drop)
        print(f"[regen] speaker gate (paired, {len(used)} clips): median difference="
              f"{statistics.median(c - o for c, o, _, _ in used):+.4f} -> {'pass' if gate else 'fail'}")
    else:
        baseline = [score for r in passed for score in r["original_cosines"].values()]
        candidates = [choice["cosine"] for r in passed for choice in r["selected"]]
        gate = asv_gate.speaker_gate_passes(baseline, candidates, args.max_asv_drop)
        print(f"[regen] speaker gate: median candidates={statistics.median(candidates):.4f} "
              f"median originals={statistics.median(baseline):.4f} -> {'pass' if gate else 'fail'}")
    if gate and args.promote:
        for result in passed:
            promote(result, args)
        print(f"[regen] promoted {len(passed)} items; re-run assemble_mcqa.py / tts_dialogue.py mix as needed")


if __name__ == "__main__":
    main()
