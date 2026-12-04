#!/usr/bin/env python3
"""Multiple-choice TTS (Spoken Global MMLU, Spoken CVQA).

For one speaker, the question and each of the four options are synthesised as separate
clips, together with the five English cue phrases ("Question", "Option A" ... "Option D").
``assemble_mcqa.py`` joins them into the spoken prompt.

Input ``--items``: JSONL, one question per line::

    {"id": "12", "subject": "astronomy", "question": "...", "options": ["...", "...", "...", "..."]}

Output layout under ``--out``::

    <speaker>/_cues/{question,a,b,c,d}.wav
    <speaker>/<subject>/<id>/{question_description,option_a,option_b,option_c,option_d}.wav

Existing clips are skipped, so an interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config as C
import tts_common as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, required=True, help="JSONL with id, subject, question, options")
    parser.add_argument("--speakers-dir", type=Path, required=True,
                        help="directory with reference clips: <speakers-dir>/<lang>/<speaker>.wav")
    parser.add_argument("--lang", required=True, choices=sorted(C.LANGUAGES))
    parser.add_argument("--speaker", required=True, help="speaker id(s), comma-separated")
    parser.add_argument("--out", type=Path, required=True, help="output root for this dataset and language")
    parser.add_argument("--manifest", type=Path,
                        help="write a JSONL of every clip (item_id, segment, wav, reference) for asr_gate.py")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def synthesize_cues(model, lang: str, speaker_dir: Path) -> None:
    for stem, phrase in C.CUE_PHRASES.items():
        out_path = speaker_dir / "_cues" / f"{stem}.wav"
        if not out_path.exists():
            T.synthesize(model, lang, phrase, out_path, C.CUE_TTS, 0.0, split=False)


def item_segments(item: dict) -> list[tuple[str, str]]:
    options = [str(option) for option in item["options"]]
    if len(options) != 4:
        raise ValueError(f"item {item.get('id')!r} must have exactly four options")
    return list(zip(C.MCQA_SEGMENTS, [str(item["question"]), *options]))


def main() -> None:
    args = parse_args()
    items = list(T.read_jsonl(args.items))
    model = T.load_tts_model(args.lang, args.device)
    manifest = []

    for speaker in [s.strip() for s in args.speaker.split(",") if s.strip()]:
        T.prepare_speaker(model, T.reference_clip(args.speakers_dir, args.lang, speaker))
        speaker_dir = args.out / speaker
        synthesize_cues(model, args.lang, speaker_dir)

        done = failed = 0
        for item in items:
            subject, item_id = str(item.get("subject", "all")), str(item["id"])
            for segment, text in item_segments(item):
                out_path = speaker_dir / subject / item_id / f"{segment}.wav"
                if not out_path.exists():
                    try:
                        ok = T.synthesize(model, args.lang, text, out_path, C.MCQA_TTS,
                                          C.MCQA_SEGMENT_SILENCE_SEC)
                    except Exception as exc:
                        print(f"[error] {out_path}: {exc}")
                        ok = False
                    if not ok:
                        failed += 1
                        continue
                    done += 1
                manifest.append({"lang": args.lang, "speaker": speaker, "item_id": f"{subject}/{item_id}",
                                 "segment": segment, "wav": str(out_path), "reference": text})
        print(f"[speaker {speaker}] synthesised={done} failed={failed}")

    if args.manifest:
        T.write_jsonl(args.manifest, manifest)


if __name__ == "__main__":
    main()
