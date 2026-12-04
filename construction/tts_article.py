#!/usr/bin/env python3
"""Long-text TTS (Spoken CrossSum articles).

Each article is split at punctuation into segments of at most 100 characters, the
segments are synthesised one by one with the same speaker, and the audio is joined
with 0.1 s of silence between segments.

Input ``--items``: JSONL, one article per line: ``{"id": "...", "text": "..."}``.
Output: ``<out>/<speaker>/<id>/<id>.wav`` at the 24 kHz output rate of Chatterbox.
Existing clips are skipped, so an interrupted run can simply be started again.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config as C
import tts_common as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", type=Path, required=True, help="JSONL with id and text")
    parser.add_argument("--speakers-dir", type=Path, required=True,
                        help="directory with reference clips: <speakers-dir>/<lang>/<speaker>.wav")
    parser.add_argument("--lang", required=True, choices=sorted(C.LANGUAGES))
    parser.add_argument("--speaker", required=True, help="speaker id(s), comma-separated")
    parser.add_argument("--out", type=Path, required=True, help="output root for this dataset and language")
    parser.add_argument("--max-chars", type=int, default=C.ARTICLE_TTS.max_chars,
                        help="segment length limit in characters")
    parser.add_argument("--manifest", type=Path,
                        help="write a JSONL of every clip (item_id, segment, wav, reference) for asr_gate.py")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_chars <= 0:
        raise SystemExit("--max-chars must be > 0")
    tts_config = C.TTSConfig(max_chars=args.max_chars)
    items = list(T.read_jsonl(args.items))
    model = T.load_tts_model(args.lang, args.device)
    manifest = []

    for speaker in [s.strip() for s in args.speaker.split(",") if s.strip()]:
        T.prepare_speaker(model, T.reference_clip(args.speakers_dir, args.lang, speaker))
        done = failed = 0
        for item in items:
            item_id, text = str(item["id"]), str(item["text"])
            out_path = args.out / speaker / item_id / f"{item_id}.wav"
            if not out_path.exists():
                try:
                    ok = T.synthesize(model, args.lang, text, out_path, tts_config,
                                      C.ARTICLE_SEGMENT_SILENCE_SEC)
                except Exception as exc:
                    print(f"[error] {out_path}: {exc}")
                    ok = False
                if not ok:
                    failed += 1
                    continue
                done += 1
            manifest.append({"lang": args.lang, "speaker": speaker, "item_id": item_id,
                             "segment": "article", "wav": str(out_path), "reference": text})
        print(f"[speaker {speaker}] synthesised={done} failed={failed}")

    if args.manifest:
        T.write_jsonl(args.manifest, manifest)


if __name__ == "__main__":
    main()
