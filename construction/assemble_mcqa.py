#!/usr/bin/env python3
"""Assemble the spoken multiple-choice prompt from the clips written by ``tts_mcqa.py``.

Order of the assembled prompt (P = 0.5 s of silence)::

    "Question" + question + P
    + "Option A" + P + option A + P
    + "Option B" + P + option B + P
    + "Option C" + P + option C + P
    + "Option D" + P + option D + P

Every clip is converted to mono 16 kHz before joining. The result is written to
``<tts-dir>/<speaker>/<subject>/<id>/prompt.wav``; existing prompts are skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import config as C

PROMPT_NAME = "prompt.wav"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tts-dir", type=Path, required=True, help="the --out directory of tts_mcqa.py")
    parser.add_argument("--speaker", required=True, help="speaker id(s), comma-separated")
    parser.add_argument("--chunk-ms", type=int, default=0,
                        help=f"also write fixed-length parts of prompts longer than this (the release used "
                             f"{C.MCQA_CHUNK_MS} ms for models that need short inputs); 0 disables")
    return parser.parse_args()


def load_clip(path: Path):
    from pydub import AudioSegment
    return AudioSegment.from_file(str(path)).set_frame_rate(C.PROMPT_SAMPLE_RATE).set_channels(C.PROMPT_CHANNELS)


def build_prompt(cues: dict, question, options: list):
    from pydub import AudioSegment
    pause = AudioSegment.silent(duration=C.MCQA_PAUSE_MS, frame_rate=C.PROMPT_SAMPLE_RATE)
    audio = cues["question"] + question + pause
    for label, option in zip("abcd", options):
        audio += cues[label] + pause + option + pause
    return audio


def export_parts(audio, item_dir: Path, chunk_ms: int) -> int:
    """Fixed-length parts; a prompt shorter than one part is not split."""
    total = len(audio)
    count = 0
    for start in range(0, total, chunk_ms):
        if count == 0 and start + chunk_ms > total:
            break
        count += 1
        audio[start:start + chunk_ms].export(str(item_dir / f"prompt_part_{count}.wav"), format="wav")
    return count


def assemble_item(item_dir: Path, cues: dict, chunk_ms: int) -> str:
    out_path = item_dir / PROMPT_NAME
    if out_path.exists():
        return "skipped"
    clips = [item_dir / f"{segment}.wav" for segment in C.MCQA_SEGMENTS]
    if not all(clip.is_file() for clip in clips):
        return "incomplete"
    question, *options = [load_clip(clip) for clip in clips]
    audio = build_prompt(cues, question, options)
    if chunk_ms > 0:
        export_parts(audio, item_dir, chunk_ms)
    audio.export(str(out_path), format="wav")
    return "done"


def main() -> None:
    args = parse_args()
    for speaker in [s.strip() for s in args.speaker.split(",") if s.strip()]:
        speaker_dir = args.tts_dir / speaker
        cues = {stem: load_clip(speaker_dir / "_cues" / f"{stem}.wav") for stem in C.CUE_PHRASES}
        counts = {"done": 0, "skipped": 0, "incomplete": 0}
        for subject_dir in sorted(p for p in speaker_dir.iterdir() if p.is_dir() and p.name != "_cues"):
            for item_dir in sorted(p for p in subject_dir.iterdir() if p.is_dir()):
                counts[assemble_item(item_dir, cues, args.chunk_ms)] += 1
        print(f"[speaker {speaker}] {counts}")


if __name__ == "__main__":
    main()
