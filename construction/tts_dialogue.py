#!/usr/bin/env python3
"""Two-voice dialogue rendering (Spoken SAMSum).

Every dialogue has one male and one female participant. Each turn is read by the voice
assigned to its participant, and every dialogue is rendered with all pairings of the
male and the female speakers (5 x 5 = 25 pairings in the release).

Input ``--turns``: JSONL, one turn per line; ``id`` ends with the turn index::

    {"dialogue_id": "13818513", "id": "13818513_0", "gender": "female", "text": "..."}

Two steps:

``synth``  synthesise the turns: ``<turns-dir>/<dialogue_id>/turns/<NN>/<speaker>.wav``.
           Every speaker reads every turn of every dialogue; the pairing step picks the clips.
           A turn that fits one text segment is generated with guidance weight 0.3, a longer
           turn with 0.5 per segment (temperature 0.8 in both cases).
``mix``    join the turns of each dialogue for every (male, female) pairing, with 0.1 s of
           silence after every turn, as mono 16 kHz:
           ``<out>/<dialogue_id>/<mix_id>/full.wav`` and ``build.json``. A dialogue is mixed
           only when every listed speaker has a clip for every one of its turns.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import config as C
import tts_common as T


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--turns", type=Path, required=True, help="JSONL with dialogue_id, id, gender, text")
        p.add_argument("--turns-dir", type=Path, required=True, help="root of the per-turn clips")

    synth = sub.add_parser("synth", help="synthesise every turn with every listed speaker")
    common(synth)
    synth.add_argument("--speakers", required=True, help="comma-separated speaker ids (male and female)")
    synth.add_argument("--speakers-dir", type=Path, required=True,
                       help="directory with reference clips: <speakers-dir>/<lang>/<speaker>.wav")
    synth.add_argument("--lang", default="en", choices=sorted(C.LANGUAGES))
    synth.add_argument("--manifest", type=Path,
                       help="write a JSONL of every clip (item_id, segment, wav, reference) for asr_gate.py")
    synth.add_argument("--device", default="cuda")

    mix = sub.add_parser("mix", help="assemble full dialogues for every male-female pairing")
    common(mix)
    mix.add_argument("--male-speakers", required=True, help="comma-separated male speaker ids")
    mix.add_argument("--female-speakers", required=True, help="comma-separated female speaker ids")
    mix.add_argument("--out", type=Path, required=True)
    mix.add_argument("--sample-rate", type=int, default=C.PROMPT_SAMPLE_RATE)
    mix.add_argument("--silence-sec", type=float, default=C.DIALOGUE_TURN_SILENCE_SEC)
    mix.add_argument("--chunk-sec", type=float, default=0.0,
                     help=f"also write fixed-length parts (the release used {C.DIALOGUE_CHUNK_SEC} s for "
                          "models that need short inputs); 0 disables")
    return parser.parse_args()


def speaker_list(value: str) -> List[str]:
    speakers = [s.strip() for s in value.split(",") if s.strip()]
    return sorted(speakers, key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s))


def load_dialogues(path: Path) -> Dict[str, List[dict]]:
    """Group turns by dialogue, ordered by the numeric turn index at the end of ``id``."""
    dialogues: Dict[str, List[dict]] = defaultdict(list)
    seen = set()
    for row in T.read_jsonl(path):
        gender = str(row["gender"]).strip().lower()
        if gender not in {"male", "female"}:
            raise ValueError(f"unexpected gender {row['gender']!r} in turn {row['id']}")
        index = int(str(row["id"]).split("_")[-1])
        if (str(row["dialogue_id"]), index) in seen:
            raise ValueError(f"duplicate turn {index} in dialogue {row['dialogue_id']}")
        seen.add((str(row["dialogue_id"]), index))
        dialogues[str(row["dialogue_id"])].append(
            {"index": index, "turn_id": f"{index:02d}", "gender": gender, "text": str(row.get("text", ""))})
    for turns in dialogues.values():
        turns.sort(key=lambda turn: turn["index"])
    return dialogues


def make_pairings(male: List[str], female: List[str]) -> List[Tuple[int, str, str]]:
    """(mix_id, male speaker, female speaker), mix ids counted from 1."""
    return [(i, m, f) for i, (m, f) in enumerate(((m, f) for m in male for f in female), start=1)]


def turn_wav(turns_dir: Path, dialogue_id: str, turn_id: str, speaker: str) -> Path:
    return turns_dir / dialogue_id / "turns" / turn_id / f"{speaker}.wav"


def run_synth(args: argparse.Namespace) -> None:
    dialogues = load_dialogues(args.turns)
    model = T.load_tts_model(args.lang, args.device)
    manifest = []
    for speaker in speaker_list(args.speakers):
        T.prepare_speaker(model, T.reference_clip(args.speakers_dir, args.lang, speaker))
        for dialogue_id, turns in dialogues.items():
            for turn in turns:
                out_path = turn_wav(args.turns_dir, dialogue_id, turn["turn_id"], speaker)
                if not out_path.exists():
                    try:
                        ok = T.synthesize(model, args.lang, turn["text"], out_path, C.DIALOGUE_TTS,
                                          C.ARTICLE_SEGMENT_SILENCE_SEC,
                                          single_segment_config=C.DIALOGUE_SINGLE_SEGMENT_TTS)
                    except Exception as exc:
                        print(f"[error] {out_path}: {exc}")
                        ok = False
                    if not ok:
                        continue
                manifest.append({"lang": args.lang, "speaker": speaker,
                                 "item_id": f"{dialogue_id}/{turn['turn_id']}", "segment": "turn",
                                 "wav": str(out_path), "reference": turn["text"]})
    if args.manifest:
        T.write_jsonl(args.manifest, manifest)


def to_mono(audio):
    import numpy as np
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    return audio.mean(axis=1).astype(np.float32, copy=False)


def linear_resample(audio, src_sr: int, dst_sr: int):
    import numpy as np
    if src_sr == dst_sr or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    new_len = int(round(audio.shape[0] * float(dst_sr) / float(src_sr)))
    if new_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio.shape[0] == 1:
        return np.full((new_len,), float(audio[0]), dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=True)
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=True)
    return np.interp(new_x, old_x, audio).astype(np.float32, copy=False)


def mix_dialogue(dialogue_id: str, turns: List[dict], mix_id: int, male: str, female: str,
                 args: argparse.Namespace) -> str:
    import numpy as np
    import soundfile as sf

    out_dir = args.out / dialogue_id / str(mix_id)
    full_path = out_dir / "full.wav"
    if full_path.exists():
        return "skipped"

    paths = {turn["turn_id"]: turn_wav(args.turns_dir, dialogue_id, turn["turn_id"],
                                       male if turn["gender"] == "male" else female) for turn in turns}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        print(f"[missing] dialogue={dialogue_id} mix={mix_id}: {missing[0]}")
        return "failed"

    silence = np.zeros(int(round(max(args.silence_sec, 0.0) * args.sample_rate)), dtype=np.float32)
    pieces = []
    for turn in turns:
        audio, sr = sf.read(str(paths[turn["turn_id"]]), always_2d=False)
        pieces.append(linear_resample(to_mono(np.asarray(audio)), sr, args.sample_rate))
        if silence.size:
            pieces.append(silence)
    full = np.concatenate(pieces, axis=0) if pieces else np.zeros(0, dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.chunk_sec > 0:
        chunk_len = int(round(args.chunk_sec * args.sample_rate))
        (out_dir / "chunking").mkdir(exist_ok=True)
        for index, start in enumerate(range(0, len(full), chunk_len)):
            sf.write(str(out_dir / "chunking" / f"part_{index:02d}.wav"), full[start:start + chunk_len],
                     args.sample_rate)
    (out_dir / "build.json").write_text(json.dumps({
        "dialogue_id": dialogue_id,
        "mix_id": mix_id,
        "speaker_key": {"male": male, "female": female},
        "num_of_turns": len(turns),
        "turn_wav": {turn_id: path.name for turn_id, path in paths.items()},
        "sample_rate": args.sample_rate,
        "silence_sec": args.silence_sec,
        "duration_sec": float(len(full) / args.sample_rate),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    sf.write(str(full_path), full, args.sample_rate)
    return "done"


def run_mix(args: argparse.Namespace) -> None:
    dialogues = load_dialogues(args.turns)
    male, female = speaker_list(args.male_speakers), speaker_list(args.female_speakers)
    pairings = make_pairings(male, female)
    counts: Dict[str, int] = defaultdict(int)
    for dialogue_id, turns in dialogues.items():
        lacking = [str(turn_wav(args.turns_dir, dialogue_id, turn["turn_id"], speaker))
                   for turn in turns for speaker in male + female
                   if not turn_wav(args.turns_dir, dialogue_id, turn["turn_id"], speaker).is_file()]
        if lacking:
            print(f"[missing] dialogue={dialogue_id}: {len(lacking)} turn clips, e.g. {lacking[0]}")
            counts["incomplete_dialogue"] += 1
            continue
        for mix_id, male_speaker, female_speaker in pairings:
            counts[mix_dialogue(dialogue_id, turns, mix_id, male_speaker, female_speaker, args)] += 1
    print(f"[mix] dialogues={len(dialogues)} pairings={len(pairings)} {dict(counts)}")


def main() -> None:
    args = parse_args()
    if args.command == "synth":
        run_synth(args)
    else:
        run_mix(args)


if __name__ == "__main__":
    main()
