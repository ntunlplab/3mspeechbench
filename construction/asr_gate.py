#!/usr/bin/env python3
"""ASR gate: transcribe every synthesised clip, score it and flag bad items.

Each clip is transcribed with Qwen3-ASR and Omnilingual ASR (Qwen3-ASR only for SAMSum) and
scored against its source text under the scoring profile of its dataset and language
(``config.RELEASE_PROFILE``; CER for Chinese, Japanese and Korean, WER otherwise). Per clip,
the lower of the two errors is kept, Qwen3-ASR on ties. The error of an item (a question
with its four options, an article, or a dialogue turn) is the reference-length-weighted
mean over its clips. An item is flagged for regeneration when that error is at least 0.1,
or when a system returned no transcript.

For SAMSum the released value belongs to a rendered dialogue (one male-female pairing):
give ``--turns``, the speaker lists and ``--out-mixes`` to also write that level.

Input ``--manifest``: the JSONL written by the TTS scripts, one clip per line::

    {"lang": "en", "speaker": "3", "item_id": "astronomy/12", "segment": "option_a",
     "wav": "...", "reference": "..."}

Outputs: ``--out-segments`` (one line per clip, both transcripts and errors; also used to
resume) and ``--out-items`` (one line per item with ``error``, ``passed`` and its clips).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import asr_metrics
import config as C
from tts_common import read_jsonl, write_jsonl


class QwenBackend:
    """Qwen3-ASR; the language is passed by name and an optional context string biases decoding."""

    name = "qwen"

    def __init__(self, checkpoint: str = C.QWEN_ASR_CHECKPOINT, device: str = "cuda:0"):
        import torch
        from qwen_asr import Qwen3ASRModel

        self._model = Qwen3ASRModel.from_pretrained(
            checkpoint,
            dtype=getattr(torch, C.QWEN_ASR_DTYPE),
            device_map=device,
            max_inference_batch_size=C.QWEN_ASR_MAX_BATCH,
            max_new_tokens=C.QWEN_ASR_MAX_NEW_TOKENS,
        )

    def transcribe(self, wavs: List[Path], lang: str, contexts: Optional[List[str]] = None) -> List[str]:
        language = C.get_language(lang).name
        out = []
        for index, wav in enumerate(wavs):
            result = self._model.transcribe(
                audio=[str(wav)],
                context=(contexts[index] if contexts else "") or "",
                language=[language],
                return_time_stamps=False,
            )
            out.append((getattr(result[0], "text", "") or "") if result else "")
        return out


class OmniBackend:
    """Omnilingual ASR; always given the language code, since script detection is unreliable on short clips."""

    name = "omni"

    def __init__(self, model_card: str = C.OMNI_ASR_MODEL_CARD, batch_size: int = C.OMNI_ASR_BATCH_SIZE):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        self._pipeline = ASRInferencePipeline(model_card=model_card)
        self._batch_size = max(1, batch_size)

    def transcribe(self, wavs: List[Path], lang: str, contexts: Optional[List[str]] = None) -> List[str]:
        code = C.get_language(lang).omni_code
        out: List[str] = []
        for start in range(0, len(wavs), self._batch_size):
            files = [str(w) for w in wavs[start:start + self._batch_size]]
            texts = self._pipeline.transcribe(files, lang=[code] * len(files), batch_size=self._batch_size)
            if len(texts) != len(files):
                raise RuntimeError(f"Omnilingual ASR returned {len(texts)} transcripts for {len(files)} files")
            out.extend(str(t).strip() for t in texts)
        return out


def load_backends(names: List[str], device: str) -> list:
    registry = {"qwen": lambda: QwenBackend(device=device), "omni": OmniBackend}
    return [registry[name]() for name in names]


def pad_short_clip(wav: Path, pad_sec: float, tmp_dir: Path) -> Path:
    """Copy of a clip of at most ASR_PAD_MAX_DURATION_SEC with silence on both sides; the original is untouched."""
    import numpy as np
    import soundfile as sf

    if pad_sec <= 0 or sf.info(str(wav)).duration > C.ASR_PAD_MAX_DURATION_SEC:
        return wav
    audio, sr = sf.read(str(wav))
    silence = np.zeros((int(pad_sec * sr),) + audio.shape[1:], dtype=audio.dtype)
    out = tmp_dir / f"{abs(hash(str(wav)))}.wav"
    sf.write(str(out), np.concatenate([silence, audio, silence]), sr)
    return out


class Scoring:
    """How clips of one dataset are scored: profile per language, systems and clip weight."""

    def __init__(self, dataset: str, profile: Optional[str] = None):
        if dataset not in C.DATASET_LANGUAGES:
            raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(C.DATASET_LANGUAGES)}")
        self.dataset = dataset
        self.backends = C.RELEASE_BACKENDS[dataset]
        self.weight = C.RELEASE_CLIP_WEIGHT[dataset]
        self._override = profile
        self._warned = set()

    def profile(self, lang: str) -> str:
        if self._override:
            return self._override
        release = C.release_profile(self.dataset, lang)
        if release in C.UNPORTED_PROFILES and (self.dataset, lang) not in self._warned:
            self._warned.add((self.dataset, lang))
            print(f"[warn] the release profile {release} of {self.dataset}/{lang} is not part of this code; "
                  f"scoring with {C.FALLBACK_PROFILE}, which is stricter")
        return C.scoring_profile(self.dataset, lang)


def score_clip(row: dict, hypotheses: Dict[str, Optional[str]], scoring: Scoring) -> dict:
    """Score one clip under every system that was run and merge to the lower error."""
    profile = scoring.profile(row["lang"])
    scored: Dict[str, Optional[dict]] = {}
    for backend, hypothesis in hypotheses.items():
        if hypothesis is None:
            scored[backend] = None
            continue
        score = asr_metrics.primary_error(row["reference"], hypothesis, row["lang"], profile)
        scored[backend] = {**score, "hypothesis": hypothesis}
    ordered = {name: scored[name] for name in ("qwen", "omni") if name in scored}
    merged = asr_metrics.merge_backends(ordered, scoring.weight)
    out = dict(row)
    for backend, score in ordered.items():
        out[f"{backend}_hypothesis"] = None if score is None else score["hypothesis"]
        out[f"{backend}_error"] = None if score is None else score["error"]
    out.update(metric=asr_metrics.primary_metric(row["lang"]), profile=profile, error=merged["error"],
               n=merged["n"], backend=merged["backend"], ok=merged["ok"])
    return out


def transcribe_and_score(rows: List[dict], backends: list, scoring: Scoring, pad_sec: float = 0.0,
                         contexts: Optional[Dict[str, str]] = None) -> List[dict]:
    """Transcribe clips of one language with every backend; a failed backend yields ``None``."""
    if not rows:
        return []
    lang = rows[0]["lang"]
    hypotheses: List[Dict[str, Optional[str]]] = [{} for _ in rows]
    with tempfile.TemporaryDirectory(prefix="asr_pad_") as tmp:
        wavs = [pad_short_clip(Path(row["wav"]), pad_sec, Path(tmp)) for row in rows]
        ctx = [contexts.get(row["item_id"], "") for row in rows] if contexts else None
        for backend in backends:
            try:
                texts: List[Optional[str]] = list(backend.transcribe(wavs, lang, ctx))
            except Exception as exc:
                print(f"[error] {backend.name} failed on {len(rows)} clips: {exc}")
                texts = [None] * len(rows)
            for slot, text in zip(hypotheses, texts):
                slot[backend.name] = text
    return [score_clip(row, hyp, scoring) for row, hyp in zip(rows, hypotheses)]


def aggregate_items(segments: List[dict], threshold: float = C.ASR_ERROR_THRESHOLD) -> List[dict]:
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for seg in segments:
        grouped[(seg["lang"], seg["speaker"], seg["item_id"])].append(seg)
    items = []
    for (lang, speaker, item_id), segs in grouped.items():
        score = asr_metrics.item_error(segs)
        all_ok = all(seg["ok"] for seg in segs)
        items.append({"lang": lang, "speaker": speaker, "item_id": item_id, "metric": segs[0]["metric"],
                      "error": score["error"], "n": score["n"],
                      "passed": asr_metrics.item_passes(score["error"], all_ok, threshold),
                      "segments": [{k: seg[k] for k in ("segment", "wav", "reference", "error", "n", "ok")}
                                   for seg in segs]})
    return items


def aggregate_mixes(segments: List[dict], dialogues: Dict[str, List[dict]], pairings: List[tuple]) -> List[dict]:
    """SAMSum: one record per dialogue and male-female pairing, from the turn clips of the two voices."""
    scores = {(seg["item_id"], str(seg["speaker"])): seg for seg in segments}
    mixes = []
    for dialogue_id, turns in dialogues.items():
        for mix_id, male, female in pairings:
            turn_scores = {(turn["turn_id"], speaker): scores[(f"{dialogue_id}/{turn['turn_id']}", speaker)]
                           for turn in turns for speaker in (male, female)
                           if (f"{dialogue_id}/{turn['turn_id']}", speaker) in scores}
            score = asr_metrics.dialogue_mix_error(turns, turn_scores, male, female)
            mixes.append({"dialogue_id": dialogue_id, "mix_id": mix_id, "male": male, "female": female,
                          "metric": "wer", "error": score["error"], "n": score["n"]})
    return mixes


def mcqa_contexts(rows: List[dict]) -> Dict[str, str]:
    """Context per item: the question and its four options, so one-word options are not guessed blindly."""
    by_item: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        if row["reference"].strip():
            by_item[row["item_id"]].append(row["reference"].strip())
    return {item_id: "，".join(parts) for item_id, parts in by_item.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=sorted(C.DATASET_LANGUAGES),
                        help="selects the scoring profile per language, the ASR systems and the clip weight")
    parser.add_argument("--out-segments", type=Path, required=True)
    parser.add_argument("--out-items", type=Path, required=True)
    parser.add_argument("--profile", help="score with this profile instead of the dataset's "
                                          "(see text_norm.PROFILES)")
    parser.add_argument("--backends", help="comma-separated: qwen, omni (default: the systems used for the dataset)")
    parser.add_argument("--threshold", type=float, default=C.ASR_ERROR_THRESHOLD)
    parser.add_argument("--batch", type=int, default=256, help="clips per transcription round (results are saved after each)")
    parser.add_argument("--pad-silence", type=float, default=0.0,
                        help=f"pad clips up to {C.ASR_PAD_MAX_DURATION_SEC} s with this much silence on both sides "
                             f"before transcription (suggested: {C.ASR_PAD_SILENCE_SEC})")
    parser.add_argument("--mcqa-context", action="store_true",
                        help="give Qwen3-ASR the question and its options as decoding context")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--turns", type=Path, help="SAMSum: the turns JSONL given to tts_dialogue.py")
    parser.add_argument("--male-speakers", help="SAMSum: comma-separated male speaker ids")
    parser.add_argument("--female-speakers", help="SAMSum: comma-separated female speaker ids")
    parser.add_argument("--out-mixes", type=Path, help="SAMSum: write one line per dialogue and pairing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(read_jsonl(args.manifest))
    done = {row["wav"]: row for row in read_jsonl(args.out_segments)} if args.out_segments.exists() else {}
    todo = [row for row in rows if row["wav"] not in done]
    print(f"[asr] clips={len(rows)} already scored={len(rows) - len(todo)} to do={len(todo)}")

    scoring = Scoring(args.dataset, args.profile)
    if todo:
        names = [b.strip() for b in args.backends.split(",") if b.strip()] if args.backends else scoring.backends
        backends = load_backends(list(names), args.device)
        contexts = mcqa_contexts(rows) if args.mcqa_context else None
        by_lang: Dict[str, List[dict]] = defaultdict(list)
        for row in todo:
            by_lang[row["lang"]].append(row)
        args.out_segments.parent.mkdir(parents=True, exist_ok=True)
        with args.out_segments.open("a", encoding="utf-8") as handle:
            for lang_rows in by_lang.values():
                for start in range(0, len(lang_rows), args.batch):
                    for scored in transcribe_and_score(lang_rows[start:start + args.batch], backends, scoring,
                                                       args.pad_silence, contexts):
                        done[scored["wav"]] = scored
                        handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
                    handle.flush()

    segments = [done[row["wav"]] for row in rows if row["wav"] in done]
    items = aggregate_items(segments, args.threshold)
    write_jsonl(args.out_items, items)
    if args.out_mixes:
        if not (args.turns and args.male_speakers and args.female_speakers):
            raise SystemExit("--out-mixes needs --turns, --male-speakers and --female-speakers")
        import tts_dialogue
        pairings = tts_dialogue.make_pairings(tts_dialogue.speaker_list(args.male_speakers),
                                              tts_dialogue.speaker_list(args.female_speakers))
        write_jsonl(args.out_mixes, aggregate_mixes(segments, tts_dialogue.load_dialogues(args.turns), pairings))
    flagged = sum(not item["passed"] for item in items)
    print(f"[asr] items={len(items)} flagged={flagged} (error >= {args.threshold} or a missing transcript)")


if __name__ == "__main__":
    main()
