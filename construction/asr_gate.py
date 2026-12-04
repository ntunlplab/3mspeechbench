#!/usr/bin/env python3
"""ASR gate: transcribe every synthesised clip with two ASR systems and flag bad items.

Each clip is transcribed with Qwen3-ASR and Omnilingual ASR and scored against its source
text (CER for Chinese, Japanese and Korean, WER otherwise). Per clip, the lower of the two
errors is kept. The error of an item (a question with its four options, an article, or a
dialogue turn) is the reference-length-weighted mean over its clips. An item is flagged
for regeneration when that error is at least 0.1, or when a system returned no transcript.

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


def score_clip(row: dict, hypotheses: Dict[str, Optional[str]]) -> dict:
    """Score one clip under every available system and merge to the lower error."""
    scored: Dict[str, Optional[dict]] = {}
    for backend, hypothesis in hypotheses.items():
        if hypothesis is None:
            scored[backend] = None
            continue
        score = asr_metrics.primary_error(row["reference"], hypothesis, row["lang"])
        scored[backend] = {**score, "hypothesis": hypothesis}
    merged = asr_metrics.merge_backends(scored.get("qwen"), scored.get("omni"))
    out = dict(row)
    for backend in ("qwen", "omni"):
        out[f"{backend}_hypothesis"] = None if scored.get(backend) is None else scored[backend]["hypothesis"]
        out[f"{backend}_error"] = None if scored.get(backend) is None else scored[backend]["error"]
    out.update(metric=asr_metrics.primary_metric(row["lang"]), error=merged["error"], n=merged["n"],
               backend=merged["backend"], ok=merged["ok"])
    return out


def transcribe_and_score(rows: List[dict], backends: list, pad_sec: float = 0.0,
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
    return [score_clip(row, hyp) for row, hyp in zip(rows, hypotheses)]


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
    parser.add_argument("--out-segments", type=Path, required=True)
    parser.add_argument("--out-items", type=Path, required=True)
    parser.add_argument("--backends", default="qwen,omni", help="comma-separated: qwen, omni")
    parser.add_argument("--threshold", type=float, default=C.ASR_ERROR_THRESHOLD)
    parser.add_argument("--batch", type=int, default=256, help="clips per transcription round (results are saved after each)")
    parser.add_argument("--pad-silence", type=float, default=0.0,
                        help=f"pad clips up to {C.ASR_PAD_MAX_DURATION_SEC} s with this much silence on both sides "
                             f"before transcription (suggested: {C.ASR_PAD_SILENCE_SEC})")
    parser.add_argument("--mcqa-context", action="store_true",
                        help="give Qwen3-ASR the question and its options as decoding context")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = list(read_jsonl(args.manifest))
    done = {row["wav"]: row for row in read_jsonl(args.out_segments)} if args.out_segments.exists() else {}
    todo = [row for row in rows if row["wav"] not in done]
    print(f"[asr] clips={len(rows)} already scored={len(rows) - len(todo)} to do={len(todo)}")

    if todo:
        backends = load_backends([b.strip() for b in args.backends.split(",") if b.strip()], args.device)
        contexts = mcqa_contexts(rows) if args.mcqa_context else None
        by_lang: Dict[str, List[dict]] = defaultdict(list)
        for row in todo:
            by_lang[row["lang"]].append(row)
        args.out_segments.parent.mkdir(parents=True, exist_ok=True)
        with args.out_segments.open("a", encoding="utf-8") as handle:
            for lang_rows in by_lang.values():
                for start in range(0, len(lang_rows), args.batch):
                    for scored in transcribe_and_score(lang_rows[start:start + args.batch], backends,
                                                       args.pad_silence, contexts):
                        done[scored["wav"]] = scored
                        handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
                    handle.flush()

    items = aggregate_items([done[row["wav"]] for row in rows if row["wav"] in done], args.threshold)
    write_jsonl(args.out_items, items)
    flagged = sum(not item["passed"] for item in items)
    print(f"[asr] items={len(items)} flagged={flagged} (error >= {args.threshold} or a missing transcript)")


if __name__ == "__main__":
    main()
