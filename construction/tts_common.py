"""Shared Chatterbox synthesis helpers: text splitting, seeding, generation, saving.

Heavy dependencies (torch, soundfile, chatterbox) are imported inside the functions
that need them, so the module can be imported in an environment without them.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Iterator, List, Optional

import config as C

_SPACE_BEFORE_PUNCT = re.compile(r"\s+([«»。,，！？、.!?；;:：])")
_SPLIT_AT = re.compile(r"([«»。,，！？、.!?；;:：\n])")
_SENTENCE_END = re.compile(r"[。！,？，、.!?；;:：\n]")


def split_text(text: str, max_chars: int) -> List[str]:
    """Split ``text`` into segments of at most ``max_chars`` characters.

    Boundaries are placed at punctuation. Consecutive pieces are packed greedily into
    one segment while they fit. A single piece longer than the limit is split at
    whitespace, or at fixed character offsets when it contains no whitespace.
    """
    text = (text or "").strip()
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    if not text:
        return []

    sentences, buf = [], ""
    for part in _SPLIT_AT.split(text):
        if not part:
            continue
        buf += part
        if _SENTENCE_END.match(part):
            if buf.strip():
                sentences.append(buf.strip())
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    chunks, cur = [], ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            words = sentence.split()
            if len(words) > 1:
                tmp = ""
                for word in words:
                    if len(tmp) + len(word) + 1 <= max_chars:
                        tmp = (tmp + " " + word).strip()
                    else:
                        if tmp:
                            chunks.append(tmp)
                        tmp = word
                if tmp:
                    chunks.append(tmp)
            else:
                for start in range(0, len(sentence), max_chars):
                    piece = sentence[start:start + max_chars].strip()
                    if piece:
                        chunks.append(piece)
            continue
        if len(cur) + len(sentence) + 1 <= max_chars:
            cur = (cur + " " + sentence).strip()
        else:
            if cur:
                chunks.append(cur)
            cur = sentence
    if cur:
        chunks.append(cur)
    return chunks


def seed_everything(seed: Optional[int]) -> None:
    """Seed Python, NumPy and Torch; ``None`` leaves the RNG state untouched."""
    if seed is None:
        return
    import numpy as np
    import torch

    seed = int(seed) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tts_model(lang: str, device: str = "cuda"):
    """English checkpoint for English, multilingual checkpoint for every other language."""
    C.get_language(lang)
    if lang == C.ENGLISH_CHECKPOINT_LANGUAGE:
        from chatterbox.tts import ChatterboxTTS
        return ChatterboxTTS.from_pretrained(device=device)
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    return ChatterboxMultilingualTTS.from_pretrained(device=device)


def reference_clip(speakers_dir: Path, lang: str, speaker: str) -> Path:
    """Reference recording of one speaker: ``<speakers_dir>/<lang>/<speaker>.wav``."""
    path = Path(speakers_dir) / lang / f"{speaker}.wav"
    if not path.is_file():
        raise FileNotFoundError(f"speaker reference clip not found: {path}")
    return path


def prepare_speaker(model, reference_wav: Path) -> None:
    """Condition the model on a reference clip; later ``generate`` calls reuse it."""
    model.prepare_conditionals(str(reference_wav), exaggeration=C.SPEAKER_EXAGGERATION)


def _generate(model, lang: str, text: str, config: C.TTSConfig):
    if lang == C.ENGLISH_CHECKPOINT_LANGUAGE:
        return model.generate(text, **config.generation_kwargs())
    return model.generate(text, language_id=lang, **config.generation_kwargs())


def save_wav(path: Path, waveform, sample_rate: int) -> None:
    """Write a (channels, samples) or (samples,) float tensor, clipped to [-1, 1]."""
    import soundfile as sf

    data = waveform.detach().cpu().numpy()
    if data.ndim == 2 and data.shape[0] <= 2 and data.shape[0] < data.shape[1]:
        data = data.T
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    sf.write(str(tmp), data.clip(-1.0, 1.0), sample_rate, format="WAV")
    tmp.replace(path)


def synthesize(model, lang: str, text: str, out_path: Path, config: C.TTSConfig,
               segment_silence_sec: float, split: bool = True,
               single_segment_config: Optional[C.TTSConfig] = None) -> bool:
    """Synthesise ``text`` with the prepared speaker and write it at the model's sample rate.

    The text is split with :func:`split_text`; the segments are generated one by one and
    joined with ``segment_silence_sec`` of silence. A text that is a single segment is
    generated with ``single_segment_config`` when one is given. Texts of at most
    ``SHORT_TEXT_MAX_LEN`` characters are wrapped in quotation marks, an empty text included
    (it yields a short clip of its own). Returns False when nothing was written.
    """
    import torch

    seed_everything(config.seed)
    text = (text or "").strip()
    if len(text) <= C.SHORT_TEXT_MAX_LEN:
        text = f'"{text}"'

    chunks = split_text(text, config.max_chars) if split else [text]
    with torch.inference_mode():
        if len(chunks) <= 1:
            wav = _generate(model, lang, text, single_segment_config or config)
            if wav is None:
                return False
            save_wav(out_path, wav if wav.dim() > 1 else wav.unsqueeze(0), model.sr)
            return True

        pieces = []
        for chunk in chunks:
            if chunk in C.PUNCTUATION_ONLY_SEGMENTS:
                continue
            if len(chunk) <= C.SHORT_SEGMENT_MAX_LEN:
                chunk = f'"{chunk}"'
            wav = _generate(model, lang, chunk, config)
            pieces.append(wav if wav.dim() > 1 else wav.unsqueeze(0))

    if not pieces:
        return False
    silence_len = int(model.sr * segment_silence_sec)
    joined = []
    for index, piece in enumerate(pieces):
        joined.append(piece)
        if index != len(pieces) - 1 and silence_len > 0:
            joined.append(torch.zeros(1, silence_len, device=piece.device))
    save_wav(out_path, torch.cat(joined, dim=-1), model.sr)
    return True


def read_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
