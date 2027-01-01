"""Data access: every row comes from the Hugging Face dataset (or a local copy of it).

One row is one item read by one speaker (``samsum``: one dialogue read by one
female-male voice pair). Rows that share an ``id`` are the same item in different
voices; consistency metrics are computed across them.

By default rows are streamed from ``config.hf_repo()``. Set ``THREEM_DATA_DIR`` to a
directory with the published layout (``<subset>/<lang>/*.parquet``) to read a local
copy instead.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from . import config


@dataclass
class AudioClip:
    """Encoded audio of one row (FLAC in the release) plus lazy helpers."""

    data: bytes
    name: str = "audio.flac"

    def decode(self):
        """Return ``(samples, sample_rate)`` as a mono float32 array."""
        import soundfile as sf

        samples, rate = sf.read(io.BytesIO(self.data), dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return samples, rate

    def duration(self) -> float:
        import soundfile as sf

        info = sf.info(io.BytesIO(self.data))
        return info.frames / float(info.samplerate)

    def wav_bytes(self) -> bytes:
        """The whole recording as 16-bit PCM WAV."""
        samples, rate = self.decode()
        return _encode_wav(samples, rate)

    def wav_chunks(self, chunk_seconds: Optional[float]) -> list[bytes]:
        """Split into fixed, non-overlapping windows of ``chunk_seconds`` (WAV bytes).

        ``None`` or a recording that fits into one window returns the whole
        recording as a single element. A trailing window shorter than
        ``config.MIN_CHUNK_SECONDS`` is dropped.
        """
        samples, rate = self.decode()
        if not chunk_seconds:
            return [_encode_wav(samples, rate)]
        window = int(round(chunk_seconds * rate))
        if len(samples) <= window:
            return [_encode_wav(samples, rate)]
        windows = [samples[start:start + window] for start in range(0, len(samples), window)]
        if len(windows) > 1 and len(windows[-1]) < config.MIN_CHUNK_SECONDS * rate:
            windows.pop()
        return [_encode_wav(part, rate) for part in windows]


def _encode_wav(samples, rate: int) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def chunk_seconds_for(dataset: str, clip: AudioClip, needs_chunking: bool) -> Optional[float]:
    """Window length for a model that needs chunked audio, following the paper's runs."""
    if not needs_chunking:
        return None
    if dataset == "crosssum" and clip.duration() < config.CROSSSUM_MIN_SECONDS_TO_CHUNK:
        return None
    return config.CHUNK_SECONDS[dataset]


def _check(dataset: str, lang: str) -> None:
    if dataset not in config.DATASET_LANGUAGES:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(config.DATASET_LANGUAGES)}")
    if lang not in config.DATASET_LANGUAGES[dataset]:
        raise ValueError(f"{dataset} has no split {lang!r}; choose from {config.DATASET_LANGUAGES[dataset]}")


def load_split(dataset: str, lang: str, streaming: bool = True, columns: Optional[list[str]] = None):
    """Return a ``datasets`` (Iterable)Dataset for one subset and language.

    Audio and image columns are left undecoded (``{"bytes", "path"}``); wrap them
    with :func:`audio_of` / :func:`image_bytes_of`.
    """
    _check(dataset, lang)
    from datasets import Audio, Image, load_dataset

    local_root = os.environ.get("THREEM_DATA_DIR")
    if dataset == "samsum" and not local_root:
        raise ValueError("samsum is not on the Hub: its audio is withheld until the SAMSum authors agree. Synthesize "
                         "it with construction/tts_dialogue.py (dialogue IDs in construction/samsum_dialogue_ids.csv) "
                         "and set THREEM_DATA_DIR to the folder with samsum/en/*.parquet.")
    if local_root:
        files = sorted(str(p) for p in (Path(local_root) / dataset / lang).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"no parquet files under {Path(local_root) / dataset / lang}")
        ds = load_dataset("parquet", data_files=files, split="train", streaming=streaming)
    else:
        ds = load_dataset(config.hf_repo(), dataset, split=lang, streaming=streaming)
    if columns is not None:
        ds = ds.select_columns(columns)
    names = columns if columns is not None else (ds.column_names or [])
    if "audio" in names:
        ds = ds.cast_column("audio", Audio(decode=False))
    if "image" in names:
        ds = ds.cast_column("image", Image(decode=False))
    return ds


def load_speakers():
    """Speaker metadata table (one row per speaker)."""
    from datasets import load_dataset

    local_root = os.environ.get("THREEM_DATA_DIR")
    if local_root:
        files = sorted(str(p) for p in (Path(local_root) / "speakers").glob("*.parquet"))
        return load_dataset("parquet", data_files=files, split="train")
    return load_dataset(config.hf_repo(), "speakers", split="train")


def audio_of(row: dict) -> AudioClip:
    audio = row["audio"]
    data = audio.get("bytes")
    if data is None:
        with open(audio["path"], "rb") as handle:
            data = handle.read()
    return AudioClip(data=data, name=audio.get("path") or "audio.flac")


def image_bytes_of(row: dict) -> Optional[bytes]:
    image = row.get("image")
    if image is None:
        return None
    data = image.get("bytes")
    if data is None:
        with open(image["path"], "rb") as handle:
            data = handle.read()
    return data


def realisation_of(dataset: str, row: dict) -> str:
    """Identifier of the voice (or voice pair) of a row, unique within an item."""
    if dataset == "samsum":
        return str(row["mix_id"])
    return str(row["speaker_id"])


def iter_rows(dataset: str, lang: str, streaming: bool = True) -> Iterator[dict]:
    yield from load_split(dataset, lang, streaming=streaming)


def english_choices(dataset: str = "global_mmlu") -> dict[str, list[str]]:
    """``id -> English options`` for cross-lingual option-text matching in the parser.

    Items are aligned across languages, so the English split of the same ``id``
    gives the English wording of each option. Only text columns are read.
    """
    table: dict[str, list[str]] = {}
    for row in load_split(dataset, "en", streaming=True, columns=["id", "choices"]):
        table.setdefault(str(row["id"]), list(row["choices"]))
    return table
