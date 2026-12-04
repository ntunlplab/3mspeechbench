"""Minimal interface every evaluated model implements."""
from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from typing import Iterator, Optional

from ..data import AudioClip


class AudioLLM:
    """One model under evaluation.

    Subclasses implement :meth:`generate`. Decoding is greedy (temperature 0) in
    every adapter; ``max_new_tokens`` is set by the inference driver before each
    task (8,192 for multiple choice, 256 for summarization).

    Attributes
    ----------
    name: registry key, also the directory name under ``outputs/``.
    supports_image: False for audio-only models (they are skipped on ``cvqa``).
    needs_chunking: True if the model cannot take a long recording as one audio
        input; the driver then sets ``chunk_seconds`` and the adapter sends the
        recording as consecutive fixed-length windows.
    last_finish_reason: ``"stop"`` / ``"length"`` / ``None`` for the latest call.
        A reply cut at the token limit is scored as unanswered.
    """

    name: str = ""
    supports_image: bool = False
    needs_chunking: bool = False

    def __init__(self) -> None:
        self.max_new_tokens: int = 8192
        self.chunk_seconds: Optional[float] = None
        self.last_finish_reason: Optional[str] = None

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        """Return the model's text reply to one spoken input.

        ``audio`` is the full spoken prompt, ``prompt`` the text instruction and
        ``image`` the encoded image bytes (CVQA only).
        """
        raise NotImplementedError

    def audio_parts(self, audio: AudioClip) -> list[bytes]:
        """WAV bytes of the recording, split into windows when ``chunk_seconds`` is set."""
        return audio.wav_chunks(self.chunk_seconds if self.needs_chunking else None)


@contextmanager
def temp_files(blobs: list[bytes], suffix: str) -> Iterator[list[str]]:
    """Write byte blobs to temporary files for back-ends that take file paths."""
    paths: list[str] = []
    try:
        for blob in blobs:
            handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
            handle.write(blob)
            handle.close()
            paths.append(handle.name)
        yield paths
    finally:
        for path in paths:
            try:
                os.unlink(path)
            except OSError:
                pass


def image_suffix(image: bytes) -> str:
    if image[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if image[:4] == b"RIFF" and image[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def image_mime(image: bytes) -> str:
    return {".png": "image/png", ".webp": "image/webp", ".jpg": "image/jpeg"}[image_suffix(image)]
