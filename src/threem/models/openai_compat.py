"""Gemma 3n (E4B / E2B) and Phi-4 Multimodal behind an OpenAI-compatible endpoint.

Port of the client used for the paper's runs against a local vLLM server (launch
commands in docs/reproduction.md). One user message: image (CVQA), one
``input_audio`` part per audio window (base64 WAV), then the text instruction;
temperature 0, ``top_p`` 1. If a request fails, the client waits for the server's
``/health`` endpoint and retries once, sending the whole recording as a single
audio input when the request carried several windows.

Environment
-----------
``THREEM_BASE_URL``            endpoint (default: the NVIDIA API catalog)
``THREEM_SERVED_MODEL``        model name the endpoint expects for audio requests
``THREEM_SERVED_MODEL_IMAGE``  model name for image + audio requests, if different
                               (Phi-4-MM on vLLM: the ``vision`` LoRA adapter)
``THREEM_API_KEY``             key(s), comma-separated for rotation
``THREEM_PAD_AUDIO_SECONDS``   pad all audio windows of a request with trailing
                               silence to one length, at least this many seconds
                               (Gemma 3n on vLLM 0.13 needs 29; see
                               docs/reproduction.md)
"""
from __future__ import annotations

import base64
import io
import os
import time
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, image_mime

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"


def pad_wavs(wavs: list[bytes], seconds: float) -> list[bytes]:
    """Pad every clip with trailing silence to one common length.

    The length is the longest clip or ``seconds``, whichever is larger. Clips of
    differing formats, or clips that are already equal, are returned unchanged.
    """
    import wave

    frames, params = [], None
    for wav in wavs:
        with wave.open(io.BytesIO(wav), "rb") as reader:
            current = reader.getparams()
            if params is None:
                params = current
            elif (current.nchannels, current.sampwidth, current.framerate) != (
                    params.nchannels, params.sampwidth, params.framerate):
                return wavs
            frames.append(reader.readframes(current.nframes))
    if not frames:
        return wavs
    block = params.nchannels * params.sampwidth
    longest = max(max(len(f) for f in frames), int(round(seconds * params.framerate)) * block)
    if all(len(f) == longest for f in frames):
        return wavs
    padded = []
    for f in frames:
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(params.nchannels)
            writer.setsampwidth(params.sampwidth)
            writer.setframerate(params.framerate)
            writer.writeframes(f + b"\x00" * (longest - len(f)))
        padded.append(buffer.getvalue())
    return padded


def downscale_image(image: bytes, max_side: int) -> bytes:
    """Re-encode an image as JPEG with its longer side capped at ``max_side`` pixels.

    Images within the limit are returned unchanged.
    """
    from PIL import Image

    with Image.open(io.BytesIO(image)) as picture:
        if max(picture.size) <= max_side:
            return image
        small = picture.convert("RGB")
        small.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        small.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue()


class OpenAICompatModel(AudioLLM):
    needs_chunking = True

    def __init__(self, name: str, served_model: str, supports_image: bool,
                 base_url: Optional[str] = None, api_key: Optional[str] = None,
                 served_model_image: Optional[str] = None,
                 image_max_side: Optional[int] = None,
                 timeout: float = 600.0, recover_seconds: float = 600.0) -> None:
        super().__init__()
        self.name = name
        self.supports_image = supports_image
        self.served_model = os.environ.get("THREEM_SERVED_MODEL", served_model)
        self.served_model_image = (os.environ.get("THREEM_SERVED_MODEL_IMAGE")
                                   or served_model_image or self.served_model)
        self.base_url = (base_url or os.environ.get("THREEM_BASE_URL") or NVIDIA_BASE_URL).rstrip("/")
        keys = api_key or os.environ.get("THREEM_API_KEY") or os.environ.get("NV_API_KEY") or "EMPTY"
        self.api_keys = [key.strip() for key in keys.split(",") if key.strip()]
        self.image_max_side = image_max_side
        pad = os.environ.get("THREEM_PAD_AUDIO_SECONDS")
        self.pad_audio_seconds = float(pad) if pad else None
        self.timeout = timeout
        self.recover_seconds = recover_seconds
        self.last_audio_fallback: Optional[str] = None
        self._calls = 0

    def _content(self, parts: list[bytes], prompt: str, image: Optional[bytes]) -> list[dict]:
        content: list[dict] = []
        if image is not None:
            encoded = base64.b64encode(image).decode("utf-8")
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{image_mime(image)};base64,{encoded}"}})
        for part in parts:
            content.append({"type": "input_audio",
                            "input_audio": {"data": base64.b64encode(part).decode("utf-8"), "format": "wav"}})
        if prompt:
            content.append({"type": "text", "text": prompt})
        return content

    def _post(self, parts: list[bytes], prompt: str, image: Optional[bytes]):
        """One request; returns ``(choices, None)`` or ``(None, error text)``."""
        import requests

        payload = {
            "model": self.served_model_image if image is not None else self.served_model,
            "messages": [{"role": "user", "content": self._content(parts, prompt, image)}],
            "temperature": 0,
            "top_p": 1.0,
            "max_tokens": self.max_new_tokens,
        }
        key = self.api_keys[self._calls % len(self.api_keys)]
        self._calls += 1
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                         "Accept": "application/json"},
                json=payload, timeout=self.timeout)
        except requests.RequestException as error:
            return None, f"{type(error).__name__}: {error}"
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}: {response.text[:500]}"
        return response.json().get("choices") or [], None

    def _wait_healthy(self) -> bool:
        """Poll ``<server>/health`` until it answers (a supervised server restarts after a crash)."""
        import requests

        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        deadline = time.time() + self.recover_seconds
        while True:
            try:
                if requests.get(root.rstrip("/") + "/health", timeout=5).status_code == 200:
                    return True
            except requests.RequestException:
                pass
            if time.time() >= deadline:
                return False
            time.sleep(5)

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        windows = self.audio_parts(audio)
        parts = pad_wavs(windows, self.pad_audio_seconds) if self.pad_audio_seconds else windows
        if image is not None and self.image_max_side:
            image = downscale_image(image, self.image_max_side)
        self.last_audio_fallback = None

        choices, error = self._post(parts, prompt, image)
        if choices is None:
            if not self._wait_healthy():
                raise RuntimeError(f"{self.name}: server at {self.base_url} did not recover ({error})")
            if len(windows) > 1:
                # one audio input cannot trigger the unequal-length failure of multi-audio prompts
                parts = [audio.wav_bytes()]
                self.last_audio_fallback = "full_audio"
            choices, error = self._post(parts, prompt, image)
            if choices is None:
                raise RuntimeError(f"{self.name}: request to {self.base_url} failed after recovery ({error})")
        if not choices:
            self.last_finish_reason = None
            return ""
        self.last_finish_reason = choices[0].get("finish_reason")
        text = (choices[0].get("message") or {}).get("content")
        return text.strip() if isinstance(text, str) else ""
