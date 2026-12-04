"""Models reached through an OpenAI-compatible ``/chat/completions`` endpoint.

Used for Gemma 3n (E4B / E2B) and Phi-4 Multimodal. In the paper these models
were served by a local vLLM server; the same request also works against a hosted
endpoint such as the NVIDIA API catalog. Content order is image, audio window(s),
text; audio is sent as base64 WAV ``input_audio`` parts.

Environment
-----------
``THREEM_BASE_URL``            endpoint (default: the NVIDIA API catalog)
``THREEM_SERVED_MODEL``        model name the endpoint expects for audio requests
``THREEM_SERVED_MODEL_IMAGE``  model name for image + audio requests, if different
                               (Phi-4-MM on vLLM: the vision LoRA adapter)
``THREEM_API_KEY``             key(s), comma-separated for rotation
``THREEM_PAD_AUDIO_SECONDS``   pad every audio window with trailing silence to this
                               length (off by default; see docs/reproduction.md)

See docs/reproduction.md for what is known about the paper's serving setup.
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
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


def pad_wav(wav: bytes, seconds: float) -> bytes:
    """Append silence so the clip lasts ``seconds``; longer clips are returned as is."""
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(io.BytesIO(wav), dtype="float32", always_2d=False)
    target = int(round(seconds * rate))
    if len(samples) >= target:
        return wav
    padded = np.concatenate([samples, np.zeros(target - len(samples), dtype="float32")])
    buffer = io.BytesIO()
    sf.write(buffer, padded, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def downscale_image(image: bytes, max_side: int) -> bytes:
    """Shrink an image so its longer side is at most ``max_side`` pixels."""
    from PIL import Image

    picture = Image.open(io.BytesIO(image))
    if max(picture.size) <= max_side:
        return image
    scale = max_side / float(max(picture.size))
    size = (max(1, round(picture.width * scale)), max(1, round(picture.height * scale)))
    buffer = io.BytesIO()
    picture.convert("RGB").resize(size, Image.LANCZOS).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


class OpenAICompatModel(AudioLLM):
    needs_chunking = True

    def __init__(self, name: str, served_model: str, supports_image: bool,
                 base_url: Optional[str] = None, api_key: Optional[str] = None,
                 served_model_image: Optional[str] = None,
                 image_max_side: Optional[int] = None,
                 drop_last_window_on_processor_error: bool = False,
                 timeout: float = 120.0, max_retries: int = 3) -> None:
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
        self.drop_last_window_on_processor_error = drop_last_window_on_processor_error
        pad = os.environ.get("THREEM_PAD_AUDIO_SECONDS")
        self.pad_audio_seconds = float(pad) if pad else None
        self.timeout = timeout
        self.max_retries = max_retries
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

    def _post(self, payload: dict):
        import requests

        key = self.api_keys[self._calls % len(self.api_keys)]
        self._calls += 1
        return requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                     "Accept": "application/json"},
            json=payload, timeout=self.timeout)

    def _payload(self, parts: list[bytes], prompt: str, image: Optional[bytes]) -> dict:
        return {
            "model": self.served_model_image if image is not None else self.served_model,
            "messages": [{"role": "user", "content": self._content(parts, prompt, image)}],
            "temperature": 0,
            "max_tokens": self.max_new_tokens,
        }

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        parts = self.audio_parts(audio)
        if self.pad_audio_seconds:
            parts = [pad_wav(part, self.pad_audio_seconds) for part in parts]
        if image is not None and self.image_max_side:
            image = downscale_image(image, self.image_max_side)
        self.last_audio_fallback = None

        last_error = "no attempt made"
        for attempt in range(self.max_retries + 1):
            response = self._post(self._payload(parts, prompt, image))
            if (response.status_code == 400 and self.drop_last_window_on_processor_error
                    and len(parts) > 1 and "Failed to apply Phi4MMProcessor" in response.text):
                # The processor rejects some multi-window requests; retry once
                # without the last window.
                parts = parts[:-1]
                self.last_audio_fallback = "dropped_last_window"
                response = self._post(self._payload(parts, prompt, image))
            if response.status_code == 200:
                choices = response.json().get("choices") or []
                if not choices:
                    self.last_finish_reason = None
                    return ""
                self.last_finish_reason = choices[0].get("finish_reason")
                text = (choices[0].get("message") or {}).get("content")
                return text if isinstance(text, str) else ""
            last_error = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code not in _RETRY_STATUS:
                break
            time.sleep(2.0 * (2 ** attempt))
        raise RuntimeError(f"{self.name}: request to {self.base_url} failed ({last_error})")
