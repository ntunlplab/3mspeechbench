"""Models reached through an OpenAI-compatible ``/chat/completions`` endpoint.

Used for Gemma 3n (E4B / E2B) and Phi-4 Multimodal. The same request works against
a self-hosted vLLM server and against the NVIDIA API catalog; choose with
``base_url``. Content order is image, audio window(s), text; audio is sent as
base64 WAV ``input_audio`` parts.
"""
from __future__ import annotations

import base64
import os
import time
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, image_mime

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
_RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAICompatModel(AudioLLM):
    needs_chunking = True

    def __init__(self, name: str, served_model: str, supports_image: bool,
                 base_url: Optional[str] = None, api_key: Optional[str] = None,
                 timeout: float = 120.0, max_retries: int = 3) -> None:
        super().__init__()
        self.name = name
        self.supports_image = supports_image
        self.served_model = os.environ.get("THREEM_SERVED_MODEL", served_model)
        self.base_url = (base_url or os.environ.get("THREEM_BASE_URL") or NVIDIA_BASE_URL).rstrip("/")
        keys = api_key or os.environ.get("THREEM_API_KEY") or os.environ.get("NV_API_KEY") or "EMPTY"
        self.api_keys = [key.strip() for key in keys.split(",") if key.strip()]
        self.timeout = timeout
        self.max_retries = max_retries
        self._calls = 0

    def _content(self, audio: AudioClip, prompt: str, image: Optional[bytes]) -> list[dict]:
        content: list[dict] = []
        if image is not None:
            encoded = base64.b64encode(image).decode("utf-8")
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{image_mime(image)};base64,{encoded}"}})
        for part in self.audio_parts(audio):
            content.append({"type": "input_audio",
                            "input_audio": {"data": base64.b64encode(part).decode("utf-8"), "format": "wav"}})
        if prompt:
            content.append({"type": "text", "text": prompt})
        return content

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        import requests

        payload = {
            "model": self.served_model,
            "messages": [{"role": "user", "content": self._content(audio, prompt, image)}],
            "temperature": 0,
            "max_tokens": self.max_new_tokens,
        }
        last_error = "no attempt made"
        for attempt in range(self.max_retries + 1):
            key = self.api_keys[self._calls % len(self.api_keys)]
            self._calls += 1
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                         "Accept": "application/json"},
                json=payload, timeout=self.timeout)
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
