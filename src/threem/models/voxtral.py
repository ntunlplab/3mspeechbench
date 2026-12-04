"""Voxtral Small 24B / Mini 3B served by vLLM.

Start the server first, e.g.::

    vllm serve mistralai/Voxtral-Mini-3B-2507 \\
        --tokenizer_mode mistral --config_format mistral --load_format mistral \\
        --host 127.0.0.1 --port 8001

The request is built with ``mistral_common`` (audio chunk(s) first, then the text
instruction) and sent through the OpenAI client. Voxtral takes the whole recording
as one audio input.
"""
from __future__ import annotations

import os
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, temp_files

DEFAULT_BASE_URL = "http://127.0.0.1:8001/v1"


class VoxtralModel(AudioLLM):
    supports_image = False
    needs_chunking = False

    def __init__(self, name: str, checkpoint: str, base_url: Optional[str] = None) -> None:
        super().__init__()
        from mistral_common.audio import Audio
        from mistral_common.protocol.instruct.messages import AudioChunk, TextChunk, UserMessage
        from openai import OpenAI

        self.name = name
        self.checkpoint = os.environ.get("THREEM_SERVED_MODEL", checkpoint)
        self.base_url = base_url or os.environ.get("THREEM_BASE_URL") or DEFAULT_BASE_URL
        self._Audio, self._AudioChunk = Audio, AudioChunk
        self._TextChunk, self._UserMessage = TextChunk, UserMessage
        self._client = OpenAI(api_key=os.environ.get("THREEM_API_KEY", "EMPTY"), base_url=self.base_url)

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        if image is not None:
            raise ValueError(f"{self.name} does not accept image input")
        with temp_files(self.audio_parts(audio), ".wav") as paths:
            parts = [self._AudioChunk.from_audio(self._Audio.from_file(path, strict=False)) for path in paths]
        if prompt:
            parts.append(self._TextChunk(text=prompt))
        message = self._UserMessage(content=parts).to_openai()
        response = self._client.chat.completions.create(
            model=self.checkpoint, messages=[message],
            temperature=0.0, top_p=1.0, max_tokens=self.max_new_tokens)
        if not response.choices:
            self.last_finish_reason = None
            return ""
        choice = response.choices[0]
        self.last_finish_reason = getattr(choice, "finish_reason", None)
        return (choice.message.content or "").strip()
