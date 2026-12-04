"""Kimi-Audio 7B Instruct through its official inference package.

Install the official code (https://github.com/MoonshotAI/Kimi-Audio) so that
``kimia_infer`` is importable. The model receives the text instruction followed by
the recording and returns text only. Greedy decoding is requested by setting the
text temperature to 0; the remaining sampling arguments are the values of the
official example.

Environment override: ``KIMI_MODEL_PATH`` (local checkpoint directory).

Note: the official API does not report whether a reply stopped at the token limit,
so truncated replies cannot be detected for this model.
"""
from __future__ import annotations

import os
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, temp_files


class KimiAudioModel(AudioLLM):
    supports_image = False
    needs_chunking = False

    def __init__(self, name: str, checkpoint: str) -> None:
        super().__init__()
        from kimia_infer.api.kimia import KimiAudio

        self.name = name
        self.checkpoint = os.environ.get("KIMI_MODEL_PATH") or checkpoint
        self._model = KimiAudio(model_path=self.checkpoint, load_detokenizer=False)

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        if image is not None:
            raise ValueError(f"{self.name} does not accept image input")
        with temp_files([audio.wav_bytes()], ".wav") as paths:
            messages = [
                {"role": "user", "message_type": "text", "content": prompt},
                {"role": "user", "message_type": "audio", "content": paths[0]},
            ]
            _, text = self._model.generate(
                messages, output_type="text",
                audio_temperature=0.8, audio_top_k=10,
                text_temperature=0.0, text_top_k=5,
                audio_repetition_penalty=1.0, audio_repetition_window_size=64,
                text_repetition_penalty=1.0, text_repetition_window_size=16,
                max_new_tokens=self.max_new_tokens)
        self.last_finish_reason = None
        return (text or "").strip()
