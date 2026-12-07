"""Kimi-Audio 7B Instruct through its official inference package.

Port of the runner used for the paper. Install the official code
(https://github.com/MoonshotAI/Kimi-Audio) so that ``kimia_infer`` is importable.
The model receives the text instruction followed by the whole recording (no
windows: its Whisper front end handles long audio) and returns text only; the
audio-generation stack is not loaded. Decoding is greedy (text temperature 0).

Environment override: ``KIMI_MODEL_PATH`` (local checkpoint directory).

The official API does not report why generation stopped. The finish reason is
derived from the token count of the reply when the tokenizer is reachable, and is
``None`` otherwise.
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
        import torch
        from kimia_infer.api.kimia import KimiAudio

        self._torch = torch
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
            with self._torch.inference_mode():
                _, text = self._model.generate(
                    messages, output_type="text", max_new_tokens=self.max_new_tokens,
                    audio_temperature=0.0, audio_top_k=5,
                    text_temperature=0.0, text_top_k=5,
                    audio_repetition_penalty=1.0, audio_repetition_window_size=64,
                    text_repetition_penalty=1.0, text_repetition_window_size=16)
        reply = (text or "").strip()
        tokens = self._count_tokens(reply)
        self.last_finish_reason = (None if tokens is None
                                   else "length" if tokens >= self.max_new_tokens else "stop")
        return reply

    def _count_tokens(self, text: str) -> Optional[int]:
        """Length of the reply in tokens, or ``None`` if no tokenizer is reachable."""
        for owner in (self._model, getattr(self._model, "prompt_manager", None)):
            if owner is None:
                continue
            for attribute in ("text_tokenizer", "tokenizer"):
                try:
                    tokenizer = getattr(owner, attribute, None)
                    if tokenizer is not None:
                        return len(tokenizer.encode(text))
                except Exception:
                    continue
        return None
