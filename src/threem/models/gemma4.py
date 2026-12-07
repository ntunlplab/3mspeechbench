"""Gemma 4 E4B / E2B run locally with Hugging Face Transformers.

Requires a ``transformers`` release with Gemma 4 support
(``AutoModelForMultimodalLM``), plus ``accelerate``, ``torchvision`` and
``librosa``. Port of the single-request path of the paper's runner: content order
is image (CVQA), audio window(s), text; thinking is disabled; decoding is greedy.
The paper's runs batched requests (left-padded); this adapter sends one at a time. Gemma 4 takes at most 30 s per audio input, so long
recordings are sent as consecutive windows.

Environment overrides: ``GEMMA4_MODEL_PATH`` (local checkpoint directory),
``GEMMA4_DTYPE`` (default ``bfloat16``, the precision of the paper's runs).
"""
from __future__ import annotations

import os
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, image_suffix, temp_files


class Gemma4Model(AudioLLM):
    supports_image = True
    needs_chunking = True

    def __init__(self, name: str, checkpoint: str) -> None:
        super().__init__()
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.name = name
        self.checkpoint = os.environ.get("GEMMA4_MODEL_PATH") or checkpoint
        dtype = getattr(torch, os.environ.get("GEMMA4_DTYPE", "bfloat16"))
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(self.checkpoint)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.checkpoint, dtype=dtype, device_map="auto", low_cpu_mem_usage=True)
        self._model.eval()

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        image_blobs = [image] if image is not None else []
        with temp_files(self.audio_parts(audio), ".wav") as audio_paths, \
                temp_files(image_blobs, image_suffix(image) if image is not None else ".jpg") as image_paths:
            content = [{"type": "image", "image": path} for path in image_paths]
            content += [{"type": "audio", "audio": path} for path in audio_paths]
            content.append({"type": "text", "text": prompt})
            inputs = self._processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False,
            ).to(self._model.device)
        for key, tensor in inputs.items():
            if self._torch.is_floating_point(tensor):
                inputs[key] = tensor.to(dtype=self._model.dtype)

        prompt_length = inputs["input_ids"].shape[-1]
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, do_sample=False, max_new_tokens=self.max_new_tokens)
        new_tokens = output[0][prompt_length:]
        self.last_finish_reason = "length" if int(new_tokens.shape[-1]) >= self.max_new_tokens else "stop"
        return self._processor.decode(new_tokens, skip_special_tokens=True).strip()
