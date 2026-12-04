"""Qwen3-Omni 30B (``Qwen/Qwen3-Omni-30B-A3B-Instruct``) run in-process with vLLM.

Requires ``vllm``, ``transformers`` with ``Qwen3OmniMoeProcessor`` and
``qwen-omni-utils``. Content order is text, image, audio. Greedy decoding
(temperature 0, ``top_p=1``, ``top_k=-1``), text output only.

Environment overrides: ``QWEN_MODEL_PATH`` (local checkpoint directory),
``QWEN_GPU_MEMORY_UTILIZATION`` (0.95), ``QWEN_MAX_NUM_SEQS`` (4),
``QWEN_MAX_MODEL_LEN`` (16384), ``QWEN_LIMIT_AUDIO_PER_PROMPT`` (64).
"""
from __future__ import annotations

import os
from typing import Optional

from ..data import AudioClip
from .base import AudioLLM, image_suffix, temp_files


class Qwen3OmniModel(AudioLLM):
    supports_image = True
    needs_chunking = False

    def __init__(self, name: str, checkpoint: str) -> None:
        super().__init__()
        import torch
        from transformers import Qwen3OmniMoeProcessor
        from vllm import LLM

        self.name = name
        self.checkpoint = os.environ.get("QWEN_MODEL_PATH") or checkpoint
        self._processor = Qwen3OmniMoeProcessor.from_pretrained(self.checkpoint)
        self._llm = LLM(
            model=self.checkpoint,
            trust_remote_code=True,
            gpu_memory_utilization=float(os.environ.get("QWEN_GPU_MEMORY_UTILIZATION", "0.95")),
            tensor_parallel_size=torch.cuda.device_count() or 1,
            limit_mm_per_prompt={"image": 4, "video": 2,
                                 "audio": int(os.environ.get("QWEN_LIMIT_AUDIO_PER_PROMPT", "64"))},
            max_num_seqs=int(os.environ.get("QWEN_MAX_NUM_SEQS", "4")),
            max_model_len=int(os.environ.get("QWEN_MAX_MODEL_LEN", "16384")),
            seed=1234,
        )

    def generate(self, audio: AudioClip, prompt: str, image: Optional[bytes] = None) -> str:
        from qwen_omni_utils import process_mm_info
        from vllm import SamplingParams

        image_blobs = [image] if image is not None else []
        with temp_files(self.audio_parts(audio), ".wav") as audio_paths, \
                temp_files(image_blobs, image_suffix(image) if image is not None else ".jpg") as image_paths:
            content: list[dict] = []
            if prompt:
                content.append({"type": "text", "text": prompt})
            content += [{"type": "image", "image": path} for path in image_paths]
            content += [{"type": "audio", "audio": path} for path in audio_paths]
            messages = [{"role": "user", "content": content}]
            prompt_text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            audios, images, _ = process_mm_info(messages, use_audio_in_video=False)

        request = {"prompt": prompt_text, "multi_modal_data": {},
                   "mm_processor_kwargs": {"use_audio_in_video": False}}
        if images is not None:
            request["multi_modal_data"]["image"] = images
        if audios is not None:
            request["multi_modal_data"]["audio"] = audios
        params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=self.max_new_tokens)
        outputs = self._llm.generate([request], sampling_params=[params])
        if not outputs or not outputs[0].outputs:
            self.last_finish_reason = None
            return ""
        first = outputs[0].outputs[0]
        self.last_finish_reason = getattr(first, "finish_reason", None)
        return (first.text or "").strip()
