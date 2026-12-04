"""Model registry.

``get_model("voxtral-mini")`` builds the adapter; nothing heavy is imported until
then. To add a model, write an :class:`~threem.models.base.AudioLLM` subclass and
register a factory with :func:`register` (see ``docs/add_a_model.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .base import AudioLLM


@dataclass(frozen=True)
class ModelSpec:
    display_name: str          # name used in the paper and in docs/leaderboard.csv
    checkpoint: str            # Hugging Face checkpoint
    supports_image: bool
    backend: str
    factory: Callable[..., AudioLLM]


def _openai_compat(served_model: str, supports_image: bool, **defaults):
    def build(name: str, checkpoint: str, **kwargs) -> AudioLLM:
        from .openai_compat import OpenAICompatModel
        return OpenAICompatModel(name, served_model, supports_image, **{**defaults, **kwargs})
    return build


def _voxtral(name: str, checkpoint: str, **kwargs) -> AudioLLM:
    from .voxtral import VoxtralModel
    return VoxtralModel(name, checkpoint, **kwargs)


def _qwen(name: str, checkpoint: str, **kwargs) -> AudioLLM:
    from .qwen_omni import Qwen3OmniModel
    return Qwen3OmniModel(name, checkpoint, **kwargs)


def _gemma4(name: str, checkpoint: str, **kwargs) -> AudioLLM:
    from .gemma4 import Gemma4Model
    return Gemma4Model(name, checkpoint, **kwargs)


def _kimi(name: str, checkpoint: str, **kwargs) -> AudioLLM:
    from .kimi_audio import KimiAudioModel
    return KimiAudioModel(name, checkpoint, **kwargs)


# The nine models of the paper, in the order of its tables.
MODELS: dict[str, ModelSpec] = {
    "qwen3-omni": ModelSpec("Qwen3-Omni 30B", "Qwen/Qwen3-Omni-30B-A3B-Instruct", True,
                            "vLLM (in-process)", _qwen),
    "voxtral-small": ModelSpec("Voxtral Small 24B", "mistralai/Voxtral-Small-24B-2507", False,
                               "vLLM server", _voxtral),
    "voxtral-mini": ModelSpec("Voxtral Mini 3B", "mistralai/Voxtral-Mini-3B-2507", False,
                              "vLLM server", _voxtral),
    "gemma-4-e4b": ModelSpec("Gemma 4 E4B", "google/gemma-4-E4B-it", True,
                             "Transformers", _gemma4),
    "gemma-4-e2b": ModelSpec("Gemma 4 E2B", "google/gemma-4-E2B-it", True,
                             "Transformers", _gemma4),
    "gemma-3n-e4b": ModelSpec("Gemma 3n E4B", "google/gemma-3n-E4B-it", True,
                              "vLLM server (OpenAI-compatible)",
                              _openai_compat("google/gemma-3n-e4b-it", True)),
    "gemma-3n-e2b": ModelSpec("Gemma 3n E2B", "google/gemma-3n-E2B-it", True,
                              "vLLM server (OpenAI-compatible)",
                              _openai_compat("google/gemma-3n-e2b-it", True)),
    "kimi-audio": ModelSpec("Kimi-Audio 7B", "moonshotai/Kimi-Audio-7B-Instruct", False,
                            "official inference code", _kimi),
    "phi-4-mm": ModelSpec("Phi-4-MM", "microsoft/Phi-4-multimodal-instruct", True,
                          "vLLM server (OpenAI-compatible)",
                          _openai_compat("microsoft/phi-4-multimodal-instruct", True,
                                         image_max_side=1344,
                                         drop_last_window_on_processor_error=True)),
}


def register(name: str, spec: ModelSpec) -> None:
    if name in MODELS:
        raise ValueError(f"model {name!r} is already registered")
    MODELS[name] = spec


def model_names() -> list[str]:
    return list(MODELS)


def display_name(name: str) -> str:
    return MODELS[name].display_name if name in MODELS else name


def get_model(name: str, **kwargs) -> AudioLLM:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; available: {', '.join(MODELS)}")
    spec = MODELS[name]
    return spec.factory(name, spec.checkpoint, **kwargs)
