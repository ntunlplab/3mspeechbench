"""Constants shared by data loading, inference and metrics."""
from __future__ import annotations

import os

# Hugging Face dataset repository. Override with the THREEM_HF_REPO environment variable.
HF_REPO_DEFAULT = "ntunlplab/3MSpeechBench-Lite"


def hf_repo() -> str:
    return os.environ.get("THREEM_HF_REPO", HF_REPO_DEFAULT)


MCQA_DATASETS = ("global_mmlu", "cvqa")
SUMMARIZATION_DATASETS = ("crosssum", "samsum")
DATASETS = MCQA_DATASETS + SUMMARIZATION_DATASETS

# Splits (language codes) per subset, in the order of the dataset card. Chinese has two splits:
# ``zhs`` (Simplified) and ``zht`` (Traditional).
DATASET_LANGUAGES = {
    "global_mmlu": ("en", "zhs", "zht", "ko", "ja", "hi", "pt", "es", "de", "fr", "it", "ru"),
    "cvqa": ("en", "zhs", "zht", "ko", "ja", "hi", "pt", "es", "ru"),
    "crosssum": ("en", "zhs", "zht", "ko", "ja", "hi", "pt", "es", "fr", "ru"),
    "samsum": ("en",),
}

# Language names exactly as they were written into the prompts of the paper's runs
# (summarization prompt "Output Language: ..." and the unit-extraction request).
LANGUAGE_NAMES = {
    "en": "English",
    "zhs": "Chinese_Simplified",
    "zht": "Chinese_Traditional",
    "ru": "Russian",
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "hi": "Hindi",
}

# Number of spoken realisations of one item: 10 speakers, or 25 female-male voice pairs.
GROUP_SIZE = {"global_mmlu": 10, "cvqa": 10, "crosssum": 10, "samsum": 25}

# Fixed, non-overlapping window (seconds) used when a model cannot take the whole
# recording in one audio input. Multiple-choice prompts were cut every 25 s,
# articles and dialogues every 29 s.
CHUNK_SECONDS = {"global_mmlu": 25.0, "cvqa": 25.0, "crosssum": 29.0, "samsum": 29.0}
# CrossSum recordings shorter than this were passed whole even to chunking models.
CROSSSUM_MIN_SECONDS_TO_CHUNK = 30.0
# A trailing window shorter than this is dropped: a near-silent sliver makes some
# audio processors (Phi-4-MM) reject the whole request.
MIN_CHUNK_SECONDS = 0.2

# Decoding limits of the paper's runs (greedy decoding, temperature 0).
MAX_NEW_TOKENS = {"global_mmlu": 8192, "cvqa": 8192, "crosssum": 256, "samsum": 256}

CHOICE_LETTERS = ("A", "B", "C", "D")
