"""Central configuration for the 3MSpeechBench construction pipeline.

Every language-dependent choice, pause length, segment limit, threshold and
generation default used by the scripts in this directory lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Language:
    iso: str            # ISO 639-1 code; also the Chatterbox Multilingual ``language_id``
    name: str           # language name; also the Qwen3-ASR ``language`` argument
    omni_code: str      # Omnilingual ASR language code (<lang>_<script>)
    metric: str         # primary ASR metric: "cer" or "wer"


LANGUAGES = {
    lang.iso: lang
    for lang in (
        Language("en", "English", "eng_Latn", "wer"),
        Language("zh", "Chinese", "cmn_Hans", "cer"),
        Language("ja", "Japanese", "jpn_Jpan", "cer"),
        Language("ko", "Korean", "kor_Hang", "cer"),
        Language("es", "Spanish", "spa_Latn", "wer"),
        Language("fr", "French", "fra_Latn", "wer"),
        Language("de", "German", "deu_Latn", "wer"),
        Language("it", "Italian", "ita_Latn", "wer"),
        Language("pt", "Portuguese", "por_Latn", "wer"),
        Language("hi", "Hindi", "hin_Deva", "wer"),
    )
}

# Languages scored on characters (CER); every other language is scored on words (WER).
CER_LANGUAGES = frozenset(iso for iso, lang in LANGUAGES.items() if lang.metric == "cer")
WER_LANGUAGES = frozenset(LANGUAGES) - CER_LANGUAGES

# Languages covered by each source benchmark.
DATASET_LANGUAGES = {
    "global_mmlu": ("en", "zh", "ja", "ko", "es", "fr", "de", "it", "pt", "hi"),  # CohereLabs/Global-MMLU
    "cvqa": ("en", "zh", "ja", "ko", "es", "pt", "hi"),
    "crosssum": ("en", "zh", "ja", "ko", "es", "fr", "pt", "hi"),
    "samsum": ("en",),
}

# Scoring profile behind the released ``asr_error`` of every dataset and language.
# The profiles are implemented in text_norm.py, except the ones in UNPORTED_PROFILES.
_MMLU_PROFILES = {
    "en": "unified_sym_num", "zh": "unified_sym_num_zh_phonetic", "ja": "unified_sym_num_ja",
    "ko": "unified_sym_num_ko_v2+translit", "es": "unified_sym_num_es", "fr": "unified_sym_num_fr",
    "de": "unified_sym_num_de", "it": "unified_sym_num_it", "pt": "unified_sym_num_pt",
    "hi": "unified_sym_num_hi",
}
_CVQA_PROFILES = {
    "en": "unified_sym_num_cvqa_v2", "zh": "unified_sym_num_zh_phonetic", "ja": "unified_sym_num_ja",
    "ko": "unified_sym_num_ko_v2", "es": "unified_sym_num_cvqa_es", "pt": "unified_sym_num_cvqa_pt",
    "hi": "unified_sym_num_cvqa_hi",
}
_CROSSSUM_PROFILES = {
    "en": "unified_sym_num", "zh": "unified_sym_num_zhph", "ja": "unified_sym_num_jasrc",
    "ko": "unified_sym_num", "es": "unified_sym_num", "fr": "unified_sym_num",
    "pt": "unified_sym_num", "hi": "unified_sym_num",
}
RELEASE_PROFILE = {
    **{("global_mmlu", lang): profile for lang, profile in _MMLU_PROFILES.items()},
    **{("cvqa", lang): profile for lang, profile in _CVQA_PROFILES.items()},
    **{("crosssum", lang): profile for lang, profile in _CROSSSUM_PROFILES.items()},
    ("samsum", "en"): "unified_sym_num_samsum_v2",
}

# Release profiles whose definition was not available to this port. Scoring falls back to
# FALLBACK_PROFILE for them, which is stricter (no language-specific number words or shorthand).
UNPORTED_PROFILES = frozenset({
    "unified_sym_num_es", "unified_sym_num_fr", "unified_sym_num_de", "unified_sym_num_it",
    "unified_sym_num_pt", "unified_sym_num_hi", "unified_sym_num_cvqa_v2", "unified_sym_num_cvqa_es",
    "unified_sym_num_cvqa_pt", "unified_sym_num_cvqa_hi", "unified_sym_num_samsum_v2",
})
FALLBACK_PROFILE = "unified_sym_num"

# ASR systems behind the released value, and the reference length that weights a clip inside
# its item: "winner" = the length counted for the transcript with the lower error,
# "qwen" = the length counted for the Qwen3-ASR transcript whichever system wins.
RELEASE_BACKENDS = {
    "global_mmlu": ("qwen", "omni"),
    "cvqa": ("qwen", "omni"),
    "crosssum": ("qwen", "omni"),
    "samsum": ("qwen",),
}
RELEASE_CLIP_WEIGHT = {"global_mmlu": "qwen", "cvqa": "winner", "crosssum": "winner", "samsum": "winner"}

# Synthesis settings family of each dataset.
DATASET_TASK = {"global_mmlu": "mcqa", "cvqa": "mcqa", "crosssum": "article", "samsum": "dialogue"}


def release_profile(dataset: str, lang: str) -> str:
    try:
        return RELEASE_PROFILE[(dataset, lang)]
    except KeyError:
        raise ValueError(f"no release profile for dataset {dataset!r}, language {lang!r}") from None


def scoring_profile(dataset: str, lang: str) -> str:
    """The release profile, or FALLBACK_PROFILE when the release profile is not ported."""
    profile = release_profile(dataset, lang)
    return FALLBACK_PROFILE if profile in UNPORTED_PROFILES else profile


# English uses the English Chatterbox checkpoint (no ``language_id``); every other
# language uses the multilingual checkpoint with ``language_id=<iso>``.
ENGLISH_CHECKPOINT_LANGUAGE = "en"


def get_language(iso: str) -> Language:
    try:
        return LANGUAGES[iso]
    except KeyError:
        raise ValueError(f"unsupported language {iso!r}; choose from {sorted(LANGUAGES)}") from None


# ---------------------------------------------------------------------------
# TTS generation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TTSConfig:
    """Sampling controls passed to ``ChatterboxTTS.generate``."""

    temperature: float = 0.8
    cfg_weight: float = 0.5
    exaggeration: float = 0.5
    repetition_penalty: float = 1.2
    min_p: float = 0.05
    top_p: float = 1.0
    max_chars: int = 100            # segment length limit used by the text splitter
    seed: Optional[int] = None      # None: do not touch the RNG state

    def with_seed(self, seed: int) -> "TTSConfig":
        return replace(self, seed=int(seed))

    def generation_kwargs(self) -> dict:
        """Keyword arguments for ``model.generate``; the seed is applied to the RNG instead."""
        return {
            "temperature": self.temperature,
            "cfg_weight": self.cfg_weight,
            "exaggeration": self.exaggeration,
            "repetition_penalty": self.repetition_penalty,
            "min_p": self.min_p,
            "top_p": self.top_p,
        }


# Exaggeration used when the speaker conditionals are prepared from the reference clip.
SPEAKER_EXAGGERATION = 0.5

# First-pass synthesis: release defaults of Chatterbox, no fixed seed.
MCQA_TTS = TTSConfig(max_chars=60)        # questions and options (Global MMLU, CVQA)
ARTICLE_TTS = TTSConfig(max_chars=100)    # CrossSum articles
CUE_TTS = TTSConfig(max_chars=100, temperature=0.1)   # "Question", "Option A" ... cue phrases
# SAMSum turns: a turn that fits one segment (almost all of them) is generated with a lower
# guidance weight; longer turns use the article settings for every segment.
DIALOGUE_TTS = ARTICLE_TTS
DIALOGUE_SINGLE_SEGMENT_TTS = TTSConfig(max_chars=100, cfg_weight=0.3)

# Silence inserted between the segments of one clip (seconds).
MCQA_SEGMENT_SILENCE_SEC = 0.005
ARTICLE_SEGMENT_SILENCE_SEC = 0.1

# Very short inputs are wrapped in double quotes before synthesis.
SHORT_TEXT_MAX_LEN = 2       # whole clip text
SHORT_SEGMENT_MAX_LEN = 3    # one segment of a multi-segment clip

# Segments that consist of exactly one of these marks are skipped.
PUNCTUATION_ONLY_SEGMENTS = frozenset("«»。，！？、.!?；;:：")

# Spoken cue phrases (English for every language) and their file stems.
CUE_PHRASES = {
    "question": "Question",
    "a": "Option A",
    "b": "Option B",
    "c": "Option C",
    "d": "Option D",
}
MCQA_SEGMENTS = ("question_description", "option_a", "option_b", "option_c", "option_d")


# ---------------------------------------------------------------------------
# Assembly of the spoken prompts
# ---------------------------------------------------------------------------

PROMPT_SAMPLE_RATE = 16_000     # assembled model inputs: mono 16 kHz WAV
PROMPT_CHANNELS = 1
MCQA_PAUSE_MS = 500             # after the question, after every cue phrase, after every option
MCQA_CHUNK_MS = 25_000          # optional fixed-length parts for models that need short inputs
DIALOGUE_TURN_SILENCE_SEC = 0.1  # after every SAMSum turn
DIALOGUE_CHUNK_SEC = 29.0       # optional fixed-length parts of an assembled dialogue


# ---------------------------------------------------------------------------
# ASR gate
# ---------------------------------------------------------------------------

QWEN_ASR_CHECKPOINT = "Qwen/Qwen3-ASR-1.7B"
QWEN_ASR_DTYPE = "bfloat16"
QWEN_ASR_MAX_NEW_TOKENS = 8192
QWEN_ASR_MAX_BATCH = -1
OMNI_ASR_MODEL_CARD = "omniASR_LLM_Unlimited_7B_v2"
OMNI_ASR_BATCH_SIZE = 32        # use a smaller batch for long recordings

# An item (question with its options, article, or dialogue turn) is flagged when its
# ASR error is at least this value.
ASR_ERROR_THRESHOLD = 0.1

# Optional: clips up to ASR_PAD_MAX_DURATION_SEC long are padded with this much silence on
# both sides before transcription (0 disables padding).
ASR_PAD_SILENCE_SEC = 0.2
ASR_PAD_MAX_DURATION_SEC = 1.0


# ---------------------------------------------------------------------------
# ASV gate
# ---------------------------------------------------------------------------

# Speaker gate of the regeneration: the median similarity of a speaker's candidates may be
# at most this much below the median similarity of the audio they replace.
ASV_MAX_MEDIAN_DROP = 0.03
ASV_SAMPLE_RATE = 16_000


# ---------------------------------------------------------------------------
# Regeneration
# ---------------------------------------------------------------------------

# Candidate recipes, tried in order. "default" lowers the temperature; "resample" keeps the
# first-pass temperature and only redraws the seed / guidance weight (used where the
# low-temperature recipes dropped clauses in long Chinese, Japanese and Korean articles).
REGEN_RECIPES = {
    "default": (
        TTSConfig(temperature=0.3, cfg_weight=0.5, exaggeration=0.5, max_chars=100),
        TTSConfig(temperature=0.1, cfg_weight=0.3, exaggeration=0.5, max_chars=100),
    ),
    "resample": (
        TTSConfig(temperature=0.8, cfg_weight=0.5, exaggeration=0.5, max_chars=100),
        TTSConfig(temperature=0.8, cfg_weight=0.3, exaggeration=0.5, max_chars=100),
    ),
}

# Items whose original error is below this value only get the first recipe (0 disables).
REGEN_SINGLE_RECIPE_BELOW = 0.15
