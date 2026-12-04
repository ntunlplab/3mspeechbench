"""Prompts of the paper's runs, verbatim.

The audio already contains the spoken question and options (multiple choice) or
the spoken article / dialogue; the text prompt only carries the instruction.
"""
from __future__ import annotations

import re

from . import config

# Shared by Spoken Global MMLU and Spoken CVQA (for CVQA the image is an extra input).
MCQA_PROMPT = (
    "Listen carefully and answer the following question. Let's think step by step, "
    "and write down the concise reasoning.\n"
    ' The last answer line MUST be "Answer: $LETTER$", where $LETTER$ is one of A, B, C, D.'
)

_CROSSSUM_TEMPLATE = """You are a news summarization system.

Based on the spoken news content provided, write a summary with the following requirements:
1. Output Language: {language}
2. Length: 1-2 sentences (aim for a short lead-style news intro, similar to professional BBC-style summaries)
3. Output only the summary text. Do NOT include a title, bullet points, explanations, or any extra commentary.
4. Do NOT add information that is not present in the input. If something is uncertain, phrase it conservatively.
"""

_SAMSUM_TEMPLATE = """You are a dialogue summarization system.

{speaker_line}Based on the spoken conversation provided, write a summary with the following requirements:
1. Output Language: English
2. Length: 1-2 sentences
3. Output only the summary text. Do NOT include a title, bullet points, explanations, or any extra commentary.
4. Do NOT add information that is not present in the conversation.
"""

_TURN_NAME = re.compile(r"^([A-Za-z][A-Za-z ]{0,29}):\s")


def mcqa_prompt() -> str:
    return MCQA_PROMPT


def crosssum_prompt(lang: str) -> str:
    """``lang`` is the ISO split name; the prompt carries the language name used in the paper's runs."""
    return _CROSSSUM_TEMPLATE.format(language=config.LANGUAGE_NAMES[lang])


def dialogue_participants(dialogue: str) -> list[str]:
    """Participant names in order of first appearance, read from the ``Name: text`` turns."""
    names = []
    for line in dialogue.split("\n"):
        match = _TURN_NAME.match(line)
        if match and match.group(1) not in names:
            names.append(match.group(1))
    return names


def samsum_prompt(dialogue: str) -> str:
    names = dialogue_participants(dialogue)
    speaker_line = f"The speakers in this conversation are: {' and '.join(names)}.\n\n" if names else ""
    return _SAMSUM_TEMPLATE.format(speaker_line=speaker_line)


def summarization_prompt(dataset: str, lang: str, row: dict) -> str:
    if dataset == "crosssum":
        return crosssum_prompt(lang)
    if dataset == "samsum":
        return samsum_prompt(row["dialogue"])
    raise ValueError(f"not a summarization dataset: {dataset}")
