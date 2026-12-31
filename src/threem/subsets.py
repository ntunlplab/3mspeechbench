"""Item lists of the paper's evaluation.

The release contains more items than the paper evaluated. ``--subset paper``
restricts inference and metrics to the evaluated items:

* ``global_mmlu``: 1,000 questions per language (500 culturally sensitive and 500
  culturally agnostic; the selection is per language);
* ``crosssum``: up to 300 articles per language;
* ``samsum``: 300 dialogues;
* ``cvqa``: every released item (no list needed).

All 12 languages are evaluated, including Traditional Chinese (``zht``) and Russian (``ru``).

The lists live in ``src/threem/resources/paper_subset.json``.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

_RESOURCE = Path(__file__).parent / "resources" / "paper_subset.json"


@lru_cache(maxsize=1)
def _load() -> dict:
    with _RESOURCE.open(encoding="utf-8") as handle:
        return json.load(handle)


# Splits the paper did not evaluate (none: every released language is evaluated).
NOT_IN_PAPER: frozenset[str] = frozenset()


def in_paper(lang: str) -> bool:
    """Whether the paper evaluated this split."""
    return lang not in NOT_IN_PAPER


def paper_ids(dataset: str, lang: str) -> Optional[frozenset[str]]:
    """Ids evaluated in the paper, or ``None`` when every released item was evaluated."""
    entry = _load().get(dataset)
    if entry is None:
        return None
    ids = entry.get(lang, entry.get("*"))
    return None if ids is None else frozenset(ids)
