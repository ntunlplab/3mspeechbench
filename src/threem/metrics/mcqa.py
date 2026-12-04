"""Multiple-choice metrics: accuracy and the speaker-consistency score C^qa.

* **Accuracy** = correct answers / validly parsed answers, pooled over all rows
  (items x speakers) of a language. Replies without a parseable A-D answer are
  excluded from the denominator; :func:`accuracy` also reports the convention
  that counts them as wrong and the share of unparsed replies.
* **C^qa**: for item ``i`` with ``n_ik`` valid answers for option ``k`` and
  ``m_i = sum_k n_ik``,

      C^qa_i = sum_k n_ik (n_ik - 1) / (m_i (m_i - 1))

  the probability that two speakers drawn at random get the same answer. Items with
  fewer than two valid answers are undefined and left out. The reported score is
  ``100 x`` the mean over items.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable, Optional, Sequence

from ..config import CHOICE_LETTERS


def pairwise_agreement(counts: Sequence[int]) -> float:
    """C^qa_i from the per-option answer counts of one item; NaN if fewer than two valid answers."""
    m = sum(counts)
    if m < 2:
        return float("nan")
    return sum(n * (n - 1) for n in counts) / (m * (m - 1))


def _valid(prediction: Optional[str]) -> bool:
    return prediction in CHOICE_LETTERS


def accuracy(rows: Iterable[tuple[Optional[str], str]]) -> dict:
    """``rows``: ``(prediction, gold)`` pairs, one per item x speaker."""
    n = n_valid = n_correct = 0
    for prediction, gold in rows:
        n += 1
        if _valid(prediction):
            n_valid += 1
            n_correct += prediction == gold
    return {
        "n_rows": n,
        "n_valid": n_valid,
        "accuracy": 100.0 * n_correct / n_valid if n_valid else float("nan"),
        "accuracy_all": 100.0 * n_correct / n if n else float("nan"),
        "unparsed_rate": 100.0 * (1 - n_valid / n) if n else float("nan"),
    }


def consistency(rows: Iterable[tuple[str, Optional[str]]]) -> dict:
    """``rows``: ``(item id, prediction)`` pairs. Returns C^qa (x100) and the per-item values."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for item_id, prediction in rows:
        counts[item_id]  # an item whose answers are all unparsed still exists (undefined C^qa_i)
        if _valid(prediction):
            counts[item_id][prediction] += 1
    per_item = {item_id: pairwise_agreement([c[k] for k in CHOICE_LETTERS]) for item_id, c in counts.items()}
    defined = [value for value in per_item.values() if not math.isnan(value)]
    return {
        "per_item": per_item,
        "n_items": len(per_item),
        "n_items_defined": len(defined),
        "consistency": 100.0 * sum(defined) / len(defined) if defined else float("nan"),
    }
