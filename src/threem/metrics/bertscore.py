"""BERTScore F1 with ``xlm-roberta-large`` (the paper's summarization performance metric).

Uses the ``bert-score`` package with its defaults for this backbone: no IDF
weighting, no baseline rescaling. The score of a language is the mean F1 over all
rows (summaries), times 100.
"""
from __future__ import annotations

from typing import Optional, Sequence

MODEL_TYPE = "xlm-roberta-large"


def bertscore_f1(candidates: Sequence[str], references: Sequence[str],
                 batch_size: int = 32, device: Optional[str] = None) -> list[float]:
    """Per-row BERTScore F1 (0-1)."""
    from bert_score import score

    _, _, f1 = score(list(candidates), list(references), model_type=MODEL_TYPE,
                     batch_size=batch_size, device=device, verbose=False)
    return [float(x) for x in f1.cpu().numpy()]
