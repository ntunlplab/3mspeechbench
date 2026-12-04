"""Metrics of the paper: accuracy, C^qa, BERTScore F1, ROUGE and C^sum.

    python -m threem.metrics --dataset global_mmlu --model voxtral-mini

See ``docs/metrics.md`` for the definitions.
"""
from .mcqa import accuracy, consistency, pairwise_agreement  # noqa: F401
