"""Spoken summarization inference (``crosssum``, ``samsum``).

    python -m threem.infer.summarization --dataset crosssum --lang en --model voxtral-mini

One JSON line per row (article x speaker, or dialogue x voice pair) is appended to
``outputs/<dataset>/<model>/<lang>.jsonl``; rows already present are skipped.
"""
from __future__ import annotations

import sys
from typing import Optional

from .. import config, prompts
from . import common


def main(argv: Optional[list[str]] = None) -> int:
    args = common.build_parser(__doc__.split("\n")[0], config.SUMMARIZATION_DATASETS).parse_args(argv)
    dataset = args.dataset

    def make_record(row: dict, response: str, finish_reason: Optional[str], image) -> dict:
        record = {"summary": response, "reference": row["summary"], "finish_reason": finish_reason}
        if dataset == "samsum":
            record.update({"speaker_f": row["speaker_f"], "speaker_m": row["speaker_m"],
                           "mix_id": int(row["mix_id"])})
        else:
            record["speaker_id"] = row["speaker_id"]
        return record

    return common.run(args, make_record, lambda lang, row: prompts.summarization_prompt(dataset, lang, row))


if __name__ == "__main__":
    sys.exit(main())
