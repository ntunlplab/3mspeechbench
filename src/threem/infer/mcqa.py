"""Spoken multiple-choice QA inference (``global_mmlu``, ``cvqa``).

    python -m threem.infer.mcqa --dataset global_mmlu --lang en --model voxtral-mini

One JSON line per row (item x speaker) is appended to
``outputs/<dataset>/<model>/<lang>.jsonl``; rows already present are skipped, so an
interrupted run can simply be started again.
"""
from __future__ import annotations

import sys
from typing import Optional

from .. import config, data, parsing, prompts
from . import common


def main(argv: Optional[list[str]] = None) -> int:
    args = common.build_parser(__doc__.split("\n")[0], config.MCQA_DATASETS).parse_args(argv)
    english: dict[str, list[str]] = {}
    if args.dataset == "global_mmlu" and args.lang != "en":
        english = data.english_choices("global_mmlu")

    def make_record(row: dict, response: str, finish_reason: Optional[str], image) -> dict:
        choices = list(row["choices"])
        record = {
            "speaker_id": row["speaker_id"],
            "answer": row["answer"],
            "choices": choices,
            "response": response,
            "finish_reason": finish_reason,
        }
        if row.get("language") != "en" and str(row["id"]) in english:
            record["choices_en"] = english[str(row["id"])]
        prediction, method = parsing.parse_mcqa_response(
            response, finish_reason,
            parsing.options_dict(choices), parsing.options_dict(record.get("choices_en")))
        record["prediction"], record["parse_method"] = prediction, method
        return record

    return common.run(args, make_record, lambda lang, row: prompts.mcqa_prompt())


if __name__ == "__main__":
    sys.exit(main())
