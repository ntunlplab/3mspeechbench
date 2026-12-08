"""Score the inference records of one model on one dataset.

    python -m threem.metrics --dataset global_mmlu --model voxtral-mini
    python -m threem.metrics --dataset crosssum --model voxtral-mini --metrics bertscore,rouge,csum

Reads ``outputs/<dataset>/<model>/<lang>.jsonl`` and prints one row per language
plus the macro average over languages (the "average" rows of docs/leaderboard.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Optional

from .. import config, parsing
from ..models import display_name
from ..subsets import in_paper, paper_ids
from . import mcqa, rouge as rouge_mod

MCQA_METRICS = ("accuracy", "consistency")
SUMMARIZATION_METRICS = ("bertscore", "rouge", "csum")


def read_records(path: Path, keep_ids: Optional[frozenset]) -> list[dict]:
    """Records of one language; the last record wins if a row was written twice."""
    records: dict[tuple[str, str], dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if keep_ids is not None and str(record["id"]) not in keep_ids:
                continue
            records[(str(record["id"]), str(record["realisation"]))] = record
    return list(records.values())


def predict(record: dict, parser: str) -> Optional[str]:
    if parser == "v1":
        return parsing.parse_mcqa_answer_v1(record.get("response"))[0]
    return parsing.parse_mcqa_response(
        record.get("response"), record.get("finish_reason"),
        parsing.options_dict(record.get("choices")), parsing.options_dict(record.get("choices_en")))[0]


def score_mcqa(records: list[dict], parser: str) -> dict:
    predictions = [predict(r, parser) for r in records]
    acc = mcqa.accuracy((p, r["answer"]) for p, r in zip(predictions, records))
    cons = mcqa.consistency((str(r["id"]), p) for p, r in zip(predictions, records))
    return {"n_items": cons["n_items"], "n_rows": acc["n_rows"], "accuracy": acc["accuracy"],
            "consistency": cons["consistency"], "accuracy_all": acc["accuracy_all"],
            "unparsed_rate": acc["unparsed_rate"]}


def is_empty_reply(text) -> bool:
    """True for a missing reply or the placeholder some back-ends store for one."""
    return text is None or str(text).strip() in ("", parsing.NO_TEXT_OUTPUT)


def score_summarization(records: list[dict], dataset: str, lang: str, metrics: list[str],
                        cache_dir: Path, device: Optional[str],
                        extract_temperatures: tuple[float, ...] = (0.0, 0.0, 0.0, 0.1)) -> dict:
    """Corpus scores of one language.

    Empty replies follow the reference implementation: BERTScore keeps the row with
    a score of 0 (what ``bert-score`` assigns to an empty candidate) and ROUGE leaves
    the row out. No reply of the paper's nine models was empty on either dataset.
    """
    out: dict = {"n_items": len({str(r["id"]) for r in records}), "n_rows": len(records)}
    empty = [is_empty_reply(r.get("summary")) for r in records]
    out["n_empty"] = sum(empty)
    kept = [r for r, is_empty in zip(records, empty) if not is_empty]
    candidates = [str(r["summary"]) for r in kept]
    references = [str(r["reference"]) for r in kept]
    if "bertscore" in metrics:
        scores = []
        if kept:
            from .bertscore import bertscore_f1
            scores = bertscore_f1(candidates, references, device=device)
        out["bertscore"] = 100.0 * sum(scores) / len(records)
    if "rouge" in metrics:
        rows = [rouge_mod.rouge(c, r) for c, r in zip(candidates, references)]
        for key in ("rouge1", "rouge2", "rougeL"):
            out[key] = 100.0 * sum(row[key] for row in rows) / len(rows) if rows else float("nan")
    if "csum" in metrics:
        from . import csum
        result = csum.compute([{**r, "summary": "" if is_empty else r["summary"]}
                               for r, is_empty in zip(records, empty)],
                              dataset, lang, cache_dir, extract_temperatures=extract_temperatures)
        out["consistency"] = result["csum"]
        out["csum_items_scored"] = result["n_items"]
        out["csum_items_skipped"] = result["n_items_skipped"]
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, choices=config.DATASETS)
    parser.add_argument("--model", required=True, help="model name used at inference (directory under outputs/)")
    parser.add_argument("--lang", default="all", help="language code, comma-separated codes, or 'all' (default)")
    parser.add_argument("--output-dir", default="outputs", help="where inference wrote its records (default: outputs)")
    parser.add_argument("--metrics", default=None,
                        help="comma-separated; multiple choice: accuracy,consistency (both always computed); "
                             "summarization: bertscore,rouge,csum (default: bertscore,rouge; csum needs an "
                             "extractor endpoint, see docs/metrics.md)")
    parser.add_argument("--subset", choices=("all", "paper"), default="all",
                        help="'paper' scores only the items evaluated in the paper")
    parser.add_argument("--parser", choices=("auto", "v3", "v1"), default="auto",
                        help="answer parser; auto = v3 for global_mmlu and v1 for cvqa, as in the paper")
    parser.add_argument("--csum-extract-temperatures", default="0,0,0,0.1",
                        help="temperatures of the successive C^sum extraction passes over the summaries still "
                             "without a valid extraction (default: 0,0,0,0.1, the schedule of the paper's run)")
    parser.add_argument("--device", default=None, help="device for BERTScore (default: cuda if available)")
    parser.add_argument("--csv", default=None,
                        help="also append rows in the docs/leaderboard.csv format (model,dataset,language,metric,value)")
    args = parser.parse_args(argv)

    dataset = args.dataset
    is_mcqa = dataset in config.MCQA_DATASETS
    if is_mcqa:
        answer_parser = args.parser if args.parser != "auto" else ("v1" if dataset == "cvqa" else "v3")
        metrics = list(MCQA_METRICS)
    else:
        metrics = [m.strip() for m in (args.metrics or "bertscore,rouge").split(",") if m.strip()]
        unknown = set(metrics) - set(SUMMARIZATION_METRICS)
        if unknown:
            parser.error(f"unknown summarization metrics: {sorted(unknown)}")
    try:
        extract_temperatures = tuple(float(t) for t in args.csum_extract_temperatures.split(",") if t.strip())
    except ValueError:
        parser.error("--csum-extract-temperatures takes comma-separated numbers")
    languages = (list(config.DATASET_LANGUAGES[dataset]) if args.lang == "all"
                 else [code.strip() for code in args.lang.split(",")])

    results: dict[str, dict] = {}
    for lang in languages:
        if args.subset == "paper" and not in_paper(lang):
            print(f"[skip] {dataset} {lang}: not part of the paper's evaluation (use --subset all)", file=sys.stderr)
            continue
        path = Path(args.output_dir) / dataset / args.model / f"{lang}.jsonl"
        if not path.exists():
            print(f"[skip] {path} not found", file=sys.stderr)
            continue
        records = read_records(path, paper_ids(dataset, lang) if args.subset == "paper" else None)
        if not records:
            print(f"[skip] {path} has no records in the selected subset", file=sys.stderr)
            continue
        if is_mcqa:
            results[lang] = score_mcqa(records, answer_parser)
        else:
            cache_dir = Path(args.output_dir) / "_csum" / dataset / args.model / lang
            results[lang] = score_summarization(records, dataset, lang, metrics, cache_dir, args.device,
                                                extract_temperatures)
    if not results:
        print("no records found; run inference first", file=sys.stderr)
        return 1

    columns = [c for c in ("n_items", "n_rows", "accuracy", "bertscore", "consistency", "rouge1", "rouge2",
                           "rougeL", "accuracy_all", "unparsed_rate", "n_empty", "csum_items_scored", "csum_items_skipped")
               if any(c in r for r in results.values())]
    averaged = [c for c in columns if not c.startswith("n_") and not c.startswith("csum_items")]
    if args.lang == "all":
        results["average"] = {c: _mean([r[c] for lang, r in results.items() if c in r]) for c in averaged}

    print(f"dataset={dataset}  model={args.model}  subset={args.subset}"
          + (f"  parser={answer_parser}" if is_mcqa else ""))
    print("  ".join(f"{h:>12}" for h in ["language"] + columns))
    for lang, row in results.items():
        print("  ".join([f"{lang:>12}"] + [_format(row.get(c)) for c in columns]))

    if args.csv:
        public = ("accuracy", "consistency", "bertscore", "rouge1", "rouge2", "rougeL")
        new_file = not Path(args.csv).exists()
        with open(args.csv, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(["model", "dataset", "language", "metric", "value"])
            for lang, row in results.items():
                for metric in public:
                    if metric in row and not math.isnan(row[metric]):
                        writer.writerow([display_name(args.model), dataset, lang, metric, round(row[metric], 2)])
    return 0


def _mean(values: list[float]) -> float:
    kept = [v for v in values if v is not None and not math.isnan(v)]
    return sum(kept) / len(kept) if kept else float("nan")


def _format(value) -> str:
    if value is None:
        return f"{'':>12}"
    if isinstance(value, int):
        return f"{value:>12d}"
    return f"{value:>12.2f}"


if __name__ == "__main__":
    sys.exit(main())
