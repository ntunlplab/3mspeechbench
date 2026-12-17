"""Shared plumbing of the two inference drivers: arguments, resumable JSONL output, the row loop."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Optional

from .. import config, data
from ..models import get_model, model_names
from ..subsets import in_paper, paper_ids


def build_parser(description: str, datasets: tuple[str, ...]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", required=True, choices=datasets)
    parser.add_argument("--lang", required=True,
                        help="ISO language code of the split (en, zhs, zht, ko, ja, hi, pt, es, de, fr, it, ru), "
                             "or 'all' for every language of the dataset")
    parser.add_argument("--model", required=True,
                        help=f"registered model name: {', '.join(model_names())}")
    parser.add_argument("--output-dir", default="outputs",
                        help="records go to <output-dir>/<dataset>/<model>/<lang>.jsonl (default: outputs)")
    parser.add_argument("--subset", choices=("all", "paper"), default="all",
                        help="'paper' keeps only the items evaluated in the paper (default: all released items)")
    parser.add_argument("--speakers", default=None,
                        help="comma-separated speaker ids to keep, e.g. en_05,en_29 (default: all)")
    parser.add_argument("--limit", type=int, default=None,
                        help="stop after this many new records per language (smoke tests)")
    parser.add_argument("--base-url", default=None,
                        help="endpoint for server-backed models (overrides THREEM_BASE_URL)")
    return parser


def output_path(output_dir: str, dataset: str, model: str, lang: str) -> Path:
    return Path(output_dir) / dataset / model / f"{lang}.jsonl"


def record_key(record: dict) -> tuple[str, str]:
    return str(record["id"]), str(record["realisation"])


def load_done(path: Path) -> set[tuple[str, str]]:
    """Keys already written; a half-written last line from an interrupted run is ignored."""
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                done.add(record_key(json.loads(line)))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def languages_of(dataset: str, lang: str) -> list[str]:
    if lang == "all":
        return list(config.DATASET_LANGUAGES[dataset])
    return [lang]


def run(args: argparse.Namespace,
        make_record: Callable[[dict, str, str, Optional[bytes]], dict],
        prompt_of: Callable[[str, dict], str]) -> int:
    """Loop over rows, call the model, append one JSON line per row.

    ``prompt_of(lang, row)`` builds the text instruction; ``make_record(row,
    response, finish_reason, image)`` adds the task-specific fields.
    """
    dataset = args.dataset
    model_kwargs = {"base_url": args.base_url} if args.base_url else {}
    model = get_model(args.model, **model_kwargs)
    if dataset == "cvqa" and not model.supports_image:
        print(f"{args.model} has no image input and is not evaluated on cvqa", file=sys.stderr)
        return 2
    model.max_new_tokens = config.MAX_NEW_TOKENS[dataset]
    keep_speakers = {s.strip() for s in args.speakers.split(",")} if args.speakers else None

    for lang in languages_of(dataset, args.lang):
        if args.subset == "paper" and not in_paper(lang):
            print(f"[skip] {dataset} {lang}: not part of the paper's evaluation (use --subset all)", file=sys.stderr)
            continue
        path = output_path(args.output_dir, dataset, args.model, lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        done = load_done(path)
        keep_ids = paper_ids(dataset, lang) if args.subset == "paper" else None
        written = 0
        with path.open("a", encoding="utf-8") as handle:
            for row in data.iter_rows(dataset, lang):
                item_id, realisation = str(row["id"]), data.realisation_of(dataset, row)
                if (item_id, realisation) in done:
                    continue
                if keep_ids is not None and item_id not in keep_ids:
                    continue
                if keep_speakers is not None and not _speakers_of(dataset, row) <= keep_speakers:
                    continue
                clip = data.audio_of(row)
                image = data.image_bytes_of(row) if dataset == "cvqa" else None
                model.chunk_seconds = data.chunk_seconds_for(dataset, clip, model.needs_chunking)
                model.last_finish_reason = None
                response = model.generate(clip, prompt_of(lang, row).strip(), image=image)
                record = {"dataset": dataset, "model": args.model, "language": lang,
                          "id": item_id, "realisation": realisation}
                record.update(make_record(row, response, model.last_finish_reason, image))
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                written += 1
                if args.limit is not None and written >= args.limit:
                    break
        print(f"[{dataset}/{args.model}/{lang}] wrote {written} new records "
              f"({len(done)} already present) -> {path}")
    return 0


def _speakers_of(dataset: str, row: dict) -> set[str]:
    if dataset == "samsum":
        return {str(row["speaker_f"]), str(row["speaker_m"])}
    return {str(row["speaker_id"])}
