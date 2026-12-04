#!/usr/bin/env bash
# Run spoken summarization for one model on every language of a dataset, then score it.
#   scripts/run_summarization.sh <model> <crosssum|samsum> [extra arguments for threem.infer.summarization]
# METRICS selects the scores (default: bertscore,rouge). Add csum once an extractor
# endpoint is configured (THREEM_EXTRACTOR_BASE_URL / THREEM_EXTRACTOR_MODEL, see docs/metrics.md).
set -euo pipefail
MODEL="${1:?usage: run_summarization.sh <model> <crosssum|samsum> [inference args]}"
DATASET="${2:?usage: run_summarization.sh <model> <crosssum|samsum> [inference args]}"
shift 2
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
METRICS="${METRICS:-bertscore,rouge}"

"$PYTHON" -m threem.infer.summarization --dataset "$DATASET" --lang all --model "$MODEL" --output-dir "$OUTPUT_DIR" "$@"
"$PYTHON" -m threem.metrics --dataset "$DATASET" --model "$MODEL" --output-dir "$OUTPUT_DIR" --metrics "$METRICS"
