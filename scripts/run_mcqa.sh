#!/usr/bin/env bash
# Run spoken multiple-choice QA for one model on every language of a dataset, then score it.
#   scripts/run_mcqa.sh <model> <global_mmlu|cvqa> [extra arguments for threem.infer.mcqa]
# Example: scripts/run_mcqa.sh voxtral-mini global_mmlu --subset paper
set -euo pipefail
MODEL="${1:?usage: run_mcqa.sh <model> <global_mmlu|cvqa> [inference args]}"
DATASET="${2:?usage: run_mcqa.sh <model> <global_mmlu|cvqa> [inference args]}"
shift 2
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

"$PYTHON" -m threem.infer.mcqa --dataset "$DATASET" --lang all --model "$MODEL" --output-dir "$OUTPUT_DIR" "$@"
"$PYTHON" -m threem.metrics --dataset "$DATASET" --model "$MODEL" --output-dir "$OUTPUT_DIR"
