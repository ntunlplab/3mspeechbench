#!/usr/bin/env bash
# Recompute the paper's main table from inference records and write it in the
# docs/leaderboard.csv format.
#
#   scripts/reproduce_tables.sh [model ...]        # default: the nine models of the paper
#
# Step 1 (inference) is skipped for records that already exist, so the script can be
# re-run. Set SKIP_INFERENCE=1 to only score existing records under $OUTPUT_DIR.
# C^sum needs an OpenAI-compatible extractor endpoint (docs/metrics.md); without
# THREEM_EXTRACTOR_BASE_URL only BERTScore and ROUGE are computed for summarization.
set -euo pipefail
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
RESULT_CSV="${RESULT_CSV:-$OUTPUT_DIR/leaderboard_reproduced.csv}"
MODELS=("$@")
if [[ ${#MODELS[@]} -eq 0 ]]; then
  MODELS=(qwen3-omni voxtral-small voxtral-mini gemma-4-e4b gemma-4-e2b gemma-3n-e4b gemma-3n-e2b kimi-audio phi-4-mm)
fi
SUMM_METRICS="bertscore,rouge"
if [[ -n "${THREEM_EXTRACTOR_BASE_URL:-}" ]]; then SUMM_METRICS="bertscore,rouge,csum"; fi
NO_IMAGE=" voxtral-small voxtral-mini kimi-audio "

mkdir -p "$OUTPUT_DIR"
rm -f "$RESULT_CSV"
for model in "${MODELS[@]}"; do
  for dataset in global_mmlu cvqa crosssum samsum; do
    if [[ "$dataset" == "cvqa" && "$NO_IMAGE" == *" $model "* ]]; then continue; fi
    if [[ "$dataset" == "global_mmlu" || "$dataset" == "cvqa" ]]; then module=threem.infer.mcqa; metrics=()
    else module=threem.infer.summarization; metrics=(--metrics "$SUMM_METRICS"); fi
    if [[ -z "${SKIP_INFERENCE:-}" ]]; then
      "$PYTHON" -m "$module" --dataset "$dataset" --lang all --model "$model" --subset paper --output-dir "$OUTPUT_DIR"
    fi
    "$PYTHON" -m threem.metrics --dataset "$dataset" --model "$model" --subset paper \
      --output-dir "$OUTPUT_DIR" --csv "$RESULT_CSV" ${metrics[@]+"${metrics[@]}"}
  done
done
echo "wrote $RESULT_CSV (compare with docs/leaderboard.csv)"
