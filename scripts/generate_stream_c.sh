#!/usr/bin/env bash
# Run from the shared checkout. Endpoints are OpenAI-compatible /v1 roots.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NEMOTRON_URL:?Set NEMOTRON_URL for Nemotron 3.5 Super VL 120B NVFP4}"
: "${GEMMA_URL:?Set GEMMA_URL for Gemma 4 31B FP4}"
: "${GEMMA_MODEL:=nvidia/Gemma-4-31B-IT-NVFP4}"
case "${1:-}" in
  pilot) sizes=(--cohorts lung_q01,myeloma_q01,testis_q01 --seed 20261227 --patients-per-cohort "${PILOT_N:-40}" --shard-size 5) ;;
  production) sizes=(--cohort-sizes example_configs/stream_c_220k.json) ;;
  *) echo "Usage: $0 pilot|production" >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -m synthetic_data.cli rich-records generate \
  --output "${OUTPUT:-artifacts/rich_records/mixed_$1}" "${sizes[@]}" \
  --vary-documentation --base-url "$NEMOTRON_URL" \
  --model "${NEMOTRON_MODEL:-nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4}" \
  --gemma-base-url "$GEMMA_URL" --gemma-model "$GEMMA_MODEL" --gemma-share "${GEMMA_SHARE:-0.5}" \
  --workers "${WORKERS:-48}" --narrative-length-scale 1.5 \
  --narrative-length-scale-type diagnostic_report=2.5 --narrative-length-scale-type social_work=2.25
