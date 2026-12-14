#!/usr/bin/env bash
# Run from the shared checkout. Endpoints are OpenAI-compatible /v1 roots.
set -euo pipefail
cd "$(dirname "$0")/.."
endpoints=()
if [[ "${STREAM_C_B200:-0}" == 1 ]]; then
  # The eight loopback ports match the SSH command printed by stream_c_b200_spot.py.
  for gpu in {0..7}; do
    if (( gpu < 4 )); then flag=--base-url; else flag=--gemma-base-url; fi
    endpoints+=("$flag" "http://127.0.0.1:$((18800 + gpu))/v1")
  done
  : "${WORKERS:=1536}"
  : "${STREAM_C_PROCESSES:=4}"
else
  : "${NEMOTRON_URL:?Set NEMOTRON_URL for Nemotron 3.5 Super VL 120B NVFP4}"
  : "${GEMMA_URL:?Set GEMMA_URL for Gemma 4 31B FP4}"
  endpoints=(--base-url "$NEMOTRON_URL" --gemma-base-url "$GEMMA_URL")
fi
: "${GEMMA_MODEL:=nvidia/Gemma-4-31B-IT-NVFP4}"
case "${1:-}" in
  pilot) sizes=(--cohorts lung_q01,myeloma_q01,testis_q01 --seed 20261227 --patients-per-cohort "${PILOT_N:-40}" --shard-size 5) ;;
  production) sizes=(--cohort-sizes example_configs/stream_c_220k.json) ;;
  *) echo "Usage: $0 pilot|production" >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -m synthetic_data.cli rich-records generate \
  --output "${OUTPUT:-artifacts/rich_records/mixed_$1}" "${sizes[@]}" \
  --vary-documentation "${endpoints[@]}" \
  --model "${NEMOTRON_MODEL:-nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4}" \
  --gemma-model "$GEMMA_MODEL" --gemma-share "${GEMMA_SHARE:-0.5}" \
  --workers "${WORKERS:-48}" --processes "${STREAM_C_PROCESSES:-1}" \
  --max-tokens 3072 --narrative-length-scale 1.5 \
  --narrative-length-scale-type diagnostic_report=2.5 --narrative-length-scale-type social_work=2.25
