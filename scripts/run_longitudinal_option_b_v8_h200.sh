#!/usr/bin/env bash
#
# Option B (v8): End-to-End Text + Numeric + Longitudinal Multimodal CausalPFN.
#
# Combines:
#   - Frozen TinyOncBERT SentKM-256 (categorical clinical prose)
#   - Channel A: Study-adaptive [MASK]-anchored NumKM-128 (tau=0.70, explicit continuous float32 + NaN)
#   - Context-only LexSVD-64 (rare exact drug/gene/demographic tokens)
#   - Channel B: Trainable 5-stream MultimodalTemporalEncoder adding HTR's zero-initialized
#     ChunkNumberSummary + note_num EventTransformer into CrossModalTimeline (32 learned cols)
#   - Warm-started SparseTabularCausalPFN head from Tabular v5 (s45000) + structured streams
#     warm-started from Option B v7 (or Run 5)
#
# Balanced 3-way mixture (grad_accum_steps=8):
#   - 50% (4/8 micro-steps): Pure-tabular Tabular v5 replay (restores Suite-4 sparse ATE calibration)
#   - 25% (2/8 micro-steps): TinyOncBERT-disjoint MMAI v23 v8 cache (end-to-end NumKM + LexSVD +
#     ChunkNumberSummary note stream + boosted continuous clinical numeric factors & deltas)
#   - 25% (2/8 micro-steps): nemotron_5000 5-stream longitudinal simulator (35% notes-only dropout)
#
# Strictly keeps mmai/v23 test split reserved (uses validation split for all monitoring & eval).
#
# Prerequisite (once on H200, ~8-10 min):
#   ./scripts/prepare_mmai_v23_cache_v8_h200.sh
#
# Usage:
#   ./scripts/run_longitudinal_option_b_v8_h200.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${HOME}/thisenv/bin/python" ]]; then
    PYTHON="${HOME}/thisenv/bin/python"
  elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  else
    PYTHON="$(command -v python3)"
  fi
fi

RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/artifacts}"
TABULAR_INIT_DIR="${TABULAR_INIT_DIR:-${RUN_ROOT}/tabular_causal_pfn_v5_h200}"
RUN_DIR="${RUN_DIR:-${RUN_ROOT}/longitudinal_option_b_v8}"
BACKBONE_PATH="${BACKBONE_PATH:-${RUN_ROOT}/tinyoncbert_6l_384d}"
if [[ -z "${STRUCTURED_INIT_DIR:-}" ]]; then
  if [[ -f "${RUN_ROOT}/longitudinal_option_b_v7/best_checkpoint.pt" ]]; then
    STRUCTURED_INIT_DIR="${RUN_ROOT}/longitudinal_option_b_v7"
  else
    STRUCTURED_INIT_DIR="${RUN_ROOT}/longitudinal_tinyoncbert_v5"
  fi
fi
PARAPHRASE_BANK="${PARAPHRASE_BANK:-${REPO_ROOT}/synthetic_data/designs/nemotron_5000_paraphrases.json.gz}"
V23_CACHE_DIR="${V23_CACHE_DIR:-${RUN_ROOT}/mmai_v23_option_b_v8_cache}"
DEVICE="${DEVICE:-cuda}"
STEPS="${STEPS:-1500}"
NUM_WORKERS="${NUM_WORKERS:-3}"

V23_ARGS=()
USE_V23=0
if [[ -f "${V23_CACHE_DIR}/manifest.json" ]] && [[ "${V23_PROB:-0.25}" != "0" ]] && [[ "${V23_PROB:-0.25}" != "0.0" ]]; then
  USE_V23=1
  V23_PROB="${V23_PROB:-0.25}"
  MULTIMODAL_PROB="${MULTIMODAL_PROB:-0.25}"
  V23_ARGS=(
    --v23-cache-dir "${V23_CACHE_DIR}"
    --v23-prob "${V23_PROB}"
    --v23-train-split "${V23_TRAIN_SPLIT:-train_unseen}"
    --v23-eval-split "${V23_EVAL_SPLIT:-validation}"
    --v23-eval-studies "${V23_EVAL_STUDIES:-32}"
    --v23-eval-context "${V23_EVAL_CONTEXT:-800}"
    --v23-min-context "${V23_MIN_CONTEXT:-120}"
    --v23-max-context "${V23_MAX_CONTEXT:-4000}"
    --v23-query-size "${V23_QUERY_SIZE:-128}"
    --v23-notes-only-prob "${V23_NOTES_ONLY_PROB:-0.50}"
    --v23-within-cancer-prob "${V23_WITHIN_CANCER_PROB:-0.65}"
    --v23-numeric-factor-boost "${V23_NUMERIC_FACTOR_BOOST:-0.50}"
  )
else
  echo "WARNING: ${V23_CACHE_DIR}/manifest.json not found! Run ./scripts/prepare_mmai_v23_cache_v8_h200.sh first for full v8 training." >&2
  V23_PROB="0.0"
  MULTIMODAL_PROB="${MULTIMODAL_PROB:-0.50}"
fi

echo "=== Option B v8 (sent_256_num_128_lex_64 + 5-stream ChunkNumberSummary temporal = 32 learned cols) ==="
echo "Using PYTHON=${PYTHON}"
echo "Using RUN_DIR=${RUN_DIR}"
echo "Using TABULAR_INIT_DIR=${TABULAR_INIT_DIR}"
echo "Using BACKBONE_PATH=${BACKBONE_PATH}"
echo "Using STRUCTURED_INIT_DIR=${STRUCTURED_INIT_DIR}"
echo "Using USE_V23=${USE_V23} V23_CACHE_DIR=${V23_CACHE_DIR} V23_PROB=${V23_PROB} MULTIMODAL_PROB=${MULTIMODAL_PROB}"
echo "Using STEPS=${STEPS} NUM_WORKERS=${NUM_WORKERS} DEVICE=${DEVICE}"

"${PYTHON}" -m oci.longitudinal.option_b train \
  --run-dir "${RUN_DIR}" \
  --tabular-init-dir "${TABULAR_INIT_DIR}" \
  --backbone-path "${BACKBONE_PATH}" \
  --structured-init-dir "${STRUCTURED_INIT_DIR}" \
  --paraphrase-bank "${PARAPHRASE_BANK}" \
  --feature-preset "${FEATURE_PRESET:-sent_256_num_128_lex_64}" \
  --num-km-tau "${NUM_KM_TAU:-0.70}" \
  --enable-note-numeric-stream \
  --note-numeric-queries "${NOTE_NUMERIC_QUERIES:-8}" \
  --learned-temporal-dim "${LEARNED_TEMPORAL_DIM:-32}" \
  --event-width 128 \
  --event-layers 2 \
  --event-heads 4 \
  --temporal-chunk-size 1024 \
  --steps "${STEPS}" \
  --grad-accum-steps 8 \
  --multimodal-prob "${MULTIMODAL_PROB}" \
  --multimodal-notes-only-prob "${MULTIMODAL_NOTES_ONLY_PROB:-0.35}" \
  --min-context-size 100 \
  --context-size 5000 \
  --query-size 64 \
  --tabular-min-context 80 \
  --tabular-max-context 4000 \
  --tabular-query-size 128 \
  --tabular-min-features 20 \
  --tabular-max-features 2500 \
  --temporal-lr "${TEMPORAL_LR:-2e-4}" \
  --tabular-lr "${TABULAR_LR:-2e-5}" \
  --weight-decay 1e-2 \
  --tabular-weight-decay 1e-4 \
  --anchor-weight "${ANCHOR_WEIGHT:-2e-4}" \
  --warmup-steps 40 \
  --save-every 100 \
  --eval-every 100 \
  --eval-studies 32 \
  --eval-context-size 5000 \
  --eval-query-size 64 \
  --tabular-eval-studies 32 \
  --tabular-eval-context 800 \
  --tabular-eval-features 500 \
  --seed 42 \
  --precision auto \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  "${V23_ARGS[@]}"

echo "=== Running 1,000-study held-out paraphrased evaluation ==="
"${PYTHON}" -m oci.longitudinal.option_b evaluate \
  --run-dir "${RUN_DIR}" \
  --backbone-path "${BACKBONE_PATH}" \
  --studies 1000 \
  --context-size 5000 \
  --query-size 64 \
  --seed 42 \
  --precision auto \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" \
  --output "${RUN_DIR}/eval_n5000_1000studies.json"

if [[ -f "${V23_CACHE_DIR}/manifest.json" ]]; then
  V23_FINAL_EVAL_SPLIT="${V23_FINAL_EVAL_SPLIT:-validation}"
  echo "=== Running held-out MMAI v23 ${V23_FINAL_EVAL_SPLIT}-split evaluation (Tabular init vs Option B v8) ==="
  "${PYTHON}" -m oci.longitudinal.mmai_v23 evaluate \
    --cache-dir "${V23_CACHE_DIR}" \
    --split "${V23_FINAL_EVAL_SPLIT}" \
    --tabular-run-dir "${TABULAR_INIT_DIR}" \
    --option-b-run-dir "${RUN_DIR}" \
    --backbone-path "${BACKBONE_PATH}" \
    --studies 64 \
    --context-size 800 \
    --query-size 128 \
    --sent-km-k 256 \
    --num-km-tau "${NUM_KM_TAU:-0.70}" \
    --numeric-factor-boost "${V23_NUMERIC_FACTOR_BOOST:-0.50}" \
    --device "${DEVICE}" \
    --output "${RUN_DIR}/eval_v23_${V23_FINAL_EVAL_SPLIT}.json"
fi

echo "=== Running full Option A vs Option B v8 vs Run 5 benchmark suite ==="
"${PYTHON}" "${REPO_ROOT}/scripts/eval_multimodal_suite.py" \
  --tabular-dir "${TABULAR_INIT_DIR}" \
  --backbone-path "${BACKBONE_PATH}" \
  --run5-dir "${RUN_ROOT}/longitudinal_tinyoncbert_v5" \
  --option-b-run-dir "${RUN_DIR}" \
  --output-dir "${RUN_DIR}/eval_full_suite" \
  --device "${DEVICE}"
