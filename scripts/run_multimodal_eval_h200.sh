#!/usr/bin/env bash
#
# Full multimodal & tabular PFN evaluation suite:
#   - Evaluates a SparseTabularCausalPFN checkpoint zero-shot across explicit multimodal
#     feature presets (sent_256, struct_only, sent_256_lex_128, explicit_temp128,
#     explicit_full, multimodal_presence_2026-12-09), head-to-head against optional
#     Longitudinal Run 5 and one or more MultimodalTabularPFN checkpoints
#     (MULTIMODAL_RUN_DIR) across all four suites:
#       Suite 1: Real OCI Stage-2 extracted catalogs (S0/n1000/seed101 & seed102, raw unmasked)
#       Suite 2: Full-LLM realistic cohorts (artifacts/llm_eval_cohorts/, N_ctx = 800 & 200)
#       Suite 3: Complex out-of-family Full-LLM cohorts (epistatic_s8, nonparametric_s10,
#                composite_var_width, dense_50_50)
#       Suite 4: Complex tabular oracle stress cohorts (S7..S12b + 5 oncology contexts)
#
# Usage:
#   ./scripts/run_multimodal_eval_h200.sh
#   TABULAR_DIR=artifacts/SparseTabularCausalPFN_2026-12-09 MULTIMODAL_RUN_DIR=artifacts/MultimodalTabularPFN_2026-12-09 ./scripts/run_multimodal_eval_h200.sh
#   CUDA_VISIBLE_DEVICES=0 ./scripts/run_multimodal_eval_h200.sh --multimodal-run-dir artifacts/MultimodalTabularPFN_2026-12-09
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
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

TABULAR_DIR="${TABULAR_DIR:-${REPO_ROOT}/artifacts/SparseTabularCausalPFN_2026-12-09}"
BACKBONE_PATH="${BACKBONE_PATH:-${REPO_ROOT}/artifacts/tinyoncbert_6l_384d}"
RUN5_DIR="${RUN5_DIR:-${REPO_ROOT}/artifacts/archive/CausalStudyModel_2026-11-18}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/artifacts/eval_multimodal_suite}"
DEVICE="${DEVICE:-cuda}"

echo "=== Multimodal & Tabular PFN Evaluation Suite ==="
echo "Using PYTHON=${PYTHON}"
echo "Using TABULAR_DIR=${TABULAR_DIR}"
echo "Using BACKBONE_PATH=${BACKBONE_PATH}"
echo "Using RUN5_DIR=${RUN5_DIR}"
echo "Using OUTPUT_DIR=${OUTPUT_DIR}"
echo "Using DEVICE=${DEVICE}"

CMD=(
  "${PYTHON}" "${REPO_ROOT}/scripts/eval_multimodal_suite.py"
  --tabular-dir "${TABULAR_DIR}"
  --backbone-path "${BACKBONE_PATH}"
  --run5-dir "${RUN5_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --device "${DEVICE}"
)

if [[ -n "${MULTIMODAL_RUN_DIR:-}" ]]; then
  echo "Including MultimodalTabularPFN checkpoint: ${MULTIMODAL_RUN_DIR}"
  CMD+=(--multimodal-run-dir "${MULTIMODAL_RUN_DIR}")
fi

"${CMD[@]}" "$@"
