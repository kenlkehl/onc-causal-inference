#!/usr/bin/env bash
#
# Pre-registered Stage-3 retrain coadapt_fixed (Part A4 of
# docs/design_notes/pfn_sealed_preregistration.md; preset in oci/longitudinal/option_b_presets.py):
# the two-phase selective co-adaptation of scripts/train_multimodal_pfn_h200.sh (seed 42, 1,500
# steps) with
#
#   - the head starting from the final checkpoint of v5_fixed
#     (artifacts/tabular_causal_pfn_v5_fixed_h200/checkpoint.pt), whose configuration switches on
#     the exact leave-one-out ridge residuals and the X^2 mask in the hybrid head as well;
#   - the Stream-A unmeasured confounder entering treatment and outcome with independent signs;
#   - checkpoint selection on an equal-weight composite of the Nemotron held-out selection
#     designs, Stream-A selection episodes, and 16 heldout_bench validation cohorts per generator
#     (artifacts/heldout_v1/validation must exist).
#
# The model to evaluate is RUN_DIR/best_checkpoint.pt. There is no post-training evaluation here:
# evaluation goes through the validation tier and the sealed harness (python -m oci.evaluation.sealed).
#
# Rerunning the same command resumes from RUN_DIR/checkpoint.pt. The preset and the training
# settings are recorded in RUN_DIR/train_args.json, and resume refuses different ones.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 ./scripts/train_coadapt_fixed_h200.sh
#
# Environment:
#   PYTHON        interpreter with torch and an editable oci (default: $OCI_PYTHON, ~/thisenv, python3)
#   RUN_DIR       default artifacts/multimodal_causal_pfn_coadapt_fixed
#   PRESET        default coadapt_fixed (coadapt_s1200_legacy reproduces the original co-adapt run)
#   NUM_WORKERS   episode-sampling workers (default 3)
#   DEVICE        default cuda
#   ALLOW_DIRTY=1 train even when the training code or this script has uncommitted changes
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
  if [[ -n "${OCI_PYTHON:-}" ]]; then
    PYTHON="${OCI_PYTHON}"
  elif [[ -x "${HOME}/thisenv/bin/python" ]]; then
    PYTHON="${HOME}/thisenv/bin/python"
  else
    PYTHON="$(command -v python3)"
  fi
fi

PRESET="${PRESET:-coadapt_fixed}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/artifacts/multimodal_causal_pfn_coadapt_fixed}"
NUM_WORKERS="${NUM_WORKERS:-3}"
DEVICE="${DEVICE:-cuda}"

CODE_PATHS=(oci/longitudinal oci/tabular_pfn oci/evaluation/sealed_fm_methods.py oci/evaluation/heldout_data.py
            oci/evaluation/cate_metrics.py oci/evaluation/tiers.py benchmarks/pfn_tiers.json
            scripts/train_coadapt_fixed_h200.sh)
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
  DIRTY="$(git -C "${REPO_ROOT}" status --porcelain -- "${CODE_PATHS[@]}")"
  if [[ -n "${DIRTY}" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Uncommitted changes in the training code (commit them, or set ALLOW_DIRTY=1):" >&2
    echo "${DIRTY}" >&2
    exit 1
  fi
  echo "Commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)"
else
  echo "WARNING: git not available; the commit is not recorded." >&2
fi

"${PYTHON}" -c "import torch, oci.longitudinal.option_b_presets as p; assert torch.cuda.is_available() or '${DEVICE}' != 'cuda', 'CUDA not available'; print('oci from', p.__file__)"

mkdir -p "${RUN_DIR}"
echo "=== Stage-3 preset ${PRESET} ==="
echo "PYTHON=${PYTHON}"
echo "RUN_DIR=${RUN_DIR} NUM_WORKERS=${NUM_WORKERS} DEVICE=${DEVICE}"

"${PYTHON}" -m oci.longitudinal.option_b train \
  --run-dir "${RUN_DIR}" \
  --preset "${PRESET}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" 2>&1 | tee -a "${RUN_DIR}/train.log"

"${PYTHON}" - "${RUN_DIR}" <<'EOF'
import hashlib, sys, torch
from pathlib import Path

path = Path(sys.argv[1]) / "best_checkpoint.pt"
step = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"]
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"Selected checkpoint: {path} step {step} sha256 {digest}")
EOF
