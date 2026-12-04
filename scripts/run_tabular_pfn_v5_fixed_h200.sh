#!/usr/bin/env bash
#
# Pre-registered retrain of SparseTabularCausalPFN: the v5 recipe and seed with the numerical
# fixes switched on (preset v5_fixed; docs/design_notes/pfn_sealed_preregistration.md):
#
#   - exact leave-one-out ridge residuals (dual form when columns >= rows, fp64 hat diagonal
#     otherwise, no clamp), with penalties whose largest leverage exceeds 0.98 masked out of
#     the LOO-CV softmax;
#   - the squared (X^2) channel zeroed on columns with at most two distinct context values.
#
# Everything else (prior, architecture, optimizer, 45,000 steps, seed 42) equals
# scripts/run_tabular_pfn_v5_h200.sh. The model to evaluate is the last checkpoint
# (RUN_DIR/checkpoint.pt at step 45,000); best_checkpoint.pt is a training monitor only.
# There is no post-training evaluation here: evaluation goes through the validation tier and
# the sealed harness (python -m oci.evaluation.sealed).
#
# Rerunning the same command resumes from RUN_DIR/checkpoint.pt. The preset and the training
# settings are recorded in RUN_DIR/train_args.json, and resume refuses different ones.
#
# Usage:
#   PYTHON=/path/to/python ./scripts/run_tabular_pfn_v5_fixed_h200.sh
#   CUDA_VISIBLE_DEVICES=0 NUM_WORKERS=12 ./scripts/run_tabular_pfn_v5_fixed_h200.sh
#
# Environment:
#   PYTHON        interpreter with torch and an editable oci (default: $OCI_PYTHON, ~/thisenv, python3)
#   RUN_DIR       default artifacts/tabular_causal_pfn_v5_fixed_h200
#   PRESET        default v5_fixed (v5_s45k_legacy reproduces the original v5 run)
#   NUM_WORKERS   prior-sampling worker processes (default 12)
#   DEVICE        default cuda
#   ALLOW_DIRTY=1 train even when oci/tabular_pfn or this script has uncommitted changes
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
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

PRESET="${PRESET:-v5_fixed}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/artifacts/tabular_causal_pfn_v5_fixed_h200}"
NUM_WORKERS="${NUM_WORKERS:-12}"
DEVICE="${DEVICE:-cuda}"

if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
  DIRTY="$(git -C "${REPO_ROOT}" status --porcelain -- oci/tabular_pfn scripts/run_tabular_pfn_v5_fixed_h200.sh)"
  if [[ -n "${DIRTY}" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Uncommitted changes in the training code (commit them, or set ALLOW_DIRTY=1):" >&2
    echo "${DIRTY}" >&2
    exit 1
  fi
  echo "Commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)"
else
  echo "WARNING: git not available; the commit is not recorded." >&2
fi

"${PYTHON}" -c "import torch, oci.tabular_pfn.presets as p; assert torch.cuda.is_available() or '${DEVICE}' != 'cuda', 'CUDA not available'; print('oci from', p.__file__)"

mkdir -p "${RUN_DIR}"
MODE="train"
if [[ -f "${RUN_DIR}/checkpoint.pt" ]]; then
  MODE="resume"
fi

echo "=== SparseTabularCausalPFN preset ${PRESET}: ${MODE} ==="
echo "PYTHON=${PYTHON}"
echo "RUN_DIR=${RUN_DIR} NUM_WORKERS=${NUM_WORKERS} DEVICE=${DEVICE}"

"${PYTHON}" -m oci.tabular_pfn.cli "${MODE}" \
  --run-dir "${RUN_DIR}" \
  --preset "${PRESET}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" 2>&1 | tee -a "${RUN_DIR}/train.log"

"${PYTHON}" - "${RUN_DIR}" <<'EOF'
import hashlib, sys, torch
from pathlib import Path

path = Path(sys.argv[1]) / "checkpoint.pt"
step = torch.load(path, map_location="cpu", weights_only=False)["step"]
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"Final checkpoint: {path} step {step} sha256 {digest}")
EOF
