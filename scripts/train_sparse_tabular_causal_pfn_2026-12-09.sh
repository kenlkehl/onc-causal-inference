#!/usr/bin/env bash
#
# Full Stage-2 training of SparseTabularCausalPFN_2026-12-09 (preset SparseTabularCausalPFN_2026-12-09;
# docs/design_notes/pfn_sealed_preregistration_2026-12-09.md):
#
#   - 8-family tabular prior adding informative_presence_ehr (exhaustive MCAR + informative
#     missingness/burstiness/dropout/access-collider patterns across 1..5 modality blocks,
#     including single-modality PRO-only tables, with diverse nonlinear & interacting forms);
#   - exact leave-one-out ridge residuals with leverage masking and zero_x2_binary;
#   - 45,000 steps, seed 42; final checkpoint (RUN_DIR/checkpoint.pt) evaluated directly.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 NUM_WORKERS=12 ./scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh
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

PRESET="${PRESET:-SparseTabularCausalPFN_2026-12-09}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/artifacts/SparseTabularCausalPFN_2026-12-09}"
NUM_WORKERS="${NUM_WORKERS:-12}"
DEVICE="${DEVICE:-cuda}"

if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
  DIRTY="$(git -C "${REPO_ROOT}" status --porcelain -- oci/tabular_pfn scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh)"
  if [[ -n "${DIRTY}" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Uncommitted changes in the training code (commit them, or set ALLOW_DIRTY=1):" >&2
    echo "${DIRTY}" >&2
    exit 1
  fi
  echo "Commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)"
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
