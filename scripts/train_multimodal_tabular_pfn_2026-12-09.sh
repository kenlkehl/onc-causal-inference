#!/usr/bin/env bash
#
# Stage-3 training of MultimodalTabularPFN_2026-12-09 (preset MultimodalTabularPFN_2026-12-09;
# docs/design_notes/pfn_sealed_preregistration_2026-12-09.md):
#
#   - initialized from artifacts/SparseTabularCausalPFN_2026-12-09/checkpoint.pt (final);
#   - explicit feature preset multimodal_presence_2026-12-09 (+64-d presence/burstiness + 26-d note meta);
#   - StructuredTemporalEncoder with enable_presence_features=True & 4-d cross-modal inter-event clock;
#   - Stream-B exhaustive modality subsets (all 31 non-empty subsets of {notes, labs, vitals,
#     encounters, pros}, including PROs-only, labs-only, notes-only, and no-PROs) + burstiness,
#     dropout, access collider, and nonlinear/interacting causal equations;
#   - Stream-A MMAI v23 with independent-sign unmeasured confounding + MCAR/collider note thinning;
#   - NO checkpoint selection (select_best_checkpoint=False): final RUN_DIR/checkpoint.pt (step 1,500)
#     is evaluated directly.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 ./scripts/train_multimodal_tabular_pfn_2026-12-09.sh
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

PRESET="${PRESET:-MultimodalTabularPFN_2026-12-09}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/artifacts/MultimodalTabularPFN_2026-12-09}"
NUM_WORKERS="${NUM_WORKERS:-3}"
DEVICE="${DEVICE:-cuda}"

CODE_PATHS=(oci/longitudinal oci/tabular_pfn synthetic_data/longitudinal.py synthetic_data/longitudinal_history.py
            oci/evaluation/sealed_fm_methods.py oci/evaluation/heldout_data.py
            oci/evaluation/cate_metrics.py oci/evaluation/tiers.py benchmarks/pfn_tiers.json
            scripts/train_multimodal_tabular_pfn_2026-12-09.sh)
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
  DIRTY="$(git -C "${REPO_ROOT}" status --porcelain -- "${CODE_PATHS[@]}")"
  if [[ -n "${DIRTY}" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Uncommitted changes in the training code (commit them, or set ALLOW_DIRTY=1):" >&2
    echo "${DIRTY}" >&2
    exit 1
  fi
  echo "Commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)"
fi

"${PYTHON}" -c "import torch, oci.longitudinal.multimodal_pfn_presets as p; assert torch.cuda.is_available() or '${DEVICE}' != 'cuda', 'CUDA not available'; print('oci from', p.__file__)"

mkdir -p "${RUN_DIR}"
echo "=== Stage-3 MultimodalTabularPFN preset ${PRESET} ==="
echo "PYTHON=${PYTHON}"
echo "RUN_DIR=${RUN_DIR} NUM_WORKERS=${NUM_WORKERS} DEVICE=${DEVICE}"

"${PYTHON}" -m oci.longitudinal.multimodal_pfn train \
  --run-dir "${RUN_DIR}" \
  --preset "${PRESET}" \
  --num-workers "${NUM_WORKERS}" \
  --device "${DEVICE}" 2>&1 | tee -a "${RUN_DIR}/train.log"

"${PYTHON}" - "${RUN_DIR}" <<'EOF'
import hashlib, sys, torch
from pathlib import Path

path = Path(sys.argv[1]) / "checkpoint.pt"
step = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"]
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"Final checkpoint: {path} step {step} sha256 {digest}")
EOF
