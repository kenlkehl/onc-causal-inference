#!/usr/bin/env bash
#
# Train one round of the rolling program-prior models:
#
#   1. Stage 2 (STAGE=tabular|both): SparseTabularCausalPFN on the round's frozen prior library,
#      from scratch or warm-started from TABULAR_INIT_FROM (fresh optimizer);
#   2. Stage 3 (STAGE=multimodal|both): MultimodalTabularPFN initialized from the round's final
#      tabular checkpoint (the MultimodalTabularPFN_2026-12-09 recipe), or warm-started from an
#      earlier Stage-3 run (MM_INIT_FROM: its temporal encoder, with the tabular head and its L2-SP
#      anchor from the round's tabular checkpoint), with tabular replay from the library and part
#      of the Stream-B episodes driven by library programs.
#
# Each stage resumes when its RUN_DIR/checkpoint.pt exists (the recorded preset, steps, and
# init source are reused on resume). The final checkpoint.pt of each stage is evaluated
# directly; the script prints its step and SHA-256. It never runs by itself: launch it on the
# GPU host.
#
# Usage:
#   ROUND=01 CUDA_VISIBLE_DEVICES=0 ./scripts/train_programs_round.sh
#   ROUND=02 STAGE=both \
#     TABULAR_INIT_FROM=artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01 \
#     MM_INIT_FROM=artifacts/prior_rounds/round_01/MultimodalTabularPFN_programs_round01 \
#     CUDA_VISIBLE_DEVICES=0 ./scripts/train_programs_round.sh
#
# Environment:
#   ROUND                  round number, two digits (required)
#   STAGE                  tabular | multimodal | both (default both)
#   TABULAR_INIT_FROM      tabular run directory or checkpoint to warm-start Stage 2 (empty: from scratch)
#   MM_INIT_FROM           Stage-3 run directory or checkpoint to warm-start Stage 3 (empty: from the
#                          round's tabular checkpoint)
#   MM_INIT_HEAD           with MM_INIT_FROM: tabular_init_dir (default; the head and its anchor from
#                          the round's tabular checkpoint, the temporal encoder from MM_INIT_FROM) or
#                          source (every weight from MM_INIT_FROM)
#   TABULAR_STEPS          Stage-2 steps (default 45000 from scratch, 10000 warm-started)
#   MM_STEPS               Stage-3 steps (default 1500)
#   LIBRARY                prior library (default benchmarks/prior_rounds/library/round_${ROUND}.json)
#   STREAM_B_LIBRARY_PROB  Stage-3 Stream-B library fraction for a round without its own preset
#                          (default: the library's stream_b.library_prob)
#   DEVICE                 torch device (default cuda); CUDA_VISIBLE_DEVICES selects the GPU
#   NUM_WORKERS            episode workers (default 12 for Stage 2, 3 for Stage 3; TABULAR_NUM_WORKERS
#                          and MM_NUM_WORKERS set them separately)
#   PYTHON                 interpreter (default ~/thisenv/bin/python); ALLOW_DIRTY=1 skips the clean-tree check
#
# Run directories: artifacts/prior_rounds/round_${ROUND}/SparseTabularCausalPFN_programs_round${ROUND}
# and artifacts/prior_rounds/round_${ROUND}/MultimodalTabularPFN_programs_round${ROUND}.
#
# Presets: round 01 uses SparseTabularCausalPFN_programs_round01 (oci/tabular_pfn/presets.py) and
# MultimodalTabularPFN_programs_round01 (oci/longitudinal/multimodal_pfn_presets.py). For each later
# round the prior designer adds SparseTabularCausalPFN_programs_roundNN (the round-01 entry with the
# round's library as prior library_path) and MultimodalTabularPFN_programs_roundNN (the round-01
# entry with tabular_init_dir artifacts/prior_rounds/round_NN/SparseTabularCausalPFN_programs_roundNN
# and prior_library benchmarks/prior_rounds/library/round_NN.json); warm starts stay launch flags
# (TABULAR_INIT_FROM, MM_INIT_FROM), not preset settings. Until a round's presets exist, this script
# uses the round-01 presets as the base and passes the round's library, tabular run directory, and
# Stream-B fraction explicitly; train_args.json records them as differences from the preset.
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

ROUND="${ROUND:-}"
if [[ ! "${ROUND}" =~ ^[0-9]{2}$ ]]; then
  echo "Set ROUND to a two-digit round number (for example ROUND=01)." >&2
  exit 2
fi
STAGE="${STAGE:-both}"
case "${STAGE}" in
  tabular|multimodal|both) ;;
  *) echo "STAGE must be tabular, multimodal, or both (got ${STAGE})." >&2; exit 2 ;;
esac
DEVICE="${DEVICE:-cuda}"
TABULAR_INIT_FROM="${TABULAR_INIT_FROM:-}"
MM_INIT_FROM="${MM_INIT_FROM:-}"
TABULAR_NUM_WORKERS="${TABULAR_NUM_WORKERS:-${NUM_WORKERS:-12}}"
MM_NUM_WORKERS="${MM_NUM_WORKERS:-${NUM_WORKERS:-3}}"
LIBRARY="${LIBRARY:-benchmarks/prior_rounds/library/round_${ROUND}.json}"
ROUND_DIR="${REPO_ROOT}/artifacts/prior_rounds/round_${ROUND}"
TAB_RUN="${ROUND_DIR}/SparseTabularCausalPFN_programs_round${ROUND}"
MM_RUN="${ROUND_DIR}/MultimodalTabularPFN_programs_round${ROUND}"
BASE_TAB_PRESET="SparseTabularCausalPFN_programs_round01"
BASE_MM_PRESET="MultimodalTabularPFN_programs_round01"

if [[ ! -f "${LIBRARY}" ]]; then
  echo "Prior library ${LIBRARY} not found (freeze the round's library first)." >&2
  exit 1
fi

CODE_PATHS=(oci/longitudinal oci/tabular_pfn causal_programs synthetic_data/longitudinal.py
            synthetic_data/longitudinal_history.py oci/evaluation/sealed_fm_methods.py
            oci/evaluation/heldout_data.py oci/evaluation/cate_metrics.py oci/evaluation/tiers.py
            benchmarks/pfn_tiers.json "${LIBRARY}" scripts/train_programs_round.sh)
if command -v git >/dev/null 2>&1 && git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
  DIRTY="$(git -C "${REPO_ROOT}" status --porcelain -- "${CODE_PATHS[@]}")"
  if [[ -n "${DIRTY}" && "${ALLOW_DIRTY:-0}" != "1" ]]; then
    echo "Uncommitted changes in the training code or library (commit them, or set ALLOW_DIRTY=1):" >&2
    echo "${DIRTY}" >&2
    exit 1
  fi
  echo "Commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)"
fi

"${PYTHON}" -c "import torch, oci.tabular_pfn.presets as p; assert torch.cuda.is_available() or '${DEVICE}' != 'cuda', 'CUDA not available'; print('oci from', p.__file__)"

# recorded FILE KEY...: a value from a JSON file (empty when absent).
recorded() {
  "${PYTHON}" - "$@" <<'EOF'
import json, sys

path, *keys = sys.argv[1:]
try:
    with open(path, encoding="utf-8") as fh:
        obj = json.load(fh)
    for key in keys:
        obj = obj[key]
except (OSError, KeyError, TypeError, ValueError):
    obj = None
print("" if obj is None else obj)
EOF
}

# preset_exists tabular|multimodal NAME
preset_exists() {
  "${PYTHON}" - "$1" "$2" <<'EOF'
import sys

kind, name = sys.argv[1:]
if kind == "tabular":
    from oci.tabular_pfn.presets import PRESETS
else:
    from oci.longitudinal.multimodal_pfn_presets import PRESETS
sys.exit(0 if name in PRESETS else 1)
EOF
}

print_final() {
  "${PYTHON}" - "$1" <<'EOF'
import hashlib, sys, torch
from pathlib import Path

path = Path(sys.argv[1]) / "checkpoint.pt"
step = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["step"]
digest = hashlib.sha256()
with open(path, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 22), b""):
        digest.update(block)
print(f"Final checkpoint: {path} step {step} sha256 {digest.hexdigest()}")
EOF
}

# Resolve the Stage-3 preset first, so a stale mmai_v23 cache fails before Stage 2 starts.
MM_EXTRA=()
if [[ "${STAGE}" != "tabular" ]]; then
  if [[ -f "${MM_RUN}/checkpoint.pt" ]]; then
    MM_PRESET="$(recorded "${MM_RUN}/train_args.json" preset)"
    MM_PRESET="${MM_PRESET:-${BASE_MM_PRESET}}"
    MM_INIT_FROM="${MM_INIT_FROM:-$(recorded "${MM_RUN}/train_args.json" args init_from)}"
    MM_INIT_HEAD="${MM_INIT_HEAD:-$(recorded "${MM_RUN}/train_args.json" args init_from_head)}"
    MM_INIT_HEAD="${MM_INIT_HEAD:-source}"  # runs recorded before init_from_head existed
    MM_STEPS="${MM_STEPS:-$(recorded "${MM_RUN}/train_args.json" args steps)}"
  elif preset_exists multimodal "MultimodalTabularPFN_programs_round${ROUND}"; then
    MM_PRESET="MultimodalTabularPFN_programs_round${ROUND}"
  else
    MM_PRESET="${BASE_MM_PRESET}"
  fi
  MM_STEPS="${MM_STEPS:-1500}"
  if [[ "${MM_PRESET}" != "MultimodalTabularPFN_programs_round${ROUND}" ]]; then
    if [[ -z "${STREAM_B_LIBRARY_PROB:-}" ]]; then
      STREAM_B_LIBRARY_PROB="$(recorded "${LIBRARY}" stream_b library_prob)"
      STREAM_B_LIBRARY_PROB="${STREAM_B_LIBRARY_PROB:-0.5}"
    fi
    MM_EXTRA+=(--tabular-init-dir "${TAB_RUN}" --prior-library "${LIBRARY}"
               --stream-b-library-prob "${STREAM_B_LIBRARY_PROB}")
  fi
  if [[ -n "${MM_INIT_FROM}" ]]; then
    MM_EXTRA+=(--init-from "${MM_INIT_FROM}" --init-from-head "${MM_INIT_HEAD:-tabular_init_dir}")
  fi

  # The preset's Stream-A note thinning (v23_note_presence_prob > 0) needs a format-3 mmai_v23 cache.
  if ! "${PYTHON}" - "${MM_PRESET}" "${REPO_ROOT}" <<'EOF'
import json, sys
from pathlib import Path

from oci.longitudinal.multimodal_pfn_presets import get_preset

train = get_preset(sys.argv[1])["train"]
root = Path(sys.argv[2])
if float(train.get("v23_note_presence_prob") or 0.0) <= 0.0 or not train.get("v23_cache_dir"):
    sys.exit(0)
cache = root / train["v23_cache_dir"]
problems = []
try:
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if int(manifest.get("format_version", 0)) < 3:
        problems.append(f"format_version {manifest.get('format_version')} < 3")
except (OSError, ValueError) as exc:
    problems.append(f"no readable manifest.json ({exc})")
if not problems:
    from oci.longitudinal.mmai_v23 import MMAIv23EpisodeStore

    splits = []
    if float(train.get("v23_prob") or 0.0) > 0.0:
        splits.append(train["v23_train_split"])
    if int(train.get("v23_eval_studies") or 0) > 0 and (cache / train["v23_eval_split"]).is_dir():
        splits.append(train["v23_eval_split"])
    for split in splits:
        try:
            if not MMAIv23EpisodeStore(cache, split=split).has_note_provenance_cache:
                problems.append(f"split {split} lacks per-note provenance sidecars")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"split {split} unreadable ({exc})")
if problems:
    print(f"The mmai_v23 cache {cache} is not a format-3 cache: {'; '.join(problems)}", file=sys.stderr)
    print("Rebuild it on the GPU host (about 5-7 minutes on one H200), then rerun this script:", file=sys.stderr)
    print(f"  OUTPUT_DIR={cache} ./scripts/prepare_mmai_v23_cache_h200.sh", file=sys.stderr)
    sys.exit(3)
EOF
  then
    exit 1
  fi
fi

echo "=== Program-prior round ${ROUND} (STAGE=${STAGE}) ==="
echo "PYTHON=${PYTHON}"
echo "LIBRARY=${LIBRARY}"
echo "DEVICE=${DEVICE} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

if [[ "${STAGE}" != "multimodal" ]]; then
  mkdir -p "${TAB_RUN}"
  TAB_ARGS=()
  if [[ -f "${TAB_RUN}/checkpoint.pt" ]]; then
    TAB_MODE="resume"
    TAB_PRESET="$(recorded "${TAB_RUN}/train_args.json" preset)"
    TAB_PRESET="${TAB_PRESET:-${BASE_TAB_PRESET}}"
    TABULAR_STEPS="${TABULAR_STEPS:-$(recorded "${TAB_RUN}/train_args.json" run steps)}"
  else
    TAB_MODE="train"
    if preset_exists tabular "SparseTabularCausalPFN_programs_round${ROUND}"; then
      TAB_PRESET="SparseTabularCausalPFN_programs_round${ROUND}"
    else
      TAB_PRESET="${BASE_TAB_PRESET}"
      TAB_ARGS+=(--prior-library "${LIBRARY}")
    fi
    if [[ -n "${TABULAR_INIT_FROM}" ]]; then
      TAB_ARGS+=(--init-from "${TABULAR_INIT_FROM}")
      TABULAR_STEPS="${TABULAR_STEPS:-10000}"
    fi
  fi
  TABULAR_STEPS="${TABULAR_STEPS:-45000}"

  echo "=== Stage 2: SparseTabularCausalPFN preset ${TAB_PRESET}: ${TAB_MODE} (${TABULAR_STEPS} steps) ==="
  echo "RUN_DIR=${TAB_RUN} NUM_WORKERS=${TABULAR_NUM_WORKERS} INIT_FROM=${TABULAR_INIT_FROM:-<scratch>}"
  "${PYTHON}" -m oci.tabular_pfn.cli "${TAB_MODE}" \
    --run-dir "${TAB_RUN}" \
    --preset "${TAB_PRESET}" \
    --steps "${TABULAR_STEPS}" \
    ${TAB_ARGS[@]+"${TAB_ARGS[@]}"} \
    --num-workers "${TABULAR_NUM_WORKERS}" \
    --device "${DEVICE}" 2>&1 | tee -a "${TAB_RUN}/train.log"
  print_final "${TAB_RUN}" | tee -a "${TAB_RUN}/train.log"
fi

if [[ "${STAGE}" != "tabular" ]]; then
  if [[ ! -f "${TAB_RUN}/checkpoint.pt" ]]; then
    # The round's tabular checkpoint supplies the head (or, with MM_INIT_FROM, its configuration) and the prior.
    echo "Stage 3 needs ${TAB_RUN}/checkpoint.pt, which does not exist (run STAGE=tabular first)." >&2
    exit 1
  fi
  mkdir -p "${MM_RUN}"
  echo "=== Stage 3: MultimodalTabularPFN preset ${MM_PRESET} (${MM_STEPS} steps) ==="
  echo "RUN_DIR=${MM_RUN} NUM_WORKERS=${MM_NUM_WORKERS} INIT_FROM=${MM_INIT_FROM:-<round tabular checkpoint>}"
  "${PYTHON}" -m oci.longitudinal.multimodal_pfn train \
    --run-dir "${MM_RUN}" \
    --preset "${MM_PRESET}" \
    --steps "${MM_STEPS}" \
    ${MM_EXTRA[@]+"${MM_EXTRA[@]}"} \
    --num-workers "${MM_NUM_WORKERS}" \
    --device "${DEVICE}" 2>&1 | tee -a "${MM_RUN}/train.log"
  print_final "${MM_RUN}" | tee -a "${MM_RUN}/train.log"
fi
