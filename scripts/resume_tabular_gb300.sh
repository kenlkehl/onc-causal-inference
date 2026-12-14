#!/usr/bin/env bash
# Resume the shared round-one run on the Station. Leave the display GPU alone.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PRESET=SparseTabularCausalPFN_programs_round01
export RUN_DIR="$PWD/artifacts/prior_rounds/round_01/$PRESET"
export NUM_WORKERS=12 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export PYTHON="${PYTHON:-${OCI_PYTHON:-$HOME/thisenv/bin/python}}"
if [[ ! -s "$RUN_DIR/checkpoint.pt" || ! -s "$RUN_DIR/train_args.json" ]]; then
    echo "Missing checkpoint or training settings in $RUN_DIR. Cannot resume." >&2
    exit 1
fi
if pgrep -u "$(id -u)" -af "[o]ci.tabular_pfn.cli (train|resume).*\b$PRESET\b"; then
    echo "There is already a local trainer for $PRESET. Check it before restarting." >&2
    exit 1
fi

# The Station exports 1,0 in /etc/environment. CUDA initialization fails when
# both the GB300 and display GPU are exposed. Narrow the two-GPU default
# before importing torch, preserving any explicit single-device selection.
if [[ ! -v CUDA_VISIBLE_DEVICES || "$CUDA_VISIBLE_DEVICES" == 1,0 || "$CUDA_VISIBLE_DEVICES" == 0,1 ]]; then
    gb300_uuid="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader |
        awk -F', ' '$1 ~ /GB300/ {print $2}')"
    if [[ -z "$gb300_uuid" || "$gb300_uuid" == *$'\n'* ]]; then
        echo "Expected exactly one GB300 in nvidia-smi. Check the Station's GPUs." >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="$gb300_uuid"
fi
export DEVICE=cuda:0
"$PYTHON" - <<'PY' 2>&1 | tee -a "$RUN_DIR/train.log"
from datetime import datetime
import os
import torch

device = os.environ["DEVICE"]
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit(f"Expected one usable GB300. Check CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r}.")
name = torch.cuda.get_device_name(device)
if "GB300" not in name.upper():
    raise SystemExit(f"Expected a GB300, got {name}. Check CUDA_VISIBLE_DEVICES.")
free, total = torch.cuda.mem_get_info(device)
print(f"{datetime.now().astimezone().isoformat()}  {name} "
      f"{device}  {free / 2**30:.1f}/{total / 2**30:.1f} GiB free  torch {torch.__version__}")
PY
exec bash scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh
