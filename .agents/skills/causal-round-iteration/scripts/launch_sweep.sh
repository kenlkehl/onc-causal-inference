#!/usr/bin/env bash
# Unified sweep launcher for local `camus` multi-CPU/GPU burst OR GCP Spot VM.
# Enforces single-threaded BLAS/OpenMP pinning, PYTHONDONTWRITEBYTECODE=1,
# banned drained-endpoint checks, static SCP'd remote scripts (no $(...) or {}
# inside `gcloud compute ssh`), and guaranteed Spot VM STOP + TERMINATED check.

set -euo pipefail

MODE=""
CMD=""
REPO="."
WORKDIR="~/onc-causal-inference-swarm-lab"
VM="oci-r9-spot-cpu"
ZONE="us-central1-a"
PROJECT="profile-notes"
SCRIPT_DIR=""
PULL_SRC=""
PULL_DST=""
CUDA_DEVS=""
KEEP_RUNNING=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: launch_sweep.sh --mode local|gcp-spot --command "<cmd>" [options]

Options:
  --mode local|gcp-spot       Execution target (required)
  --command "<cmd>"           Command to run inside repo/workdir (required)
  --repo <path>               Local repo working directory (default: .)
  --workdir <path>            Remote repo working directory for gcp-spot (default: ~/onc-causal-inference-swarm-lab)
  --vm <name>                 GCP Spot VM name (default: oci-r9-spot-cpu)
  --zone <zone>               GCP zone (default: us-central1-a)
  --project <project>         GCP project (default: profile-notes)
  --script-dir <path>         Directory to stage static remote launcher script
  --pull-src <remote_path>    Optional remote path to pull via gcloud compute scp --recurse
  --pull-dst <local_path>     Local destination for --pull-src
  --cuda-visible-devices <v>  CUDA_VISIBLE_DEVICES value (default: "" for CPU-locked determinism)
  --keep-running              Skip automatic GCP VM STOP on exit (NOT recommended)
  --dry-run                   Print generated launcher script and commands without executing
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="${2:-}"; shift 2 ;;
    --command) CMD="${2:-}"; shift 2 ;;
    --repo) REPO="${2:-}"; shift 2 ;;
    --workdir) WORKDIR="${2:-}"; shift 2 ;;
    --vm) VM="${2:-}"; shift 2 ;;
    --zone) ZONE="${2:-}"; shift 2 ;;
    --project) PROJECT="${2:-}"; shift 2 ;;
    --script-dir) SCRIPT_DIR="${2:-}"; shift 2 ;;
    --pull-src) PULL_SRC="${2:-}"; shift 2 ;;
    --pull-dst) PULL_DST="${2:-}"; shift 2 ;;
    --cuda-visible-devices) CUDA_DEVS="${2:-}"; shift 2 ;;
    --keep-running) KEEP_RUNNING=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$MODE" || -z "$CMD" ]]; then
  echo "ERROR: Both --mode and --command are required." >&2
  usage >&2
  exit 2
fi

if [[ "$MODE" != "local" && "$MODE" != "gcp-spot" ]]; then
  echo "ERROR: --mode must be 'local' or 'gcp-spot', got '$MODE'." >&2
  exit 2
fi

# Hard endpoint guardrail: never route traffic to drained hosts.
if [[ "$CMD" == *"sn4622130540"* ]]; then
  echo "ERROR: Refusing command referencing drained endpoint sn4622130540." >&2
  exit 2
fi

if [[ -n "$PULL_SRC" && -z "$PULL_DST" ]] || [[ -z "$PULL_SRC" && -n "$PULL_DST" ]]; then
  echo "ERROR: --pull-src and --pull-dst must be provided together." >&2
  exit 2
fi

if [[ "$MODE" == "local" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    cat <<EOF
[DRY-RUN] Mode: local (camus burst)
[DRY-RUN] Repo: $REPO
[DRY-RUN] Environment:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
  PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  CUDA_VISIBLE_DEVICES="$CUDA_DEVS"
[DRY-RUN] Command:
  cd "$REPO" && $CMD
EOF
    exit 0
  fi

  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  export BLIS_NUM_THREADS=1
  export NUMBA_NUM_THREADS=1
  export RAYON_NUM_THREADS=1
  export TOKENIZERS_PARALLELISM=false
  export HF_HUB_OFFLINE=1
  export HF_HUB_DISABLE_PROGRESS_BARS=1
  export PYTHONDONTWRITEBYTECODE=1
  export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  export CUDA_VISIBLE_DEVICES="$CUDA_DEVS"

  echo "[launch_sweep] Local mode on $(hostname) (CPUs: $(nproc), CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES')"
  cd "$REPO"
  exec bash -lc "$CMD"
fi

# --- GCP Spot Mode ---
if [[ -z "$SCRIPT_DIR" ]]; then
  if [[ -d "/data1/ken/pcori_dev" && -w "/data1/ken/pcori_dev" ]]; then
    SCRIPT_DIR="/data1/ken/pcori_dev/.sweep_launchers"
  else
    SCRIPT_DIR="${TMPDIR:-/tmp}"
  fi
fi

LAUNCHER_NAME="run_sweep_launcher.sh"
LOCAL_LAUNCHER="${SCRIPT_DIR}/sweep_launcher_${VM}_$$.sh"
if [[ "$DRY_RUN" -eq 1 ]]; then
  LOCAL_LAUNCHER="${SCRIPT_DIR}/sweep_launcher_${VM}_dryrun.sh"
fi

generate_static_launcher() {
  cat <<EOF
#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="$CUDA_DEVS"

cd $WORKDIR
$CMD
EOF
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Mode: gcp-spot ($VM in $ZONE, project=$PROJECT)"
  echo "[DRY-RUN] Static launcher script ($LOCAL_LAUNCHER):"
  echo "------------------------------------------------------------------------"
  generate_static_launcher
  echo "------------------------------------------------------------------------"
  echo "[DRY-RUN] Commands to execute:"
  echo "  1. gcloud compute instances start $VM --zone=$ZONE --project=$PROJECT"
  echo "  2. gcloud compute scp $LOCAL_LAUNCHER $VM:~/$LAUNCHER_NAME --zone=$ZONE --project=$PROJECT"
  echo "  3. gcloud compute ssh $VM --zone=$ZONE --project=$PROJECT --command=\"bash ~/$LAUNCHER_NAME\""
  if [[ -n "$PULL_SRC" ]]; then
    echo "  4. gcloud compute scp --recurse $VM:$PULL_SRC $PULL_DST --zone=$ZONE --project=$PROJECT"
  fi
  if [[ "$KEEP_RUNNING" -eq 0 ]]; then
    echo "  5. [EXIT TRAP] gcloud compute instances stop $VM --zone=$ZONE --project=$PROJECT"
    echo "  6. [EXIT TRAP] gcloud compute instances describe $VM --zone=$ZONE --project=$PROJECT --format=\"value(status)\""
  else
    echo "  5. [--keep-running set] Skipping automatic VM stop (remember to stop manually!)"
  fi
  exit 0
fi

mkdir -p "$SCRIPT_DIR"
generate_static_launcher > "$LOCAL_LAUNCHER"
chmod +x "$LOCAL_LAUNCHER"

VM_STARTED=0
stop_vm_and_verify() {
  local rc=$?
  rm -f "$LOCAL_LAUNCHER"
  if [[ "$KEEP_RUNNING" -eq 0 && "$VM_STARTED" -eq 1 ]]; then
    echo "[launch_sweep] Stopping Spot VM $VM ($ZONE / $PROJECT) to guarantee \$0 idle burn..."
    gcloud compute instances stop "$VM" --zone="$ZONE" --project="$PROJECT" --quiet || true
    local final_status
    final_status="$(gcloud compute instances describe "$VM" --zone="$ZONE" --project="$PROJECT" --format="value(status)" 2>/dev/null || echo "UNKNOWN")"
    echo "[launch_sweep] Verified VM status: $final_status"
    if [[ "$final_status" != "TERMINATED" && "$final_status" != "STOPPING" ]]; then
      echo "WARNING: Spot VM $VM status is '$final_status' — check GCP console immediately!" >&2
    fi
  fi
  exit "$rc"
}
trap stop_vm_and_verify EXIT

echo "[launch_sweep] Starting Spot VM $VM ($ZONE / $PROJECT)..."
gcloud compute instances start "$VM" --zone="$ZONE" --project="$PROJECT"
VM_STARTED=1

echo "[launch_sweep] Copying static launcher script to $VM:~/$LAUNCHER_NAME..."
gcloud compute scp "$LOCAL_LAUNCHER" "${VM}:~/${LAUNCHER_NAME}" --zone="$ZONE" --project="$PROJECT"

echo "[launch_sweep] Executing static launcher on $VM..."
gcloud compute ssh "$VM" --zone="$ZONE" --project="$PROJECT" --command="bash ~/${LAUNCHER_NAME}"

if [[ -n "$PULL_SRC" ]]; then
  echo "[launch_sweep] Pulling artifacts from ${VM}:${PULL_SRC} to ${PULL_DST}..."
  mkdir -p "$PULL_DST"
  gcloud compute scp --recurse "${VM}:${PULL_SRC}" "$PULL_DST" --zone="$ZONE" --project="$PROJECT"
fi

echo "[launch_sweep] Sweep finished cleanly."
