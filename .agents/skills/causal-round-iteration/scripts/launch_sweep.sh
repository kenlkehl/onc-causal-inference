#!/usr/bin/env bash
# Authenticated sweep launcher for local multi-CPU/GPU burst OR GCP Spot VM.
# Enforces:
#   - Active thread/offline env pinning (incl. TRANSFORMERS_OFFLINE=1)
#   - Machine-verifiable --auth-record + --expected-git-head + --expected-oci-tree checks
#   - Hard ban on drained endpoints (sn4622130540) and --keep-running overrides
#   - Unique per-run static remote launcher script with safe workdir quoting
#   - Prefix-matchable SSH invocation (`bash ~/run_sweep_launcher_<run_id>.sh`)
#   - Remote SHA-256 custody manifest verification across BOTH outputs AND external
#     claim/ledger archives BEFORE stopping compute
#   - Pre-start VM ownership check, trap armed BEFORE `instances start` (reconciling
#     partial starts), bounded stop retries, and confirmed TERMINATED status (nonzero
#     exit 86 on unverified shutdown; nonzero exit 87 on incomplete custody recovery).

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
PULL_CLAIM_SRC=""
PULL_CLAIM_DST=""
CUDA_DEVS=""
EXPECTED_GIT_HEAD=""
EXPECTED_OCI_TREE=""
AUTH_RECORD=""
TERMINATION_RECEIPT_OUT=""
MAX_RUNTIME_SEC=0
DRY_RUN=0

# Configurable stop & SSH/SCP readiness retry controls (override in tests for fast mock runs).
STOP_RETRIES="${SWEEP_STOP_RETRIES:-3}"
STOP_POLL_ATTEMPTS="${SWEEP_STOP_POLL_ATTEMPTS:-24}"
STOP_POLL_INTERVAL="${SWEEP_STOP_POLL_INTERVAL_SEC:-5}"
SSH_READY_RETRIES="${SWEEP_SSH_READY_RETRIES:-12}"
SSH_READY_INTERVAL="${SWEEP_SSH_READY_INTERVAL_SEC:-5}"

usage() {
  cat <<'EOF'
Usage: launch_sweep.sh --mode local|gcp-spot --command "<cmd>" [options]

Options:
  --mode local|gcp-spot          Execution target (required)
  --command "<cmd>"              Workload command to execute inside repo/workdir (required)
  --repo <path>                  Local repo working directory (default: .)
  --workdir <path>               Remote repo directory for gcp-spot (default: ~/onc-causal-inference-swarm-lab)
  --vm <name>                    GCP Spot VM name (default: oci-r9-spot-cpu)
  --zone <zone>                  GCP zone (default: us-central1-a)
  --project <project>            GCP project (default: profile-notes)
  --script-dir <path>            Local staging directory for static remote launcher script
  --pull-src <remote_path>       Remote output directory to recover & hash-verify
  --pull-dst <local_path>        Local destination for --pull-src
  --pull-claim-src <remote_path> Remote external claim/ledger directory to recover & hash-verify
  --pull-claim-dst <local_path>  Local destination for --pull-claim-src
  --expected-git-head <40-hex>   Required git HEAD SHA-1 verified before workload execution
  --expected-oci-tree <40-hex>   Required git HEAD:oci tree SHA-1 verified before workload execution
  --auth-record <json_path>      Machine-verifiable authorization_rN.json validated before launch
  --termination-receipt-out <p>  Save final `gcloud ... describe --format=json` TERMINATED receipt atomically on exit trap
  --max-runtime-sec <sec>        Optional independent VM-side timeout ceiling (seconds)
  --cuda-visible-devices <val>   CUDA_VISIBLE_DEVICES value (default: "" for CPU-locked determinism)
  --dry-run                      Print exact structured commands & static script without executing
  -h, --help                     Show this help message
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
    --pull-claim-src) PULL_CLAIM_SRC="${2:-}"; shift 2 ;;
    --pull-claim-dst) PULL_CLAIM_DST="${2:-}"; shift 2 ;;
    --expected-git-head) EXPECTED_GIT_HEAD="${2:-}"; shift 2 ;;
    --expected-oci-tree) EXPECTED_OCI_TREE="${2:-}"; shift 2 ;;
    --auth-record) AUTH_RECORD="${2:-}"; shift 2 ;;
    --termination-receipt-out) TERMINATION_RECEIPT_OUT="${2:-}"; shift 2 ;;
    --max-runtime-sec) MAX_RUNTIME_SEC="${2:-0}"; shift 2 ;;
    --cuda-visible-devices) CUDA_DEVS="${2:-}"; shift 2 ;;
    --keep-running)
      echo "ERROR: --keep-running is prohibited under the standing zero-idle-burn policy." >&2
      exit 2
      ;;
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

# Hard endpoint policy: reject drained hosts.
if [[ "$CMD" == *"sn4622130540"* ]]; then
  echo "ERROR: Refusing command referencing drained endpoint sn4622130540." >&2
  exit 2
fi

if [[ -n "$PULL_SRC" && -z "$PULL_DST" ]] || [[ -z "$PULL_SRC" && -n "$PULL_DST" ]]; then
  echo "ERROR: --pull-src and --pull-dst must be provided together." >&2
  exit 2
fi

if [[ -n "$PULL_CLAIM_SRC" && -z "$PULL_CLAIM_DST" ]] || [[ -z "$PULL_CLAIM_SRC" && -n "$PULL_CLAIM_DST" ]]; then
  echo "ERROR: --pull-claim-src and --pull-claim-dst must be provided together." >&2
  exit 2
fi

if [[ -n "$EXPECTED_GIT_HEAD" && ! "$EXPECTED_GIT_HEAD" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: --expected-git-head must be a 40-hex SHA-1, got '$EXPECTED_GIT_HEAD'." >&2
  exit 2
fi

if [[ -n "$EXPECTED_OCI_TREE" && ! "$EXPECTED_OCI_TREE" =~ ^[0-9a-f]{40}$ ]]; then
  echo "ERROR: --expected-oci-tree must be a 40-hex SHA-1, got '$EXPECTED_OCI_TREE'." >&2
  exit 2
fi

if ! [[ "$MAX_RUNTIME_SEC" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --max-runtime-sec must be a non-negative integer, got '$MAX_RUNTIME_SEC'." >&2
  exit 2
fi

if ! [[ "$SSH_READY_RETRIES" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: SWEEP_SSH_READY_RETRIES must be a positive integer, got '$SSH_READY_RETRIES'." >&2
  exit 2
fi

if ! [[ "$SSH_READY_INTERVAL" =~ ^[0-9]+$ ]]; then
  echo "ERROR: SWEEP_SSH_READY_INTERVAL_SEC must be a non-negative integer, got '$SSH_READY_INTERVAL'." >&2
  exit 2
fi

validate_auth_record() {
  local auth_file="$1"
  local exp_head="$2"
  local exp_oci="$3"
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "$auth_file" "$exp_head" "$exp_oci" <<'PY'
import datetime as dt, json, pathlib, re, sys
auth_path = pathlib.Path(sys.argv[1])
exp_head = sys.argv[2]
exp_oci = sys.argv[3]
hex40 = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
hex64 = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
if not auth_path.is_file():
    sys.exit(f"ERROR: --auth-record file not found: {auth_path}")
try:
    rec = json.loads(auth_path.read_text(encoding="utf-8"))
except Exception as exc:
    sys.exit(f"ERROR: Failed parsing --auth-record JSON: {exc}")
if not isinstance(rec, dict) or rec.get("schema_version") != "oci_round_auth_v1":
    sys.exit("ERROR: --auth-record must be a JSON object with schema_version='oci_round_auth_v1'")
rnd = rec.get("round")
if type(rnd) is not int or rnd < 1:
    sys.exit(f"ERROR: --auth-record invalid/missing integer round={rnd!r}")
if not isinstance(rec.get("milestone"), str) or not rec["milestone"].strip():
    sys.exit("ERROR: --auth-record missing non-empty milestone")
for k in ("execution_head", "frozen_estimator_commit", "oci_tree_sha1"):
    if not isinstance(rec.get(k), str) or not hex40.match(rec[k]):
        sys.exit(f"ERROR: --auth-record invalid/missing 40-hex field {k!r}")
if exp_head and rec["execution_head"] != exp_head:
    sys.exit(f"ERROR: --auth-record execution_head ({rec['execution_head']}) != --expected-git-head ({exp_head})")
if exp_oci and rec["oci_tree_sha1"] != exp_oci:
    sys.exit(f"ERROR: --auth-record oci_tree_sha1 ({rec['oci_tree_sha1']}) != --expected-oci-tree ({exp_oci})")
locked = rec.get("locked_artifact_sha256s")
if not isinstance(locked, dict):
    sys.exit("ERROR: --auth-record missing locked_artifact_sha256s")
for lk in ("protocol", "dgp_generator", "anti_cheating", "dev_runner", "sealed_runner"):
    if not isinstance(locked.get(lk), str) or not hex64.match(locked[lk]):
        sys.exit(f"ERROR: --auth-record locked_artifact_sha256s missing 64-hex digest for {lk!r}")
verdicts = rec.get("verdicts")
if not isinstance(verdicts, dict):
    sys.exit("ERROR: --auth-record missing verdicts")
for role, allowed in (("honesty", ("APPROVED",)), ("auditor", ("APPROVED",)), ("astra_bridge", ("PASS", "APPROVED"))):
    v = verdicts.get(role)
    if not isinstance(v, dict) or v.get("status") not in allowed:
        sys.exit(f"ERROR: --auth-record verdict for {role} not in {allowed}")
    if v.get("open_p0", 1) != 0 or v.get("open_p1", 1) != 0:
        sys.exit(f"ERROR: --auth-record {role} reports open P0/P1 findings")
    if not isinstance(v.get("report_sha256"), str) or not hex64.match(v["report_sha256"]):
        sys.exit(f"ERROR: --auth-record {role} missing 64-hex report_sha256")
pdd = rec.get("prior_dev_disposition")
if not isinstance(pdd, dict) or pdd.get("status") not in ("COMPLETE_NO_FLAGS", "REVIEW_REQUIRED"):
    sys.exit("ERROR: --auth-record missing valid prior_dev_disposition")
if not isinstance(pdd.get("summary_sha256"), str) or not hex64.match(pdd["summary_sha256"]):
    sys.exit("ERROR: --auth-record prior_dev_disposition missing 64-hex summary_sha256")
if pdd["status"] == "REVIEW_REQUIRED" and pdd.get("human_disposition") != "APPROVED":
    sys.exit("ERROR: --auth-record prior_dev_disposition REVIEW_REQUIRED lacks human_disposition='APPROVED'")
if pdd["status"] == "COMPLETE_NO_FLAGS" and pdd.get("human_disposition") not in ("APPROVED", "N/A"):
    sys.exit("ERROR: --auth-record prior_dev_disposition human_disposition must be 'APPROVED' or 'N/A'")
custody = rec.get("claim_custody_authority")
if not isinstance(custody, dict):
    sys.exit("ERROR: --auth-record missing claim_custody_authority")
for ck in ("durable_root", "execution_host", "continuity_mode"):
    if not isinstance(custody.get(ck), str) or not custody[ck].strip():
        sys.exit(f"ERROR: --auth-record claim_custody_authority missing non-empty {ck!r}")
if rec.get("coordinator_authorization") != "[UNSEAL_AUTHORIZED]":
    sys.exit("ERROR: --auth-record missing coordinator_authorization='[UNSEAL_AUTHORIZED]'")
def _parse_utc(raw, name):
    if not isinstance(raw, str) or not raw.strip():
        sys.exit(f"ERROR: --auth-record missing {name}")
    try:
        d = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        sys.exit(f"ERROR: --auth-record invalid {name}={raw!r}")
    if d.tzinfo is None:
        sys.exit(f"ERROR: --auth-record naive timestamp {name}={raw!r}")
    return d.astimezone(dt.timezone.utc)
auth_dt = _parse_utc(rec.get("authorized_utc"), "authorized_utc")
exp_dt = _parse_utc(rec.get("expires_utc"), "expires_utc")
if auth_dt >= exp_dt:
    sys.exit("ERROR: --auth-record authorized_utc must be strictly earlier than expires_utc")
if exp_dt <= dt.datetime.now(dt.timezone.utc):
    sys.exit(f"ERROR: --auth-record expired at {rec.get('expires_utc')!r}")
print(f"[launch_sweep] Authorization record verified: r{rnd} {rec['milestone']} head={rec['execution_head'][:12]} oci={rec['oci_tree_sha1'][:12]}")
PY
}

if [[ -n "$AUTH_RECORD" ]]; then
  validate_auth_record "$AUTH_RECORD" "$EXPECTED_GIT_HEAD" "$EXPECTED_OCI_TREE"
fi

# Format an argv array unambiguously for dry-run logging.
fmt_argv() {
  local out=""
  local arg
  for arg in "$@"; do
    out+="$(printf '%q ' "$arg")"
  done
  printf '%s\n' "${out% }"
}

# Safely convert remote path starting with ~/ into shell expression using "$HOME/..."
remote_path_expr() {
  local raw="$1"
  if [[ "$raw" == "~" ]]; then
    printf '"$HOME"'
  elif [[ "$raw" == "~/"* ]]; then
    local rest="${raw#\~/}"
    printf '"$HOME/"%q' "$rest"
  else
    printf '%q' "$raw"
  fi
}

# --- Local Mode ---
if [[ "$MODE" == "local" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[DRY-RUN] Mode: local"
    echo "[DRY-RUN] Repo: $(printf '%q' "$REPO")"
    echo "[DRY-RUN] Expected Git HEAD: ${EXPECTED_GIT_HEAD:-<none>}"
    echo "[DRY-RUN] Expected oci tree: ${EXPECTED_OCI_TREE:-<none>}"
    echo "[DRY-RUN] Environment: OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=$(printf '%q' "$CUDA_DEVS")"
    echo "[DRY-RUN] Command: cd $(printf '%q' "$REPO") && $CMD"
    exit 0
  fi

  if [[ -n "$EXPECTED_GIT_HEAD" ]]; then
    ACTUAL_HEAD="$(git -C "$REPO" rev-parse HEAD)"
    if [[ "$ACTUAL_HEAD" != "$EXPECTED_GIT_HEAD" ]]; then
      echo "ERROR: Local repo HEAD ($ACTUAL_HEAD) != --expected-git-head ($EXPECTED_GIT_HEAD)" >&2
      exit 11
    fi
  fi
  if [[ -n "$EXPECTED_OCI_TREE" ]]; then
    ACTUAL_OCI="$(git -C "$REPO" rev-parse HEAD:oci)"
    if [[ "$ACTUAL_OCI" != "$EXPECTED_OCI_TREE" ]]; then
      echo "ERROR: Local repo HEAD:oci ($ACTUAL_OCI) != --expected-oci-tree ($EXPECTED_OCI_TREE)" >&2
      exit 12
    fi
  fi
  if [[ -n "$EXPECTED_GIT_HEAD" || -n "$EXPECTED_OCI_TREE" ]]; then
    LOCAL_DIRTY="$(git -C "$REPO" status --porcelain)"
    if [[ -n "$LOCAL_DIRTY" ]]; then
      echo "ERROR: Local repo worktree at $REPO is dirty while commit/tree pin is enforced." >&2
      exit 13
    fi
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
  export TRANSFORMERS_OFFLINE=1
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

RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)_$$"
if [[ "$DRY_RUN" -eq 1 ]]; then
  RUN_ID="DRYRUN_PLACEHOLDER"
fi
REMOTE_LAUNCHER="run_sweep_launcher_${RUN_ID}.sh"
REMOTE_MANIFEST="custody_manifest_${RUN_ID}.json"
LOCAL_LAUNCHER="${SCRIPT_DIR}/sweep_launcher_${VM}_${RUN_ID}.sh"
LOCAL_MANIFEST="${SCRIPT_DIR}/custody_manifest_${VM}_${RUN_ID}.json"

# Exact structured gcloud command arrays (shared between live run & dry-run!).
CMD_DESCRIBE=(gcloud compute instances describe "$VM" "--zone=$ZONE" "--project=$PROJECT" "--format=value(status)")
CMD_DESCRIBE_JSON=(gcloud compute instances describe "$VM" "--zone=$ZONE" "--project=$PROJECT" "--format=json")
CMD_START=(gcloud compute instances start "$VM" "--zone=$ZONE" "--project=$PROJECT")
CMD_SCP_LAUNCHER=(gcloud compute scp "$LOCAL_LAUNCHER" "${VM}:~/${REMOTE_LAUNCHER}" "--zone=$ZONE" "--project=$PROJECT")
# Clean prefix-matchable SSH shape: zero $(...), zero backticks, zero {}!
CMD_SSH_RUN=(gcloud compute ssh "$VM" "--zone=$ZONE" "--project=$PROJECT" "--command=bash ~/${REMOTE_LAUNCHER}")
CMD_SCP_MANIFEST=(gcloud compute scp "${VM}:~/${REMOTE_MANIFEST}" "$LOCAL_MANIFEST" "--zone=$ZONE" "--project=$PROJECT")
CMD_STOP=(gcloud compute instances stop "$VM" "--zone=$ZONE" "--project=$PROJECT" "--quiet")

WORKDIR_EXPR="$(remote_path_expr "$WORKDIR")"
PULL_SRC_EXPR=""
PULL_CLAIM_SRC_EXPR=""
if [[ -n "$PULL_SRC" ]]; then
  PULL_SRC_EXPR="$(remote_path_expr "$PULL_SRC")"
fi
if [[ -n "$PULL_CLAIM_SRC" ]]; then
  PULL_CLAIM_SRC_EXPR="$(remote_path_expr "$PULL_CLAIM_SRC")"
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
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES=$(printf '%q' "$CUDA_DEVS")

WORKDIR_RESOLVED=${WORKDIR_EXPR}
cd "\$WORKDIR_RESOLVED"
EOF

  if [[ -n "$EXPECTED_GIT_HEAD" ]]; then
    cat <<EOF
ACTUAL_HEAD="\$(git rev-parse HEAD)"
if [[ "\$ACTUAL_HEAD" != "$EXPECTED_GIT_HEAD" ]]; then
  echo "ERROR: Remote HEAD (\$ACTUAL_HEAD) != expected ($EXPECTED_GIT_HEAD)" >&2
  exit 11
fi
EOF
  fi

  if [[ -n "$EXPECTED_OCI_TREE" ]]; then
    cat <<EOF
ACTUAL_OCI="\$(git rev-parse HEAD:oci)"
if [[ "\$ACTUAL_OCI" != "$EXPECTED_OCI_TREE" ]]; then
  echo "ERROR: Remote HEAD:oci (\$ACTUAL_OCI) != expected ($EXPECTED_OCI_TREE)" >&2
  exit 12
fi
EOF
  fi

  if [[ -n "$EXPECTED_GIT_HEAD" || -n "$EXPECTED_OCI_TREE" ]]; then
    cat <<'EOF'
REMOTE_DIRTY="$(git status --porcelain)"
if [[ -n "$REMOTE_DIRTY" ]]; then
  echo "ERROR: Remote repo worktree is dirty while commit/tree pin is enforced." >&2
  exit 13
fi
EOF
  fi

  if [[ "$MAX_RUNTIME_SEC" -gt 0 ]]; then
    cat <<EOF
# Independent VM-side deadline guard (bounds compute lifetime even if local trap cannot fire).
timeout --signal=TERM --kill-after=30 ${MAX_RUNTIME_SEC} bash -lc $(printf '%q' "$CMD")
EOF
  else
    cat <<EOF
$CMD
EOF
  fi

  # Remote SHA-256 custody manifest generation for all requested transfer sources.
  if [[ -n "$PULL_SRC" || -n "$PULL_CLAIM_SRC" ]]; then
    cat <<EOF

# Generate SHA-256 custody manifest covering every delivered file before transfer.
MANIFEST_OUT="\$HOME/${REMOTE_MANIFEST}"
PULL_OUT_DIR=""
PULL_CLAIM_DIR=""
EOF
    if [[ -n "$PULL_SRC" ]]; then
      echo "PULL_OUT_DIR=${PULL_SRC_EXPR}"
    fi
    if [[ -n "$PULL_CLAIM_SRC" ]]; then
      echo "PULL_CLAIM_DIR=${PULL_CLAIM_SRC_EXPR}"
    fi
    cat <<'PYBLOCK'
PYTHONDONTWRITEBYTECODE=1 python3 -B - "$MANIFEST_OUT" "$PULL_OUT_DIR" "$PULL_CLAIM_DIR" <<'PY'
import hashlib, json, pathlib, sys
manifest_out = pathlib.Path(sys.argv[1])
targets = [("output", sys.argv[2]), ("claim", sys.argv[3])]
payload = {"schema_version": "sweep_custody_manifest_v1", "roots": {}}
for label, raw in targets:
    if not raw:
        continue
    root = pathlib.Path(raw).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: Expected custody directory missing on remote host ({label}): {root}")
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            files[rel] = {
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    if not files:
        sys.exit(f"ERROR: Remote custody directory is empty ({label}): {root}")
    payload["roots"][label] = {"root_basename": root.name, "file_count": len(files), "files": files}
tmp = manifest_out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
tmp.replace(manifest_out)
PY
PYBLOCK
  fi
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Mode: gcp-spot (vm=$VM, zone=$ZONE, project=$PROJECT)"
  echo "[DRY-RUN] Dynamic placeholder: RUN_ID=<YYYYMMDDTHHMMSSZ_PID> (shown as ${RUN_ID})"
  echo "[DRY-RUN] Static launcher script (${LOCAL_LAUNCHER}):"
  echo "------------------------------------------------------------------------"
  generate_static_launcher
  echo "------------------------------------------------------------------------"
  echo "[DRY-RUN] Structured command sequence (exact execution arrays):"
  echo "  1. [OWNERSHIP CHECK: REQUIRE EXACT TERMINATED] $(fmt_argv "${CMD_DESCRIBE[@]}")"
  echo "  2. [ARM EXIT/INT/TERM TRAP BEFORE START]"
  echo "  3. [START] $(fmt_argv "${CMD_START[@]}")"
  echo "  4. [STAGE WITH BOUNDED SSH/SCP READINESS RETRY (${SSH_READY_RETRIES}x/${SSH_READY_INTERVAL}s)] $(fmt_argv "${CMD_SCP_LAUNCHER[@]}")"
  echo "  5. [RUN]   $(fmt_argv "${CMD_SSH_RUN[@]}")"
  if [[ -n "$PULL_SRC" ]]; then
    CMD_PULL_OUT=(gcloud compute scp --recurse "${VM}:${PULL_SRC}" "${PULL_DST}.staging_${RUN_ID}" "--zone=$ZONE" "--project=$PROJECT")
    echo "  6. [PULL OUTPUTS INTO FRESH STAGING] $(fmt_argv "${CMD_PULL_OUT[@]}")"
  fi
  if [[ -n "$PULL_CLAIM_SRC" ]]; then
    CMD_PULL_CLAIM=(gcloud compute scp --recurse "${VM}:${PULL_CLAIM_SRC}" "${PULL_CLAIM_DST}.staging_${RUN_ID}" "--zone=$ZONE" "--project=$PROJECT")
    echo "  7. [PULL CLAIMS INTO FRESH STAGING]  $(fmt_argv "${CMD_PULL_CLAIM[@]}")"
  fi
  if [[ -n "$PULL_SRC" || -n "$PULL_CLAIM_SRC" ]]; then
    echo "  8. [PULL CUSTODY MANIFEST] $(fmt_argv "${CMD_SCP_MANIFEST[@]}")"
    echo "  9. [VERIFY SHA-256s, UNWRAP TO EXACT DESTINATION & RETAIN CUSTODY MANIFEST]"
  fi
  echo " 10. [EXIT TRAP — STOP WITH RETRIES] $(fmt_argv "${CMD_STOP[@]}")"
  echo " 11. [EXIT TRAP — POLL UNTIL TERMINATED] $(fmt_argv "${CMD_DESCRIBE[@]}")"
  if [[ -n "$TERMINATION_RECEIPT_OUT" ]]; then
    echo " 12. [EXIT TRAP — SAVE TERMINATION RECEIPT] $(fmt_argv "${CMD_DESCRIBE_JSON[@]}") -> $(printf '%q' "$TERMINATION_RECEIPT_OUT")"
  fi
  exit 0
fi

# 0. Pre-start fresh-destination check (prevents stale local files from masking an empty transfer!).
assert_fresh_or_empty_dst() {
  local dst="$1"
  local label="$2"
  if [[ -z "$dst" ]]; then
    return 0
  fi
  if [[ -e "$dst" ]]; then
    if [[ ! -d "$dst" ]]; then
      echo "ERROR: Destination for $label ($dst) already exists and is not a directory." >&2
      exit 87
    fi
    if ! PYTHONDONTWRITEBYTECODE=1 python3 -B -c 'import os, sys; sys.exit(0 if len(os.listdir(sys.argv[1])) == 0 else 1)' "$dst"; then
      echo "ERROR: Destination for $label ($dst) is NOT empty; refusing pre-populated destination to guarantee fresh transfer custody." >&2
      exit 87
    fi
  fi
}

assert_fresh_or_empty_dst "$PULL_DST" "outputs"
assert_fresh_or_empty_dst "$PULL_CLAIM_DST" "claims"

# 1. Pre-start ownership check: REQUIRE exact initial status == TERMINATED!
INITIAL_STATUS="$("${CMD_DESCRIBE[@]}" 2>/dev/null || echo "UNKNOWN")"
if [[ "$INITIAL_STATUS" != "TERMINATED" ]]; then
  echo "ERROR: Refusing to start VM $VM — expected exact initial status 'TERMINATED', got '$INITIAL_STATUS'." >&2
  exit 85
fi
echo "[launch_sweep] Pre-start VM $VM initial status: $INITIAL_STATUS"

mkdir -p "$SCRIPT_DIR"
generate_static_launcher > "$LOCAL_LAUNCHER"
chmod +x "$LOCAL_LAUNCHER"

PULL_STAGE=""
PULL_CLAIM_STAGE=""
if [[ -n "$PULL_DST" ]]; then
  PULL_STAGE="${PULL_DST}.staging_${RUN_ID}"
fi
if [[ -n "$PULL_CLAIM_DST" ]]; then
  PULL_CLAIM_STAGE="${PULL_CLAIM_DST}.staging_${RUN_ID}"
fi

VM_TOUCHED=0
SHUTDOWN_DONE=0

reconcile_and_stop_vm() {
  local orig_rc=$?
  if [[ "$SHUTDOWN_DONE" -eq 1 ]]; then
    exit "$orig_rc"
  fi
  SHUTDOWN_DONE=1
  rm -f "$LOCAL_LAUNCHER" "$LOCAL_MANIFEST"
  if [[ -n "$PULL_STAGE" && -d "$PULL_STAGE" ]]; then
    rm -rf "$PULL_STAGE"
  fi
  if [[ -n "$PULL_CLAIM_STAGE" && -d "$PULL_CLAIM_STAGE" ]]; then
    rm -rf "$PULL_CLAIM_STAGE"
  fi

  local final_rc="$orig_rc"
  if [[ "$VM_TOUCHED" -eq 1 ]]; then
    local cur_status
    cur_status="$("${CMD_DESCRIBE[@]}" 2>/dev/null || echo "UNKNOWN")"
    echo "[launch_sweep] Reconciling Spot VM $VM shutdown (current status: $cur_status)..."
    local attempt=1
    while [[ "$cur_status" != "TERMINATED" && "$attempt" -le "$STOP_RETRIES" ]]; do
      echo "[launch_sweep] Stop attempt ${attempt}/${STOP_RETRIES} for $VM..."
      "${CMD_STOP[@]}" || true
      local poll=1
      while [[ "$poll" -le "$STOP_POLL_ATTEMPTS" ]]; do
        cur_status="$("${CMD_DESCRIBE[@]}" 2>/dev/null || echo "UNKNOWN")"
        if [[ "$cur_status" == "TERMINATED" ]]; then
          break
        fi
        if [[ "$STOP_POLL_INTERVAL" -gt 0 ]]; then
          sleep "$STOP_POLL_INTERVAL"
        fi
        poll=$((poll + 1))
      done
      if [[ "$cur_status" == "TERMINATED" ]]; then
        break
      fi
      attempt=$((attempt + 1))
    done

    echo "[launch_sweep] Final verified VM status for $VM: $cur_status"
    if [[ -n "$TERMINATION_RECEIPT_OUT" ]]; then
      local receipt_dir
      receipt_dir="$(dirname "$TERMINATION_RECEIPT_OUT")"
      mkdir -p "$receipt_dir"
      local tmp_receipt="${TERMINATION_RECEIPT_OUT}.tmp.$$"
      rm -f "$tmp_receipt"
      if "${CMD_DESCRIBE_JSON[@]}" > "$tmp_receipt" 2>/dev/null; then
        local receipt_status
        if receipt_status="$(PYTHONDONTWRITEBYTECODE=1 python3 -B - "$tmp_receipt" "$cur_status" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
expected_status = sys.argv[2]
raw = p.read_text(encoding="utf-8")
doc = json.loads(raw)
if not isinstance(doc, dict):
    sys.exit("termination receipt is not a JSON object")
st = str(doc.get("status") or "")
if not st:
    sys.exit("termination receipt missing status field")
if expected_status == "TERMINATED" and st != "TERMINATED":
    sys.exit(f"termination receipt status={st!r} != 'TERMINATED'")
print(st)
PY
)"; then
          mv "$tmp_receipt" "$TERMINATION_RECEIPT_OUT"
          echo "[launch_sweep] Saved termination receipt to $TERMINATION_RECEIPT_OUT (status=$receipt_status)"
        else
          rm -f "$tmp_receipt"
          echo "ERROR: Failed validating termination JSON receipt for $VM at $TERMINATION_RECEIPT_OUT!" >&2
          final_rc=86
        fi
      else
        rm -f "$tmp_receipt"
        echo "ERROR: Failed capturing termination JSON receipt for $VM via gcloud describe --format=json!" >&2
        final_rc=86
      fi
    fi
    if [[ "$cur_status" != "TERMINATED" ]]; then
      echo "CRITICAL ESCALATION: Spot VM $VM NOT confirmed TERMINATED (final status: '$cur_status')! Check GCP immediately!" >&2
      final_rc=86
    fi
  fi
  exit "$final_rc"
}

# Arm cleanup trap BEFORE `instances start` so partial starts are ALWAYS reconciled!
trap reconcile_and_stop_vm EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[launch_sweep] Starting Spot VM $VM ($ZONE / $PROJECT)..."
VM_TOUCHED=1
"${CMD_START[@]}"

echo "[launch_sweep] Staging unique static launcher to ${VM}:~/${REMOTE_LAUNCHER} (up to ${SSH_READY_RETRIES} SSH/SCP readiness attempts)..."
scp_attempt=1
scp_ok=0
while [[ "$scp_attempt" -le "$SSH_READY_RETRIES" ]]; do
  if "${CMD_SCP_LAUNCHER[@]}"; then
    scp_ok=1
    break
  fi
  if [[ "$scp_attempt" -lt "$SSH_READY_RETRIES" ]]; then
    echo "[launch_sweep] SSH/SCP not ready yet on $VM (attempt ${scp_attempt}/${SSH_READY_RETRIES}); retrying in ${SSH_READY_INTERVAL}s..." >&2
    if [[ "$SSH_READY_INTERVAL" -gt 0 ]]; then
      sleep "$SSH_READY_INTERVAL"
    fi
  fi
  scp_attempt=$((scp_attempt + 1))
done
if [[ "$scp_ok" -ne 1 ]]; then
  echo "ERROR: Failed staging launcher to ${VM}:~/${REMOTE_LAUNCHER} after ${SSH_READY_RETRIES} SSH/SCP readiness attempts." >&2
  exit 88
fi

echo "[launch_sweep] Executing remote static launcher (~/${REMOTE_LAUNCHER})..."
"${CMD_SSH_RUN[@]}"

verify_and_promote_local_custody() {
  local manifest_file="$1"
  local out_stage="$2"
  local out_dst="$3"
  local claim_stage="$4"
  local claim_dst="$5"
  local retained_manifest="$6"
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "$manifest_file" "$out_stage" "$out_dst" "$claim_stage" "$claim_dst" "$retained_manifest" <<'PY'
import hashlib, json, os, pathlib, shutil, sys

manifest_path = pathlib.Path(sys.argv[1])
targets = [
    ("output", sys.argv[2], sys.argv[3]),
    ("claim", sys.argv[4], sys.argv[5]),
]
retained_path = pathlib.Path(sys.argv[6]) if sys.argv[6] else None

if not manifest_path.is_file():
    sys.exit(f"ERROR: Custody manifest not recovered locally: {manifest_path}")
try:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    sys.exit(f"ERROR: Malformed custody manifest: {exc}")
roots = manifest.get("roots")
if not isinstance(roots, dict) or not roots:
    sys.exit("ERROR: Custody manifest contains 0 verified roots")

verified_promotions = []
for label, stage_raw, dst_raw in targets:
    if not dst_raw:
        continue
    if label not in roots:
        sys.exit(f"ERROR: Requested custody root {label!r} absent from remote manifest")
    spec = roots[label]
    files = spec.get("files") or {}
    if not files:
        sys.exit(f"ERROR: Zero files recorded for custody root {label!r}")

    stage = pathlib.Path(stage_raw).resolve()
    if not stage.is_dir():
        sys.exit(f"ERROR: Staging directory missing for {label!r}: {stage}")
    base_name = spec.get("root_basename", "")
    # gcloud compute scp --recurse into existing staging dir creates stage/<basename>/..., or stage/... directly.
    candidates = []
    if base_name and (stage / base_name).is_dir():
        candidates.append(stage / base_name)
    candidates.append(stage)

    verified_root = None
    last_err = None
    for cand_root in candidates:
        missing = []
        bad_hash = []
        for rel, meta in files.items():
            fp = cand_root / rel
            if not fp.is_file():
                missing.append(rel)
                continue
            actual = hashlib.sha256(fp.read_bytes()).hexdigest()
            if actual != meta["sha256"]:
                bad_hash.append((rel, actual, meta["sha256"]))
        if not missing and not bad_hash:
            verified_root = cand_root
            break
        last_err = f"root={cand_root} missing={len(missing)} ({missing[:5]}) bad_hash={len(bad_hash)}"
    if verified_root is None:
        sys.exit(f"ERROR: Custody verification FAILED for {label!r}: {last_err}")

    dst = pathlib.Path(dst_raw).resolve()
    if dst.exists():
        if not dst.is_dir() or len(os.listdir(dst)) > 0:
            sys.exit(f"ERROR: Final destination for {label!r} is not empty: {dst}")
    verified_promotions.append((label, verified_root, dst, len(files)))

# Promote strictly AFTER all requested custody roots pass 100% SHA-256 verification!
for label, verified_root, dst, n_files in verified_promotions:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.rmdir()
    shutil.move(str(verified_root), str(dst))
    print(f"[launch_sweep] Custody VERIFIED & PROMOTED ({label}): {n_files} file(s) SHA-256 matched at {dst}")

if retained_path is not None:
    retained_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(manifest_path), str(retained_path))
    print(f"[launch_sweep] Custody manifest retained at {retained_path}")
PY
}

if [[ -n "$PULL_SRC" ]]; then
  echo "[launch_sweep] Pulling output artifacts from ${VM}:${PULL_SRC} into fresh staging ${PULL_STAGE}..."
  mkdir -p "$PULL_STAGE"
  if ! gcloud compute scp --recurse "${VM}:${PULL_SRC}" "$PULL_STAGE" "--zone=$ZONE" "--project=$PROJECT"; then
    echo "ERROR: Failed pulling output artifacts from ${VM}:${PULL_SRC}!" >&2
    exit 87
  fi
fi

if [[ -n "$PULL_CLAIM_SRC" ]]; then
  echo "[launch_sweep] Pulling external claim/ledger archive from ${VM}:${PULL_CLAIM_SRC} into fresh staging ${PULL_CLAIM_STAGE}..."
  mkdir -p "$PULL_CLAIM_STAGE"
  if ! gcloud compute scp --recurse "${VM}:${PULL_CLAIM_SRC}" "$PULL_CLAIM_STAGE" "--zone=$ZONE" "--project=$PROJECT"; then
    echo "ERROR: Failed pulling external claim/ledger archive from ${VM}:${PULL_CLAIM_SRC}!" >&2
    exit 87
  fi
fi

if [[ -n "$PULL_SRC" || -n "$PULL_CLAIM_SRC" ]]; then
  RETAINED_MANIFEST=""
  if [[ -n "$PULL_DST" ]]; then
    RETAINED_MANIFEST="${PULL_DST}.custody_manifest_${RUN_ID}.json"
  elif [[ -n "$PULL_CLAIM_DST" ]]; then
    RETAINED_MANIFEST="${PULL_CLAIM_DST}.custody_manifest_${RUN_ID}.json"
  fi
  echo "[launch_sweep] Pulling and verifying SHA-256 custody manifest..."
  if ! "${CMD_SCP_MANIFEST[@]}" || ! verify_and_promote_local_custody "$LOCAL_MANIFEST" "$PULL_STAGE" "$PULL_DST" "$PULL_CLAIM_STAGE" "$PULL_CLAIM_DST" "$RETAINED_MANIFEST"; then
    echo "ERROR: Artifact/claim custody verification FAILED! Stopping VM (boot disk preserved for recovery)." >&2
    exit 87
  fi
fi

echo "[launch_sweep] Sweep and custody verification finished cleanly."
