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
ROUND_NUM=""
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
  --round <int>                  Optional round number (e.g. 11) enforced against --auth-record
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
    --round) ROUND_NUM="${2:-}"; shift 2 ;;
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

if [[ -n "$ROUND_NUM" && ! "$ROUND_NUM" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --round must be a positive integer, got '$ROUND_NUM'." >&2
  exit 2
fi

validate_auth_record() {
  local auth_file="$1"
  local exp_head="$2"
  local exp_oci="$3"
  local repo_dir="$4"
  local mode_val="$5"
  local vm_name="$6"
  local round_arg="$7"
  local claim_src="$8"
  local claim_dst="$9"
  local workdir_arg="${10}"
  local cmd_str="${11}"
  local dry_run_flag="${12}"
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "$auth_file" "$exp_head" "$exp_oci" "$repo_dir" "$mode_val" "$vm_name" "$round_arg" "$claim_src" "$claim_dst" "$workdir_arg" "$cmd_str" "$dry_run_flag" <<'PY'
import datetime as dt, hashlib, json, math, pathlib, re, socket, subprocess, sys

auth_path = pathlib.Path(sys.argv[1])
exp_head = sys.argv[2]
exp_oci = sys.argv[3]
repo_dir = pathlib.Path(sys.argv[4]).resolve()
mode_val = sys.argv[5]
vm_name = sys.argv[6]
round_arg = sys.argv[7]
claim_src = sys.argv[8]
claim_dst = sys.argv[9]
workdir_arg = sys.argv[10]
cmd_str = sys.argv[11]
dry_run_flag = int(sys.argv[12])

hex40 = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
hex64 = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)
host_re = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?\Z", re.ASCII)
utc_re = re.compile(
    r"\A[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|\+00:00)\Z",
    re.ASCII,
)
continuity_allow = {
    "pull_and_verify_sha256_before_stop",
    "single_host_durable_claim",
    "relocated_authenticated_claim",
}

def _nonzero_hex40(v):
    return isinstance(v, str) and bool(hex40.match(v)) and v != ("0" * 40)

def _nonzero_hex64(v):
    return isinstance(v, str) and bool(hex64.match(v)) and v != ("0" * 64)

def _strict_loads(text):
    def _no_const(tok):
        raise ValueError(f"Non-standard JSON constant {tok!r} rejected")
    def _no_inf(tok):
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite JSON float {tok!r} rejected")
        return v
    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} rejected")
            out[k] = v
        return out
    return json.loads(text, parse_constant=_no_const, parse_float=_no_inf, object_pairs_hook=_no_dups)

def _extract_terminal_json_verdict_body(rtext):
    r_stripped = rtext.rstrip(" \t\r\n")
    if not r_stripped:
        return None, "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)"
    last_nl = r_stripped.rfind("\n")
    if last_nl < 0:
        return None, "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)"
    closing_line = r_stripped[last_nl + 1 :]
    if "\r" in closing_line or closing_line.strip(" \t") != "```":
        return None, "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)"
    body_end = last_nl - 1 if (last_nl > 0 and r_stripped[last_nl - 1] == "\r") else last_nl
    cursor = last_nl
    open_body_start = None
    while cursor > 0:
        prev_nl = r_stripped.rfind("\n", 0, cursor)
        line_raw = r_stripped[prev_nl + 1 : cursor]
        if line_raw.endswith("\r"):
            line_raw = line_raw[:-1]
        if "\r" not in line_raw:
            ls = line_raw.strip(" \t")
            if ls == "```json":
                open_body_start = cursor + 1
                break
            if ls.startswith("```"):
                break
        if prev_nl < 0:
            break
        cursor = prev_nl
    if open_body_start is None or open_body_start > body_end:
        return None, "missing terminal fenced ```json oci_audit_verdict_v1 block"
    return r_stripped[open_body_start:body_end], None

if auth_path.is_symlink() or not auth_path.is_file():
    sys.exit(f"ERROR: --auth-record file not found or invalid: {auth_path}")
try:
    rec = _strict_loads(auth_path.read_text(encoding="utf-8"))
except Exception as exc:
    sys.exit(f"ERROR: Failed parsing strict RFC-8259 --auth-record JSON: {exc}")
if not isinstance(rec, dict) or rec.get("schema_version") != "oci_round_auth_v1":
    sys.exit("ERROR: --auth-record must be a JSON object with schema_version='oci_round_auth_v1'")

rnd = rec.get("round")
if type(rnd) is not int or rnd < 1:
    sys.exit(f"ERROR: --auth-record invalid/missing strict integer round={rnd!r}")
exp_round = None
if round_arg:
    exp_round = int(round_arg)
else:
    for s_hint in (claim_src, cmd_str):
        m_r = re.search(r"(?:\.r|run_r)([1-9][0-9]*)_sealed", s_hint or "")
        if m_r:
            exp_round = int(m_r.group(1))
            break
if exp_round is not None and rnd != exp_round:
    sys.exit(f"ERROR: --auth-record round={rnd} != expected round={exp_round}")

if rec.get("milestone") != "M4_SEALED_EVAL":
    sys.exit(f"ERROR: --auth-record milestone={rec.get('milestone')!r} != required 'M4_SEALED_EVAL'")

for k in ("execution_head", "frozen_estimator_commit", "oci_tree_sha1"):
    if not _nonzero_hex40(rec.get(k)):
        sys.exit(f"ERROR: --auth-record invalid/zero/missing 40-hex field {k!r}")
if exp_head and rec["execution_head"] != exp_head:
    sys.exit(f"ERROR: --auth-record execution_head ({rec['execution_head']}) != --expected-git-head ({exp_head})")
if exp_oci and rec["oci_tree_sha1"] != exp_oci:
    sys.exit(f"ERROR: --auth-record oci_tree_sha1 ({rec['oci_tree_sha1']}) != --expected-oci-tree ({exp_oci})")

def _git_out(*args):
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        check=False,
    )

p_head = _git_out("rev-parse", "HEAD")
if p_head.returncode != 0:
    sys.exit(f"ERROR: --auth-record unable to verify git HEAD at {repo_dir}: {p_head.stderr.strip()}")
live_head = p_head.stdout.strip()
if rec["execution_head"] != live_head:
    sys.exit(f"ERROR: --auth-record execution_head ({rec['execution_head']}) != live git HEAD ({live_head})")

p_oci = _git_out("rev-parse", "HEAD:oci")
if p_oci.returncode != 0:
    sys.exit(f"ERROR: --auth-record unable to verify git HEAD:oci at {repo_dir}: {p_oci.stderr.strip()}")
live_oci = p_oci.stdout.strip()
if rec["oci_tree_sha1"] != live_oci:
    sys.exit(f"ERROR: --auth-record oci_tree_sha1 ({rec['oci_tree_sha1']}) != live git HEAD:oci ({live_oci})")

frozen_est = rec["frozen_estimator_commit"]
p_ft = _git_out("cat-file", "-t", frozen_est)
if p_ft.returncode != 0 or p_ft.stdout.strip() != "commit":
    sys.exit(f"ERROR: --auth-record frozen_estimator_commit ({frozen_est}) is not a valid git commit in {repo_dir}")
p_anc = _git_out("merge-base", "--is-ancestor", frozen_est, rec["execution_head"])
if p_anc.returncode != 0:
    sys.exit(f"ERROR: --auth-record frozen_estimator_commit ({frozen_est}) is not an ancestor of execution_head ({rec['execution_head']})")
p_foci = _git_out("rev-parse", f"{frozen_est}:oci")
if p_foci.returncode != 0 or p_foci.stdout.strip() != rec["oci_tree_sha1"]:
    sys.exit(
        f"ERROR: --auth-record frozen_estimator_commit:oci ({p_foci.stdout.strip() if p_foci.returncode == 0 else 'MISSING'}) "
        f"!= oci_tree_sha1 ({rec['oci_tree_sha1']})"
    )

locked = rec.get("locked_artifact_sha256s")
expected_locked_paths = {
    "protocol": f"docs/swarm/round{rnd}/protocol_r{rnd}.md",
    "dgp_generator": f"benchmarks/swarm_bench_v1/adversarial_healthcare_r{rnd}_dgps.py",
    "anti_cheating": "benchmarks/swarm_bench_v1/anti_cheating.py",
    "dev_runner": f"scripts/swarm/run_r{rnd}_dev_sweep.py",
    "sealed_runner": f"scripts/swarm/run_r{rnd}_sealed_eval.py",
}
if not isinstance(locked, dict) or set(locked.keys()) != set(expected_locked_paths.keys()):
    sys.exit(f"ERROR: --auth-record locked_artifact_sha256s must have exact keys {sorted(expected_locked_paths)}")
for lk, rel_p in expected_locked_paths.items():
    lv = locked.get(lk)
    if not _nonzero_hex64(lv):
        sys.exit(f"ERROR: --auth-record locked_artifact_sha256s.{lk} must be valid non-zero 64-hex")
    art_p = repo_dir / rel_p
    if not art_p.is_file():
        sys.exit(f"ERROR: --auth-record locked artifact missing on disk at {art_p}")
    actual_sha = hashlib.sha256(art_p.read_bytes()).hexdigest()
    if actual_sha != lv:
        sys.exit(f"ERROR: --auth-record locked_artifact_sha256s.{lk} ({lv}) != live {rel_p} SHA-256 ({actual_sha})")

verdicts = rec.get("verdicts")
if not isinstance(verdicts, dict) or set(verdicts.keys()) != {"honesty", "auditor", "astra_bridge"}:
    sys.exit("ERROR: --auth-record verdicts must have exact keys honesty, auditor, astra_bridge")
seen_rshas = {}
canon_rp_re = {
    "honesty": re.compile(rf"\Adocs/swarm/round{rnd}/honesty_r{rnd}\.md\Z", re.ASCII),
    "auditor": re.compile(rf"\Adocs/swarm/round{rnd}/internal_audit_03_prefreeze(?:_c[1-9][0-9]*)?\.md\Z", re.ASCII),
    "astra_bridge": re.compile(rf"\Adocs/swarm/round{rnd}/astra_audit_03[a-z]?_prefreeze(?:_c[1-9][0-9]*)?\.md\Z", re.ASCII),
}
for role, allowed in (("honesty", ("APPROVED",)), ("auditor", ("APPROVED",)), ("astra_bridge", ("PASS", "APPROVED"))):
    v = verdicts.get(role)
    if not isinstance(v, dict) or v.get("status") not in allowed:
        sys.exit(f"ERROR: --auth-record verdict for {role} not in {allowed}")
    if role == "astra_bridge":
        cu = v.get("cycles_used")
        if type(cu) is not int or cu not in (1, 2):
            sys.exit(f"ERROR: --auth-record astra_bridge.cycles_used={cu!r} must be strict integer in {{1, 2}}")
    if type(v.get("open_p0")) is not int or v["open_p0"] != 0 or type(v.get("open_p1")) is not int or v["open_p1"] != 0:
        sys.exit(f"ERROR: --auth-record {role} open_p0/open_p1 must be strict integer 0")
    rsha = v.get("report_sha256")
    if not _nonzero_hex64(rsha):
        sys.exit(f"ERROR: --auth-record {role} missing valid non-zero 64-hex report_sha256")
    if rsha in seen_rshas:
        sys.exit(f"ERROR: --auth-record {role} report_sha256 duplicates {seen_rshas[rsha]}")
    seen_rshas[rsha] = role
    rp = v.get("report_path")
    if not isinstance(rp, str) or not rp.strip():
        sys.exit(f"ERROR: --auth-record {role} missing mandatory canonical report_path")
    rp_rel = pathlib.Path(rp)
    if rp_rel.is_absolute() or ".." in rp_rel.parts:
        sys.exit(f"ERROR: --auth-record {role} report_path={rp!r} must be a relative in-repo path")
    if not canon_rp_re[role].match(rp_rel.as_posix()):
        sys.exit(f"ERROR: --auth-record {role} report_path={rp!r} does not match canonical round {rnd} {role} approval report path")
    rp_cand = repo_dir / rp_rel
    if rp_cand.is_symlink():
        sys.exit(f"ERROR: --auth-record {role} report_path={rp!r} must not be a symlink")
    rp_full = rp_cand.resolve()
    if not rp_full.is_relative_to(repo_dir):
        sys.exit(f"ERROR: --auth-record {role} report_path={rp!r} escapes repo_dir {repo_dir}")
    if not rp_full.is_file() or hashlib.sha256(rp_full.read_bytes()).hexdigest() != rsha:
        sys.exit(f"ERROR: --auth-record {role} report_path={rp!r} missing or SHA-256 mismatch")
    if rnd >= 11:
        # ASTRA11-M1-P0-07: Machine-readable terminal EOF RFC-8259 JSON verdict block
        # (`oci_audit_verdict_v1`) using explicit LF/CRLF fence parsing & ZERO control-char normalization!
        try:
            rtext = rp_full.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc_u:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} invalid UTF-8 encoding: {exc_u}")
        raw_vjson, vblk_err = _extract_terminal_json_verdict_body(rtext)
        if vblk_err is not None or raw_vjson is None:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} {vblk_err}")
        try:
            vblk = _strict_loads(raw_vjson)
        except Exception as exc_vb:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} invalid terminal JSON verdict block: {exc_vb}")
        req_vkeys = {
            "schema_version", "round", "milestone", "role", "verdict",
            "open_p0", "open_p1", "execution_head", "frozen_estimator_commit", "oci_tree_sha1",
        }
        if role == "astra_bridge":
            req_vkeys.add("cycles_used")
        allowed_vkeys = req_vkeys | {"verdict_utc"}
        if not isinstance(vblk, dict):
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} terminal JSON verdict block must be an object")
        miss_vk = sorted(req_vkeys - set(vblk.keys()))
        extra_vk = sorted(set(vblk.keys()) - allowed_vkeys)
        if miss_vk or extra_vk:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block keys invalid (missing={miss_vk}, extra={extra_vk})")
        if vblk.get("schema_version") != "oci_audit_verdict_v1":
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block schema_version={vblk.get('schema_version')!r} != 'oci_audit_verdict_v1'")
        if type(vblk.get("round")) is not int or vblk.get("round") != rnd:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block round={vblk.get('round')!r} != {rnd}")
        if vblk.get("milestone") not in ("M3_PREFREEZE", "M4_SEALED_EVAL"):
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block milestone={vblk.get('milestone')!r} invalid")
        if vblk.get("role") != role:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block role={vblk.get('role')!r} != {role!r}")
        if vblk.get("verdict") not in allowed or vblk.get("verdict") != v.get("status"):
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block verdict={vblk.get('verdict')!r} != expected {v.get('status')!r}")
        if type(vblk.get("open_p0")) is not int or vblk.get("open_p0") != 0 or type(vblk.get("open_p1")) is not int or vblk.get("open_p1") != 0:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block open_p0/open_p1 must be strict 0")
        if vblk.get("execution_head") != rec["execution_head"]:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block execution_head mismatch")
        if vblk.get("frozen_estimator_commit") != rec["frozen_estimator_commit"]:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block frozen_estimator_commit mismatch")
        if vblk.get("oci_tree_sha1") != rec["oci_tree_sha1"]:
            sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block oci_tree_sha1 mismatch")
        if role == "astra_bridge":
            bcu = vblk.get("cycles_used")
            if type(bcu) is not int or bcu not in (1, 2) or bcu != v.get("cycles_used"):
                sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block cycles_used={bcu!r} mismatch")
        if "verdict_utc" in vblk:
            vu = vblk.get("verdict_utc")
            if not isinstance(vu, str) or not utc_re.match(vu):
                sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block invalid verdict_utc={vu!r}")
            try:
                dt.datetime.fromisoformat(vu.replace("Z", "+00:00"))
            except ValueError:
                sys.exit(f"ERROR: --auth-record {role} report {rp!r} verdict block invalid calendar verdict_utc={vu!r}")

pdd = rec.get("prior_dev_disposition")
if not isinstance(pdd, dict) or pdd.get("status") not in ("COMPLETE_NO_FLAGS", "REVIEW_REQUIRED"):
    sys.exit("ERROR: --auth-record missing valid prior_dev_disposition")
if not _nonzero_hex64(pdd.get("summary_sha256")):
    sys.exit("ERROR: --auth-record prior_dev_disposition missing valid non-zero 64-hex summary_sha256")
if pdd["status"] == "REVIEW_REQUIRED" and pdd.get("human_disposition") != "APPROVED":
    sys.exit("ERROR: --auth-record prior_dev_disposition REVIEW_REQUIRED lacks human_disposition='APPROVED'")
if pdd["status"] == "COMPLETE_NO_FLAGS" and pdd.get("human_disposition") not in ("APPROVED", "N/A"):
    sys.exit("ERROR: --auth-record prior_dev_disposition human_disposition must be 'APPROVED' or 'N/A'")

custody = rec.get("claim_custody_authority")
if not isinstance(custody, dict):
    sys.exit("ERROR: --auth-record missing claim_custody_authority")
dr_raw = custody.get("durable_root")
exp_claim_dir = f".r{rnd}_sealed_one_shot_claims"
if not isinstance(dr_raw, str) or not dr_raw.strip():
    sys.exit("ERROR: --auth-record claim_custody_authority missing non-empty durable_root")
dr_p = pathlib.Path(dr_raw)
if not dr_p.is_absolute() or ".." in dr_p.parts or dr_p.name != exp_claim_dir:
    sys.exit(f"ERROR: --auth-record claim_custody_authority.durable_root={dr_raw!r} must be canonical absolute path ending with {exp_claim_dir!r}")
dr_res = dr_p.resolve()
if dr_res.is_relative_to(repo_dir) or repo_dir.is_relative_to(dr_res):
    sys.exit(f"ERROR: --auth-record claim_custody_authority.durable_root={dr_raw!r} must lie strictly outside repo_dir {repo_dir}")
eh_raw = custody.get("execution_host")
if not isinstance(eh_raw, str) or not host_re.match(eh_raw):
    sys.exit(f"ERROR: --auth-record invalid claim_custody_authority.execution_host={eh_raw!r}")
exp_host = vm_name if mode_val == "gcp-spot" else socket.gethostname()
if exp_host and eh_raw != exp_host:
    sys.exit(f"ERROR: --auth-record claim_custody_authority.execution_host={eh_raw!r} != target host {exp_host!r}")
cm_raw = custody.get("continuity_mode")
if not isinstance(cm_raw, str) or cm_raw not in continuity_allow:
    sys.exit(f"ERROR: --auth-record claim_custody_authority.continuity_mode={cm_raw!r} not in {sorted(continuity_allow)}")

# ASTRA11-M1-C2-P0-10 + HG11-P5-P1-02: Bind --pull-claim-src / --workdir strictly to authorized durable_root!
if mode_val == "gcp-spot":
    if dry_run_flag == 0 and cm_raw == "pull_and_verify_sha256_before_stop" and (not claim_src or not claim_dst):
        sys.exit("ERROR: --auth-record continuity_mode='pull_and_verify_sha256_before_stop' requires --pull-claim-src and --pull-claim-dst on live gcp-spot launches")
    if workdir_arg and not workdir_arg.startswith("~"):
        wd_sib = (pathlib.Path(workdir_arg).resolve().parent / exp_claim_dir).resolve()
        if wd_sib != dr_res:
            sys.exit(
                f"ERROR: --workdir sibling claim root ({wd_sib}) != authorized claim_custody_authority.durable_root ({dr_res})"
            )
    if claim_src:
        cs_pure = pathlib.PurePosixPath(claim_src)
        if ".." in cs_pure.parts or cs_pure.name != exp_claim_dir:
            sys.exit(f"ERROR: --pull-claim-src={claim_src!r} must be canonical path ending with {exp_claim_dir!r}")
        cs_is_tilde = claim_src.startswith("~")
        wd_is_tilde = bool(workdir_arg) and workdir_arg.startswith("~")
        if workdir_arg and (cs_is_tilde != wd_is_tilde):
            sys.exit(
                f"ERROR: Mixed '~' and absolute paths between --workdir={workdir_arg!r} and --pull-claim-src={claim_src!r} "
                "cannot be verified locally against authorized claim_custody_authority.durable_root"
            )
        if not cs_is_tilde:
            cs_res = pathlib.Path(claim_src).resolve()
            if cs_res != dr_res:
                sys.exit(
                    f"ERROR: --pull-claim-src={str(cs_res)!r} != authorized claim_custody_authority.durable_root={str(dr_res)!r}"
                )
        elif wd_is_tilde:
            wd_pure = pathlib.PurePosixPath(workdir_arg)
            if ".." in wd_pure.parts or cs_pure.parent != wd_pure.parent:
                sys.exit(
                    f"ERROR: --pull-claim-src={claim_src!r} must be the exact sibling {exp_claim_dir!r} of --workdir={workdir_arg!r}"
                )
elif mode_val == "local":
    local_sib = (repo_dir.parent / exp_claim_dir).resolve()
    if dr_res != local_sib:
        sys.exit(
            f"ERROR: local repo sibling claim root ({local_sib}) != authorized claim_custody_authority.durable_root ({dr_res})"
        )

if rec.get("coordinator_authorization") != "[UNSEAL_AUTHORIZED]":
    sys.exit("ERROR: --auth-record missing coordinator_authorization='[UNSEAL_AUTHORIZED]'")

def _parse_utc(raw, name):
    if not isinstance(raw, str) or not utc_re.match(raw):
        sys.exit(f"ERROR: --auth-record invalid canonical RFC-3339 UTC {name}={raw!r}")
    try:
        d = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        sys.exit(f"ERROR: --auth-record invalid {name}={raw!r}")
    if d.tzinfo is None:
        sys.exit(f"ERROR: --auth-record naive timestamp {name}={raw!r}")
    return d.astimezone(dt.timezone.utc)

auth_dt = _parse_utc(rec.get("authorized_utc"), "authorized_utc")
exp_dt = _parse_utc(rec.get("expires_utc"), "expires_utc")
now_dt = dt.datetime.now(dt.timezone.utc)
if auth_dt >= exp_dt:
    sys.exit("ERROR: --auth-record authorized_utc must be strictly earlier than expires_utc")
if auth_dt > now_dt:
    sys.exit(f"ERROR: --auth-record not yet valid: authorized_utc={rec.get('authorized_utc')!r} is in the future")
if exp_dt <= now_dt:
    sys.exit(f"ERROR: --auth-record expired at {rec.get('expires_utc')!r}")
print(f"[launch_sweep] Authorization record verified: r{rnd} {rec['milestone']} head={rec['execution_head'][:12]} oci={rec['oci_tree_sha1'][:12]} host={eh_raw}")
PY
}

AUTH_DURABLE_ROOT=""
if [[ -n "$AUTH_RECORD" ]]; then
  validate_auth_record "$AUTH_RECORD" "$EXPECTED_GIT_HEAD" "$EXPECTED_OCI_TREE" "$REPO" "$MODE" "$VM" "$ROUND_NUM" "$PULL_CLAIM_SRC" "$PULL_CLAIM_DST" "$WORKDIR" "$CMD" "$DRY_RUN"
  # HG11-P3-P1-01 + ASTRA11-M1-C2-P0-10: Backfill EXPECTED_GIT_HEAD, EXPECTED_OCI_TREE, and
  # AUTH_DURABLE_ROOT from authenticated --auth-record so remote/local execution ALWAYS enforces them!
  AUTH_BACKFILL="$(PYTHONDONTWRITEBYTECODE=1 python3 -B -c 'import json, pathlib, sys; d = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")); print(d["execution_head"]); print(d["oci_tree_sha1"]); print(str(pathlib.Path(d["claim_custody_authority"]["durable_root"]).resolve()))' "$AUTH_RECORD")"
  AUTH_HEAD_VAL="$(printf '%s\n' "$AUTH_BACKFILL" | sed -n '1p')"
  AUTH_OCI_VAL="$(printf '%s\n' "$AUTH_BACKFILL" | sed -n '2p')"
  AUTH_DURABLE_ROOT="$(printf '%s\n' "$AUTH_BACKFILL" | sed -n '3p')"
  if [[ -z "$EXPECTED_GIT_HEAD" ]]; then
    EXPECTED_GIT_HEAD="$AUTH_HEAD_VAL"
  fi
  if [[ -z "$EXPECTED_OCI_TREE" ]]; then
    EXPECTED_OCI_TREE="$AUTH_OCI_VAL"
  fi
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

  # ASTRA11-M1-C2-P0-10 (Cycle 4): Enforce remote WORKDIR sibling vs authorized durable_root
  # BEFORE custody trap and BEFORE workload execution across ALL accepted continuity modes
  # (pull_and_verify_sha256_before_stop, single_host_durable_claim, AND relocated_authenticated_claim),
  # even when --pull-claim-src is omitted!
  if [[ -n "$AUTH_DURABLE_ROOT" ]]; then
    cat <<EOF
AUTH_DURABLE_ROOT_EXPECTED=$(printf '%q' "$AUTH_DURABLE_ROOT")
EOF
    cat <<'AUTHDIRCHECK'
PYTHONDONTWRITEBYTECODE=1 python3 -B - "$WORKDIR_RESOLVED" "$AUTH_DURABLE_ROOT_EXPECTED" <<'PY'
import pathlib, sys
wd = pathlib.Path(sys.argv[1]).expanduser().resolve()
auth_p = pathlib.Path(sys.argv[2]).resolve()
exp_sib = (wd.parent / auth_p.name).resolve()
if exp_sib != auth_p:
    sys.exit(f"ERROR: Remote WORKDIR sibling claim root ({exp_sib}) != authorized durable_root ({auth_p})")
PY
AUTHDIRCHECK
  fi

  # ASTRA11-M1-P1-06 + C2-P0-10: Register remote SHA-256 custody manifest generator on EXIT trap
  # AND verify remote claim source matches exact workdir sibling & authorized durable_root BEFORE
  # running workload!
  if [[ -n "$PULL_SRC" || -n "$PULL_CLAIM_SRC" ]]; then
    cat <<EOF

MANIFEST_OUT="\$HOME/${REMOTE_MANIFEST}"
PULL_OUT_DIR=""
PULL_CLAIM_DIR=""
AUTH_DURABLE_ROOT_EXPECTED=$(printf '%q' "$AUTH_DURABLE_ROOT")
EOF
    if [[ -n "$PULL_SRC" ]]; then
      echo "PULL_OUT_DIR=${PULL_SRC_EXPR}"
    fi
    if [[ -n "$PULL_CLAIM_SRC" ]]; then
      echo "PULL_CLAIM_DIR=${PULL_CLAIM_SRC_EXPR}"
      cat <<'CLAIMCHECK'
PYTHONDONTWRITEBYTECODE=1 python3 -B - "$WORKDIR_RESOLVED" "$PULL_CLAIM_DIR" "$AUTH_DURABLE_ROOT_EXPECTED" <<'PY'
import pathlib, sys
wd = pathlib.Path(sys.argv[1]).expanduser().resolve()
claim_dir = pathlib.Path(sys.argv[2]).expanduser().resolve()
auth_dr = sys.argv[3]
exp_sib = (wd.parent / claim_dir.name).resolve()
if claim_dir != exp_sib:
    sys.exit(f"ERROR: Remote --pull-claim-src ({claim_dir}) is not the exact sibling of WORKDIR ({wd})")
if auth_dr:
    auth_p = pathlib.Path(auth_dr).resolve()
    if claim_dir != auth_p:
        sys.exit(f"ERROR: Remote --pull-claim-src ({claim_dir}) != authorized durable_root ({auth_p})")
PY
CLAIMCHECK
    fi
    cat <<'PYBLOCK'
MANIFEST_WRITTEN=0
write_remote_custody_manifest() {
  local workload_rc=$?
  if [[ "$MANIFEST_WRITTEN" -eq 1 ]]; then
    exit "$workload_rc"
  fi
  MANIFEST_WRITTEN=1
  set +e
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "$MANIFEST_OUT" "$PULL_OUT_DIR" "$PULL_CLAIM_DIR" "$workload_rc" <<'PY'
import hashlib, json, pathlib, sys
manifest_out = pathlib.Path(sys.argv[1])
targets = [("output", sys.argv[2]), ("claim", sys.argv[3])]
workload_rc = int(sys.argv[4])
payload = {
    "schema_version": "sweep_custody_manifest_v1",
    "workload_exit_code": workload_rc,
    "roots": {},
    "missing_or_empty_roots": [],
}
for label, raw in targets:
    if not raw:
        continue
    root = pathlib.Path(raw).expanduser().resolve()
    if not root.is_dir():
        if workload_rc == 0:
            sys.exit(f"ERROR: Expected custody directory missing on remote host ({label}): {root}")
        payload["missing_or_empty_roots"].append(label)
        continue
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            sys.exit(f"ERROR: Unexpected symlink inside remote custody directory ({label}): {p}")
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            files[rel] = {
                "size": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
    if not files:
        if workload_rc == 0:
            sys.exit(f"ERROR: Remote custody directory is empty ({label}): {root}")
        payload["missing_or_empty_roots"].append(label)
        continue
    payload["roots"][label] = {
        "root_basename": root.name,
        "resolved_path": str(root),
        "file_count": len(files),
        "files": files,
    }
tmp = manifest_out.with_suffix(".json.tmp")
tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
tmp.replace(manifest_out)
PY
  local man_rc=$?
  if [[ "$workload_rc" -eq 0 && "$man_rc" -ne 0 ]]; then
    exit "$man_rc"
  fi
  exit "$workload_rc"
}
trap write_remote_custody_manifest EXIT
PYBLOCK
  fi

  # ASTRA11-M1-P1-06: Always execute workload in a child `bash -c` process so shell `exec`
  # inside CMD can ONLY replace the child process and NEVER destroys our supervisory EXIT trap!
  if [[ "$MAX_RUNTIME_SEC" -gt 0 ]]; then
    cat <<EOF
# Independent VM-side deadline guard (child process preserves supervisory EXIT trap even under exec!).
WORKLOAD_RC=0
timeout --signal=TERM --kill-after=30 ${MAX_RUNTIME_SEC} bash -c $(printf '%q' "$CMD") || WORKLOAD_RC=\$?
exit "\$WORKLOAD_RC"
EOF
  else
    cat <<EOF
# Child supervisory boundary: shell \`exec\` in workload cannot destroy remote EXIT custody trap!
WORKLOAD_RC=0
bash -c $(printf '%q' "$CMD") || WORKLOAD_RC=\$?
exit "\$WORKLOAD_RC"
EOF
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
import json, math, pathlib, sys
p = pathlib.Path(sys.argv[1])
expected_status = sys.argv[2]
raw = p.read_text(encoding="utf-8")
def _no_const(tok):
    raise ValueError(f"Non-standard JSON constant {tok!r}")
def _no_inf(tok):
    v = float(tok)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite JSON float {tok!r}")
    return v
def _no_dups(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key {k!r}")
        out[k] = v
    return out
doc = json.loads(raw, parse_constant=_no_const, parse_float=_no_inf, object_pairs_hook=_no_dups)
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
REMOTE_RC=0
"${CMD_SSH_RUN[@]}" || REMOTE_RC=$?
if [[ "$REMOTE_RC" -ne 0 ]]; then
  echo "[launch_sweep] Remote workload exited nonzero (rc=$REMOTE_RC); recovering custody artifacts BEFORE stopping VM..." >&2
fi

verify_and_promote_local_custody() {
  local manifest_file="$1"
  local out_stage="$2"
  local out_dst="$3"
  local claim_stage="$4"
  local claim_dst="$5"
  local retained_manifest="$6"
  local remote_rc="$7"
  local auth_durable_root="$8"
  PYTHONDONTWRITEBYTECODE=1 python3 -B - "$manifest_file" "$out_stage" "$out_dst" "$claim_stage" "$claim_dst" "$retained_manifest" "$remote_rc" "$auth_durable_root" <<'PY'
import hashlib, json, math, os, pathlib, posixpath, shutil, sys

manifest_path = pathlib.Path(sys.argv[1])
targets = [
    ("output", sys.argv[2], sys.argv[3]),
    ("claim", sys.argv[4], sys.argv[5]),
]
retained_path = pathlib.Path(sys.argv[6]) if sys.argv[6] else None
remote_rc = int(sys.argv[7])
auth_durable_root = sys.argv[8]

def _strict_loads(text):
    def _no_const(tok):
        raise ValueError(f"Non-standard JSON constant {tok!r}")
    def _no_inf(tok):
        v = float(tok)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite JSON float {tok!r}")
        return v
    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, parse_constant=_no_const, parse_float=_no_inf, object_pairs_hook=_no_dups)

if not manifest_path.is_file():
    sys.exit(f"ERROR: Custody manifest not recovered locally: {manifest_path}")
try:
    manifest = _strict_loads(manifest_path.read_text(encoding="utf-8"))
except Exception as exc:
    sys.exit(f"ERROR: Malformed strict RFC-8259 custody manifest: {exc}")
if not isinstance(manifest, dict) or manifest.get("schema_version") != "sweep_custody_manifest_v1":
    sys.exit("ERROR: Invalid custody manifest schema_version")
roots = manifest.get("roots")
missing_or_empty = set(manifest.get("missing_or_empty_roots") or [])
if not isinstance(roots, dict):
    sys.exit("ERROR: Custody manifest missing roots mapping")
if remote_rc == 0 and not roots:
    sys.exit("ERROR: Custody manifest contains 0 verified roots")

verified_promotions = []
for label, stage_raw, dst_raw in targets:
    if not dst_raw:
        continue
    if label not in roots:
        if remote_rc != 0 and label in missing_or_empty:
            print(f"[launch_sweep] Remote custody root {label!r} was absent/empty on nonzero exit (rc={remote_rc}); nothing to promote.")
            continue
        sys.exit(f"ERROR: Requested custody root {label!r} absent from remote manifest")
    spec = roots[label]
    if not isinstance(spec, dict):
        sys.exit(f"ERROR: Malformed manifest spec for custody root {label!r}")
    files = spec.get("files") or {}
    if not isinstance(files, dict) or not files:
        sys.exit(f"ERROR: Zero files recorded for custody root {label!r}")
    if spec.get("file_count") != len(files):
        sys.exit(f"ERROR: Manifest file_count mismatch for {label!r}")
    if label == "claim" and auth_durable_root:
        rem_res = spec.get("resolved_path")
        if not isinstance(rem_res, str) or not rem_res.strip() or not os.path.isabs(rem_res):
            sys.exit("ERROR: Custody manifest claim root missing required absolute resolved_path for authorized durable_root verification")
        if posixpath.normpath(rem_res) != posixpath.normpath(auth_durable_root):
            sys.exit(
                f"ERROR: Custody manifest claim resolved_path ({rem_res}) != authorized durable_root ({auth_durable_root})"
            )

    stage = pathlib.Path(stage_raw).resolve()
    if not stage.is_dir():
        sys.exit(f"ERROR: Staging directory missing for {label!r}: {stage}")
    base_name = str(spec.get("root_basename") or "")
    # gcloud compute scp --recurse into existing staging dir creates stage/<basename>/... (exact single child),
    # or stage/... directly. Reject any sibling files smuggled alongside stage/<basename>!
    stage_entries = sorted(p.name for p in stage.iterdir())
    if (
        base_name
        and stage_entries == [base_name]
        and (stage / base_name).is_dir()
        and not (stage / base_name).is_symlink()
    ):
        cand_root = stage / base_name
    else:
        cand_root = stage

    # ASTRA11-M1-P0-09: Enforce EXACT transferred inventory set equality (reject ANY extra unmanifested file or symlink!)
    actual_relpaths = []
    symlinks = []
    for p in sorted(cand_root.rglob("*")):
        if p.is_symlink():
            symlinks.append(p.relative_to(cand_root).as_posix())
        elif p.is_file():
            actual_relpaths.append(p.relative_to(cand_root).as_posix())
    if symlinks:
        sys.exit(f"ERROR: Custody verification FAILED for {label!r}: unexpected symlink(s) {symlinks[:5]}")

    expected_relpaths = set(files.keys())
    actual_set = set(actual_relpaths)
    extra = sorted(actual_set - expected_relpaths)
    missing = sorted(expected_relpaths - actual_set)
    if extra or missing:
        sys.exit(
            f"ERROR: Custody inventory mismatch for {label!r}: "
            f"missing={len(missing)} ({missing[:5]}), extra_unmanifested={len(extra)} ({extra[:5]})"
        )

    bad_hash = []
    for rel, meta in files.items():
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str) or type(meta.get("size")) is not int:
            sys.exit(f"ERROR: Malformed manifest entry for {label!r}:{rel!r}")
        fp = cand_root / rel
        raw_b = fp.read_bytes()
        if len(raw_b) != meta["size"]:
            bad_hash.append((rel, f"size={len(raw_b)}", f"expected={meta['size']}"))
            continue
        actual = hashlib.sha256(raw_b).hexdigest()
        if actual != meta["sha256"]:
            bad_hash.append((rel, actual, meta["sha256"]))
    if bad_hash:
        sys.exit(f"ERROR: Custody SHA-256/size verification FAILED for {label!r}: {bad_hash[:5]}")

    dst = pathlib.Path(dst_raw).resolve()
    if dst.exists():
        if not dst.is_dir() or len(os.listdir(dst)) > 0:
            sys.exit(f"ERROR: Final destination for {label!r} is not empty: {dst}")
    verified_promotions.append((label, cand_root, dst, len(files)))

# Promote strictly AFTER all requested custody roots pass 100% SHA-256 + exact inventory verification!
for label, verified_root, dst, n_files in verified_promotions:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.rmdir()
    shutil.move(str(verified_root), str(dst))
    print(f"[launch_sweep] Custody VERIFIED & PROMOTED ({label}): {n_files} file(s) SHA-256 + exact inventory matched at {dst}")

if retained_path is not None:
    retained_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(manifest_path), str(retained_path))
    print(f"[launch_sweep] Custody manifest retained at {retained_path}")
PY
}

CUSTODY_PULL_FAIL=0
if [[ -n "$PULL_SRC" ]]; then
  echo "[launch_sweep] Pulling output artifacts from ${VM}:${PULL_SRC} into fresh staging ${PULL_STAGE}..."
  mkdir -p "$PULL_STAGE"
  if ! gcloud compute scp --recurse "${VM}:${PULL_SRC}" "$PULL_STAGE" "--zone=$ZONE" "--project=$PROJECT"; then
    echo "ERROR: Failed pulling output artifacts from ${VM}:${PULL_SRC}!" >&2
    if [[ "$REMOTE_RC" -eq 0 ]]; then
      exit 87
    fi
    CUSTODY_PULL_FAIL=1
  fi
fi

if [[ -n "$PULL_CLAIM_SRC" ]]; then
  echo "[launch_sweep] Pulling external claim/ledger archive from ${VM}:${PULL_CLAIM_SRC} into fresh staging ${PULL_CLAIM_STAGE}..."
  mkdir -p "$PULL_CLAIM_STAGE"
  if ! gcloud compute scp --recurse "${VM}:${PULL_CLAIM_SRC}" "$PULL_CLAIM_STAGE" "--zone=$ZONE" "--project=$PROJECT"; then
    echo "ERROR: Failed pulling external claim/ledger archive from ${VM}:${PULL_CLAIM_SRC}!" >&2
    if [[ "$REMOTE_RC" -eq 0 ]]; then
      exit 87
    fi
    CUSTODY_PULL_FAIL=1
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
  if ! "${CMD_SCP_MANIFEST[@]}" || ! verify_and_promote_local_custody "$LOCAL_MANIFEST" "$PULL_STAGE" "$PULL_DST" "$PULL_CLAIM_STAGE" "$PULL_CLAIM_DST" "$RETAINED_MANIFEST" "$REMOTE_RC" "$AUTH_DURABLE_ROOT"; then
    echo "ERROR: Artifact/claim custody verification FAILED! Stopping VM (boot disk preserved for recovery)." >&2
    exit 87
  fi
fi

if [[ "$REMOTE_RC" -ne 0 ]]; then
  echo "[launch_sweep] Partial custody recovered & verified cleanly; exiting with remote workload rc=$REMOTE_RC." >&2
  exit "$REMOTE_RC"
fi
if [[ "$CUSTODY_PULL_FAIL" -ne 0 ]]; then
  exit 87
fi

echo "[launch_sweep] Sweep and custody verification finished cleanly."
