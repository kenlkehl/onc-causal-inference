# Compute Execution Playbook: Local Burst, GCP Spot, Parser-Verified CLIs & Custody Continuity

Reference companion to [SKILL.md](../SKILL.md). Both local multi-CPU/GPU burst and GCP Spot VM execution are first-class paths, automated via [launch_sweep.sh](../scripts/launch_sweep.sh).

---

## 1. Universal Reproducibility & Hygiene Rules

1. **Actively set (overwrite, never `setdefault`) deterministic offline & single-thread env vars** before importing numerical/ML libraries:
   ```bash
   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
          NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
          RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
          HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 \
          PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
   ```
2. **One parallelism axis at a time:** NEVER nest study workers × `n_fold_jobs=5`.
   - Multi-study sweeps, Probe 6, & authoritative prior-dev diagnostics: `n_fold_jobs=1` + parallel study workers.
   - Single-study local debugging only: 1 study process + `n_fold_jobs=5`.
3. **CPU-locked authoritative execution (`CUDA_VISIBLE_DEVICES=""`, `neural_device="cpu"`):** Mandatory for Gate-6 invariance probes, query-batch independence, authoritative M3 prior-`*_dev` regression, and one-shot blind `adv_rN_sealed` evaluation. Optional GPU acceleration (`neural_device="cuda"`) is permitted ONLY for fast M2 local dev ablations.
4. **Drained endpoint ban:** Strict ZERO traffic to drained hosts such as `sn4622130540`.
5. **Storage & host distinction:** Local compute host (`kehl-lab`, 16 logical threads, 376 GiB RAM, 2× RTX A6000) mounts persistent NFS storage from `camus` at **`/data1`** (~1.8 TiB free). Local root disk (`/tmp`) has historically hovered near ~98% utilization — ALWAYS write artifacts, checkpoints, and launcher staging files to `/data1`, never `/tmp`.

---

## 2. Parser-Verified CLI Command Specifications

Every command below matches the repository's actual `argparse` interfaces (`run_r10_dev_sweep.py`, `run_prior_dev_regression.py`, `run_r10_sealed_eval.py`):

| Workflow | Script | Output Arg | Worker Arg | Key Required Flags |
|---|---|---|---|---|
| Dev baselines & candidate sweep | `scripts/swarm/run_r10_dev_sweep.py` | `--output-dir` | `--workers` | `--variant {v35_base,round9_unified,round10_unified}`, `--baseline-dir`, `--r9-baseline-dir` |
| Mandatory prior-`*_dev` diagnostic | `.agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py` | `--out-dir` | `--workers` | `--mode authoritative`, `--repo`, `--round 10`, `--models V35_BASE,round9_unified,round10_unified` |
| One-shot blind sealed eval | `scripts/swarm/run_r10_sealed_eval.py` | `--output-dir` | `--n-workers` | `--confirm-sealed-unseal`, `--expected-git-head <40-hex>`, `--run-gate6-probes` |
| Authoritative offline verify | `scripts/swarm/run_r10_sealed_eval.py` | `--output-dir` | N/A | `--verify-only`, `--expected-git-head`, `--expected-commitments-sha256`, `--expected-claim-sha256`, `--expected-gate6-sha256`, `--report-out` |

### 2.1 Paired M2 Dev Baselines & Candidate Sweep (Local Burst)
```bash
# 1. Paired V35_BASE baseline on adv_r10_dev (M1 dev lock commit)
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode local \
  --repo /data1/ken/pcori_dev/r10-freeze \
  --expected-git-head <M1_DEV_LOCK_SHA> \
  --command "~/thisenv/bin/python scripts/swarm/run_r10_dev_sweep.py --variant v35_base --output-dir /data1/ken/pcori_dev/r10_dev_v35_base --workers 12"

# 2. Paired round9_unified baseline on adv_r10_dev (M1 dev lock commit)
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode local \
  --repo /data1/ken/pcori_dev/r10-freeze \
  --expected-git-head <M1_DEV_LOCK_SHA> \
  --command "~/thisenv/bin/python scripts/swarm/run_r10_dev_sweep.py --variant round9_unified --output-dir /data1/ken/pcori_dev/r10_dev_round9 --workers 12"

# 3. Candidate round10_unified sweep scored against BOTH paired baselines
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode local \
  --repo /data1/ken/pcori_dev/r10-freeze \
  --expected-git-head <CAND_SHA> \
  --command "~/thisenv/bin/python scripts/swarm/run_r10_dev_sweep.py --variant round10_unified --output-dir /data1/ken/pcori_dev/r10_dev_cand --baseline-dir /data1/ken/pcori_dev/r10_dev_v35_base --r9-baseline-dir /data1/ken/pcori_dev/r10_dev_round9 --workers 12 --run-gate6-probes"
```

### 2.2 Mandatory M3 Prior-`*_dev` Diagnostic (Local Burst)
```bash
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode local \
  --repo /data1/ken/pcori_dev/r10-freeze \
  --expected-git-head <EXEC_HEAD> \
  --expected-oci-tree <OCI_TREE_SHA1> \
  --command "~/thisenv/bin/python .agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py --mode authoritative --repo /data1/ken/pcori_dev/r10-freeze --round 10 --models V35_BASE,round9_unified,round10_unified --workers 12 --out-dir /data1/ken/pcori_dev/r10_prior_dev_m3"
```

---

## 3. GCP Spot VM Lifecycle, Sync, Preemption Recovery & Custody Verification

> **Dated capacity & price estimates (`2026-12-25`):** `oci-r9-spot-cpu` (`c3-highcpu-176`, 176 vCPU, 352 GiB RAM, `us-central1-a`, project `profile-notes`, est. ~$2.65/hr Spot; `--workers 160` / `--n-workers 160`) and optional GPU Spot alternatives (`g4-standard-96`/`192`) vary dynamically by zone and supply. Always record actual wall-time and VM status timestamps rather than assuming fixed rates. Never touch unrelated running VMs in `profile-notes`.

### 3.1 Pre-Launch Synchronization & Environment Parity Preflight
Before launching any authoritative remote sweep on a Spot VM, verify:
1. **Exact Git commit & full history:** Remote repo is clean (`git status --porcelain --ignored` = `0` bytes), checked out at exact `<EXEC_HEAD>`, with `<FROZEN_EST_SHA>` AND archival Round 9 baseline commit (`5a8fd5769d97db9aac069d4461b56c88ae3bd84b`) present in remote Git history (never a shallow clone lacking archival objects!).
2. **Environment & encoder parity:** Remote `~/thisenv/bin/python` matches Python `3.13.x` and package lock, AND remote TinyOncBERT weights (`a7c69f15...`), tokenizer bundle (`34a7a2a4...`), and `tokenizer.json` (`9355eae8...`) match pinned SHA-256 commitments.
3. **Exclusive VM ownership:** `launch_sweep.sh` queries initial VM state BEFORE calling `instances start` and **refuses** to hijack an already-`RUNNING` VM.
4. **Independent lifetime safety ceiling:** Pass `--max-runtime-sec <sec>` (e.g. `7200` for 2 h) so the remote static script runs under a bounded deadline and triggers OS self-shutdown even if the invoking workstation drops offline and its local `EXIT` trap cannot run.

### 3.2 Authenticated One-Shot Blind Sealed Launch (GCP Spot)
```bash
# Preview exact argument arrays (generated from the same command builders as live execution):
.agents/skills/causal-round-iteration/scripts/launch_sweep.sh \
  --mode gcp-spot \
  --vm oci-r9-spot-cpu \
  --zone us-central1-a \
  --project profile-notes \
  --workdir '~/onc-causal-inference-swarm-lab' \
  --auth-record /data1/ken/pcori_dev/r10_authorization_m4.json \
  --expected-git-head <EXEC_HEAD> \
  --expected-oci-tree <OCI_TREE_SHA1> \
  --max-runtime-sec 7200 \
  --pull-src '~/onc-causal-inference-swarm-lab/r10_sealed_out' \
  --pull-dst /data1/ken/pcori_dev/r10_sealed_out \
  --pull-claim-src '~/.r10_sealed_one_shot_claims' \
  --pull-claim-dst /data1/ken/pcori_dev/.r10_sealed_one_shot_claims \
  --command "~/thisenv/bin/python scripts/swarm/run_r10_sealed_eval.py --confirm-sealed-unseal --expected-git-head <EXEC_HEAD> --output-dir r10_sealed_out --n-workers 160 --run-gate6-probes" \
  --dry-run
```
*(Note: When `REPO_ROOT` on the VM is `~/onc-causal-inference-swarm-lab`, `REPO_ROOT.parent / ".r10_sealed_one_shot_claims"` resolves to `~/.r10_sealed_one_shot_claims`. Pulling to `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims` places the recovered claim & ledger directly at the single canonical durable authority beside `/data1/ken/pcori_dev/r10-freeze`, AND `launch_sweep.sh` unwraps recursive transfer nesting so `--pull-dst` directly contains `emission_commitments.jsonl`, `predictions/`, `jobs/`, `scorecard.json`, and `one_shot_execution_claim.json` matching `--verify-only --output-dir /data1/ken/pcori_dev/r10_sealed_out` verbatim!)*

### 3.3 Pre-Shutdown Custody Verification & Failure / Preemption Recovery State Machine
1. **Remote Custody Manifest:** Before returning, the static launcher hashes EVERY file inside `--pull-src` (`predictions/*.npz`, `jobs/*.json`, `emission_commitments.jsonl`, `scorecard.json`, `gate6_probes.json`, `one_shot_execution_claim.json`) AND `--pull-claim-src` (`adv_r10_sealed.claim.json`, `adv_r10_sealed.completed_jobs.jsonl`, `adv_r10_sealed.ledger_head.json`) into a run-specific SHA-256 custody manifest.
2. **Fresh-Staging Authenticated Pull (Zero Stale-File Acceptance, Zero Double Nesting):** `launch_sweep.sh` requires `--pull-dst` and `--pull-claim-dst` to be non-existent or empty (refusing pre-populated destinations so stale local files can never pass custody!), pulls into a fresh per-run staging directory, verifies `>= 1` delivered file and 100% SHA-256 match against the remote custody manifest, promotes the exact unwrapped root cleanly into `--pull-dst` / `--pull-claim-dst`, and retains `<dst>.custody_manifest_<run_id>.json` for audit provenance. Any missing file or digest mismatch stops compute (preserving the VM's persistent boot disk for recovery!) and exits **`87`**.
3. **Guaranteed Terminal Shutdown:** Before starting, `launch_sweep.sh` requires initial VM status to equal exact **`TERMINATED`** (refusing `RUNNING`, `STOPPING`, `STAGING`, `PROVISIONING`, or `UNKNOWN` with exit **`85`**!). The `EXIT`/`INT`/`TERM` trap is armed **BEFORE** `gcloud compute instances start` (reconciling partial starts!), performs bounded stop retries, and polls `gcloud compute instances describe --format="value(status)"` until exact **`TERMINATED`** (rejecting any non-`TERMINATED` final status with exit **`86`** + escalation banner).
4. **Spot Preemption Recovery (Claim-Aware):**
   - If Spot preempts mid-run: do **NOT** start a fresh run or delete the external claim!
   - Inspect the recovered `<suite>.claim.json` (accepting `"in_progress"` or `"interrupted"` claim states per `run_r10_sealed_eval.py:7633-7646`) and `<suite>.ledger_head.json` on persistent disk.
   - Re-launch ONLY on the identical `<EXEC_HEAD>` / `<OCI_TREE_SHA1>` and original output directory with explicit `--resume-interrupted-run` so `run_r10_sealed_eval.py` verifies bit-identical provenance & ledger continuity and completes remaining jobs without violating one-shot custody.
5. **Post-Run Verification:**
   ```bash
   # Confirm zero stray running VMs:
   gcloud compute instances list --project=profile-notes --filter="status=RUNNING"

   # Authoritative offline read-only verification (assert authoritative_sealed_verified == True,
   # one_shot_claim_independently_anchored == True, and external_ledger_verified == True!):
   PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python scripts/swarm/run_r10_sealed_eval.py \
     --verify-only \
     --output-dir /data1/ken/pcori_dev/r10_sealed_out \
     --expected-git-head <EXEC_HEAD> \
     --expected-commitments-sha256 <COMMITMENTS_SHA256> \
     --expected-claim-sha256 <CLAIM_SHA256> \
     --expected-gate6-sha256 <GATE6_SHA256> \
     --report-out /data1/ken/pcori_dev/r10_sealed_verification_report.json
   ```
