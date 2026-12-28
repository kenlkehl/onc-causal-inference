---
name: causal-round-iteration
description: >-
  End-to-end 5-milestone runbook for starting, running, auditing, freezing,
  evaluating, or wrapping up an adversarial causal inference iteration round
  in this repository. Use when launching a new round (e.g., Round 10, Round 11),
  locking disjoint dev/sealed benchmarks, coordinating parallel track worktrees,
  running pre-freeze prior-dev backward regression and hygiene checks, executing
  one-shot blind sealed evaluation, retiring a consumed sealed suite, or
  authoring the final naive-reader technical report.
---

# Adversarial Causal Inference Round Iteration Runbook

Execute each adversarial causal inference round (`R<N>`) through five gated milestones, maintaining strict blind-evaluation integrity, bounded external audit loops, and zero idle cloud burn.

## Swarm & Role Topology

Spawn **fresh agents per round** (never carry stale round context across rounds; **never add a narrator**):

| Role | Responsibility | Workspace Mode |
|---|---|---|
| `theorist` | Statistical theory notes, failure-mode analysis, identifiability & calibration math | Read-only / docs |
| `adversary` | Strictly disjoint `adv_rN_dev` + `adv_rN_sealed` DGP generator, manifest, protocol, unit tests | Isolated branch worktree (`rN-adv`) |
| `honesty` | Standing `[VETO/HOLD]` governance, leakage/secrecy firewall, SHA-256 lock ledger | Read-only on code + owns `honesty_rN.md` |
| `auditor` | Deep internal code, statistical, and harness audits (M1, M2, M3, M4) | Read-only on code + owns `internal_audit_*.md` |
| `astra-bridge` | Independent external audit relay via `codex exec` against read-only freeze worktree | Read-only (`rN-freeze`) |
| `impl-*` (2–3 tracks) | Parallel pipeline tracks (e.g., RIC/numeric, support/bounds, CATE/calibration) | Isolated branch worktrees (`rN-impl-a/b/c`) |
| `compute` / coordinator | Dev sweeps (`camus` burst or GCP Spot), integration merges, freeze worktree refresh, sealed execution | Integration / Spot |

---

## Milestone 1 — Benchmark, Protocol & Lock

1. **Design strictly disjoint suites (`adv_rN_dev` + `adv_rN_sealed`):**
   - Target genuine blind-sealed failure modes from prior rounds without reusing any prior RNG roots, lexicons, 4-grams, clinical codes, or SI unit pairs.
   - Establish **dual paired baselines**: `V35_BASE` (`UnifiedCausalPipelineV35()`) AND the frozen prior round champion (e.g., `UnifiedCausalPipelineV35.round9_unified()`), both cryptographically anchored to their archival `oci/` tree and default config digests.
2. **Lock adjudicator, firewall & protocol:**
   - Register 100% of new DGP module names, law IDs, private helpers, lexicons, and oracle metadata keys in `benchmarks/swarm_bench_v1/anti_cheating.py`.
   - Confirm all prior sealed suites remain permanently locked in `RETIRED_CONSUMED_SEALED_SUITES` (`scripts/swarm/run_sealed_eval.py`) with `ACTIVE_FRESH_SEALED_SUITES == frozenset()`.
   - Freeze `protocol_rN.md`, `dgp_manifest_rN.md` (dev catalog + hashes ONLY — zero sealed specifics), `run_rN_dev_sweep.py`, and fail-closed `run_rN_sealed_eval.py`.
3. **Run Hygiene & M1 Audits (2-Cycle External Astra Cap):**
   - Refresh spotless detached freeze worktree (`rN-freeze`) and run [check_round_hygiene.py](./scripts/check_round_hygiene.py) with Python 3.13 (`~/thisenv/bin/python --require-py313`).
   - Run internal audits (`honesty`, `auditor`) and External Astra Audit #1 (`astra-bridge`) per [audit-and-anti-cheating.md](./references/audit-and-anti-cheating.md).
   - **Hard cap of 2 automated External Astra audit cycles per milestone.** If any P0/P1 defect remains open after cycle 2, **stop automated re-audits** and escalate concisely to the user with concrete options (e.g., scoped dev-only unlock while sealed-runner hardening finishes separately, narrow fix pass, or scope cut).
   - **Disclosed Dev-Only Unlock (allowed exception):** If `adv_rN_dev`, `protocol_rN.md`, `anti_cheating.py`, and `run_rN_dev_sweep.py` hit `0` P0/P1 while `run_rN_sealed_eval.py` hardening still has open defects, `honesty` + `auditor` may co-sign a narrowly scoped `[APPROVED: R<N>_M1_DEV_LOCK]` / `[APPROVED: R<N>_DEV_UNLOCK]` for `adv_rN_dev` ONLY, keeping `[HOLD: R<N>_SEALED_RUNNER_PRE_M3]` and `[VETO/HOLD: R<N>_SEALED_UNSEAL]` strictly active until `run_rN_sealed_eval.py` clears External Astra before M3.

---

## Milestone 2 — Parallel Dev Iteration

1. **Isolated track worktrees & 30-minute sprint time-box:**
   - Each `impl-*` track develops in its own git worktree (`rN-impl-a`, `rN-impl-b`, `rN-impl-c`) targeting non-overlapping edit zones, branching opt-in flags cleanly atop the prior champion while leaving `V35_BASE` untouched.
   - Enforce a **hard ≤30-minute sprint time-box** on local single-law/small-slice ablations before merging tracks and launching a full `adv_rN_dev` sweep. Do not let tracks drift in unbounded local micro-tuning loops.
2. **Pre-sweep clearance & raw-stamped Gate-6 probes:**
   - Before every full dev sweep, obtain pre-sweep `honesty` clearance (confirming `0` AST violations, `0` new `np.empty(`, `V35_BASE` default intact, fold honesty, and inactive-path strict `v3` serialization).
   - Run raw-stamped local Gate-6 invariance probes + monotone Probe 6 (`d=200`, 5 seeds) on CPU (`CUDA_VISIBLE_DEVICES=""`).
3. **Full `adv_rN_dev` sweeps (`camus` burst OR GCP Spot):**
   - Both **`camus` local multi-CPU/GPU burst** and **GCP Spot VM (`oci-r9-spot-cpu`)** are first-class execution paths. Use [launch_sweep.sh](./scripts/launch_sweep.sh) and follow [compute-execution.md](./references/compute-execution.md).
   - On GCP Spot, always pull artifacts immediately and verify VM status is `TERMINATED` (`$0` idle burn).
4. **Proactive Mid-Dev Audit:**
   - Once integrated candidate tracks clear `adv_rN_dev` gates (or reach mid-dev checkpoint), run internal (`honesty` + `auditor`) and External Astra Audit #2 against the clean integration commit (capped at **2 automated Astra cycles** before escalating unresolved P0/P1 items to the user).

---

## Milestone 3 — Clean Freeze, Prior-`*_dev` Backward Regression & Pre-Freeze Audit

1. **Freeze commit & hygiene check:**
   - Merge all approved tracks onto the integration branch, pin the exact frozen 40-hex commit SHA in `run_rN_sealed_eval.py`, and refresh the spotless detached freeze worktree (`rN-freeze`).
   - Run hygiene verification (must exit `0` with `git status --porcelain --ignored` = `0` bytes):
     ```bash
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/check_round_hygiene.py \
       --repo /data1/ken/pcori_dev/rN-freeze \
       --freeze-worktree /data1/ken/pcori_dev/rN-freeze \
       --require-py313
     ```
2. **Mandatory Single Read-Only Backward-Regression Pass (`*_dev` ONLY):**
   - Execute [run_prior_dev_regression.py](./scripts/run_prior_dev_regression.py) **ONCE** on the frozen candidate vs prior champion vs `V35_BASE` across ALL prior rounds' `*_dev` suites (excluding `adv_rN_dev` which already has its full dev sweep; **hard-blocking all sealed suites**):
     ```bash
     # First verify discovered *_dev suites and 0 sealed suites:
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py \
       --list-suites --exclude-suites adv_rN_dev

     # Run single read-only diagnostic pass (via camus local burst or launch_sweep.sh):
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py \
       --suites all --exclude-suites adv_rN_dev \
       --models V35_BASE,round9_unified,round10_unified \
       --workers 12 --regression-threshold 0.05 \
       --out-dir /data1/ken/pcori_dev/rN_prior_dev_regression
     ```
   - **Governance Policy:** This pass is a **mandatory diagnostic dashboard + explicit human review call**, NEVER an M2 hill-climbing objective. Any prior-round `*_dev` suite or law whose ATE MAE, PEHE, coverage, or calibration regresses **>5%** relative to the prior champion or `V35_BASE` is automatically flagged (`⚠️ REVIEW`) and MUST be reviewed explicitly with the user before unsealing.
3. **Unanimous Pre-Freeze Audit & Unseal Authorization:**
   - Run internal (`honesty` + `auditor`) + External Astra Pre-Freeze Audit #3 on spotless `rN-freeze` (hard cap of **2 automated Astra cycles** before escalating to the user).
   - Unanimous `0` open P0/P1 clearance emits `[APPROVED: R<N>_SEALED_UNSEAL]`, followed by coordinator `[UNSEAL_AUTHORIZED]`.

---

## Milestone 4 — One-Shot Blind Sealed Eval & Permanent Retirement

1. **Single authorized execution:**
   - Execute `run_rN_sealed_eval.py --confirm-sealed-unseal` **EXACTLY ONCE** (`adv_rN_sealed_runs: 0 -> 1`) on the frozen commit via [launch_sweep.sh](./scripts/launch_sweep.sh) (`--mode gcp-spot` or `--mode local` with `CUDA_VISIBLE_DEVICES=""`).
2. **Pull artifacts & immediately stop cloud compute:**
   - Pull all prediction `.npz` files, JSON scorecards, completion ledger, and external one-shot claim archive to `/data1`.
   - Confirm GCP Spot VM is `STOPPED`/`TERMINATED` (or deleted) immediately (`$0` idle burn).
3. **Read-only offline verification & permanent retirement:**
   - Run `run_rN_sealed_eval.py --verify-only` offline (read-only, zero mutation of archived evidence).
   - **Immediately append `adv_rN_sealed` to `RETIRED_CONSUMED_SEALED_SUITES`** in `scripts/swarm/run_sealed_eval.py` and confirm `ACTIVE_FRESH_SEALED_SUITES == frozenset()`.
4. **Final Audit & Promotion Decision:**
   - Complete Final Audit #4 (`honesty`, `auditor`, external `astra` — capped at 2 automated Astra cycles).
   - **Promote production default** (`UnifiedCausalPipelineV35()`) ONLY if ALL pre-registered dual-baseline gates pass cleanly AND promotion is explicitly approved by the user; otherwise keep `V35_BASE` as production default and keep the new preset opt-in.

---

## Milestone 5 — Naive-Reader Report, Commit & Cleanup

1. **Standalone naive-reader report:**
   - Author the round's technical guide and evaluation report following [report-template.md](./references/report-template.md).
   - Verify EVERY `file://` path and `#Lstart-Lend` anchor exists on disk in the frozen commit, verify every metric uses unambiguous `−X% error` / `+X% error` wording, and strip all swarm-board jargon.
2. **Commit, push & teardown:**
   - Commit clean tracked deliverables (`git status --porcelain --ignored` spotless, zero `__pycache__`); push only when authorized.
   - Verify zero running cloud VMs (`gcloud compute instances list --project=profile-notes --filter="status=RUNNING"`).
   - Prune temporary track worktrees and retire swarm workers.

---

## Reference Documents & Helper Scripts

- [Audit Taxonomy, 2-Cycle Astra Cap & Anti-Cheating Checklist](./references/audit-and-anti-cheating.md)
- [Compute Execution Playbook (`camus` Burst & GCP Spot Lifecycle)](./references/compute-execution.md)
- [Naive-Reader Report Blueprint](./references/report-template.md)
- [Round Hygiene Verifier (`check_round_hygiene.py`)](./scripts/check_round_hygiene.py)
- [Prior-`*_dev` Backward Regression Runner (`run_prior_dev_regression.py`)](./scripts/run_prior_dev_regression.py)
- [Unified Local / GCP Spot Sweep Launcher (`launch_sweep.sh`)](./scripts/launch_sweep.sh)
