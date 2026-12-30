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

Execute each adversarial causal inference round (`R<N>`) through five gated milestones, maintaining cryptographic custody, strict blind-evaluation integrity, bounded external audit loops, and verified zero idle cloud burn.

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
| `compute` / coordinator | Dev sweeps (local burst or GCP Spot), integration merges, freeze refresh, sealed execution | Integration / Spot |

---

## Milestone 1 — Benchmark, Protocol & Lock

1. **Design strictly disjoint suites (`adv_rN_dev` + `adv_rN_sealed`):**
   - Target genuine blind-sealed failure modes without reusing any prior RNG roots, lexicons, 4-grams, clinical codes, or SI unit pairs.
   - Establish **dual paired baselines**: the archival `V35_BASE` (`UnifiedCausalPipelineV35.v35_base()`, `3cd5d3d6...`) AND the active production default / prior round champion (e.g., `UnifiedCausalPipelineV35()` / `UnifiedCausalPipelineV35.round10_unified()`, `c05f6421...`, alongside archival `round9_unified()`, `dfc0b8e1...`), cryptographically anchored to their archival `oci/` trees and canonical config digests.
2. **Lock adjudicator, firewall & protocol:**
   - Register 100% of new DGP module names, law IDs, private helpers, lexicons, and oracle metadata keys in `benchmarks/swarm_bench_v1/anti_cheating.py`.
   - Confirm `scripts/swarm/run_sealed_eval.py` keeps ALL `11/11` prior consumed suites (`adv_r1_sealed`..`adv_r10_sealed` + `adv_power_sealed`) in `RETIRED_CONSUMED_SEALED_SUITES` with `ACTIVE_FRESH_SEALED_SUITES == frozenset()` and `ACTIVE_SUITE_SPECS == {}`.
   - Freeze `protocol_rN.md`, `dgp_manifest_rN.md` (dev catalog + SHA-256s ONLY — zero sealed specifics), `run_rN_dev_sweep.py`, and fail-closed `run_rN_sealed_eval.py`.
3. **Run Authoritative Hygiene & M1 Audits (2-Cycle External Astra Cap):**
   - Refresh spotless detached freeze worktree (`rN-freeze`) and run [check_round_hygiene.py](./scripts/check_round_hygiene.py) in `--freeze-mode` with Python 3.13 (`~/thisenv/bin/python`).
   - Run internal audits (`honesty`, `auditor`) and External Astra Audit #1 (`astra-bridge`) per [audit-and-anti-cheating.md](./references/audit-and-anti-cheating.md).
   - **Hard 2-cycle External Astra cap:** If any P0/P1 defect remains open after Cycle 2 (or Cycle 2 is incomplete/inconclusive), **halt dependent milestone progression AND automated external re-audits** and present the 10-item human escalation packet in [audit-and-anti-cheating.md](./references/audit-and-anti-cheating.md).
   - **M1 Scoped Dev-Only Exception:** Permitted **ONLY** with **explicit human authorization PLUS independent internal concurrence (`honesty` + `auditor`)**, and ONLY when `0` P0/P1 defects exist across dev generator, dev adjudicator, metrics, protocol, manifest, disjointness, honesty checks, and shared scientific dependencies (remaining defect demonstrably isolated to deferred sealed-runner infrastructure), with named expiry and mandatory closure before M3.

---

## Milestone 2 — Parallel Dev Iteration

1. **Isolated track worktrees & 30-minute sprint time-box:**
   - Develop each `impl-*` track in its own branch worktree (`rN-impl-a/b/c`), branching opt-in flags cleanly atop the active production default (e.g., `round11_unified()` atop promoted `round10_unified()`) while keeping the active default AND archival `v35_base()` / `round9_unified()` bit-identical.
   - Enforce a **hard ≤30-minute sprint time-box** on local single-law/small-slice ablations before merging and launching a full `adv_rN_dev` sweep.
2. **Pre-sweep clearance, Gate-6 probes & promotion evidence preflight:**
   - Obtain pre-sweep `honesty` clearance (`0` AST violations, `0` active `np.empty(`, active default + archival `v35_base()`/`round9_unified()` digests intact, fold honesty, inactive-path strict `v3` validation).
   - Run raw-stamped local Gate-6 invariance probes + monotone Probe 6 (`d=200`, 5 seeds) on CPU (`CUDA_VISIBLE_DEVICES=""`) AND verify the complete companion promotion attestations (`static_source_audit_passed`, `legacy_regression_passed`, `golden_v2_digests_passed`) can be produced cleanly before M3 (see [audit-and-anti-cheating.md](./references/audit-and-anti-cheating.md)).
3. **Full `adv_rN_dev` sweeps (local burst OR GCP Spot):**
   - Run paired baselines (`--variant v35_base`, `--variant round9_unified`) and candidate (`--variant round10_unified --baseline-dir ... --r9-baseline-dir ... --output-dir ...`) using exact parser-verified commands in [compute-execution.md](./references/compute-execution.md) via [launch_sweep.sh](./scripts/launch_sweep.sh).
4. **Proactive Mid-Dev Audit:**
   - Run internal (`honesty` + `auditor`) and External Astra Audit #2 on a clean integration commit (same **2-cycle hard stop**).

---

## Milestone 3 — Clean Freeze, Prior-`*_dev` Backward Regression & Pre-Freeze Audit

Milestone 3 separates **Pre-Diagnostic Freeze Identity (M3a)** from **Pre-Unseal Authorization (M3b)** so the authorization record cleanly binds the completed historical diagnostic without circularity:

1. **M3a — Separate Frozen Estimator Commit vs Execution Commit & Pin BOTH Runners:**
   - Merge all approved tracks onto the integration branch and record the **Frozen Estimator Commit** (`FROZEN_EST_SHA`, finalizing `oci/` and `HEAD:oci`).
   - Pin `FROZEN_EST_SHA` in **BOTH** runners (required so paired baseline authentication succeeds during blind scoring!):
     1. `FROZEN_CANDIDATE_FREEZE_COMMIT` in `scripts/swarm/run_rN_dev_sweep.py`
     2. `FROZEN_ESTIMATOR_BASELINE_COMMIT` in `scripts/swarm/run_rN_sealed_eval.py`
   - Commit the pin update (creating the **Execution Commit** `EXEC_HEAD`, verifying `EXEC_HEAD:oci == FROZEN_EST_SHA:oci` with `0`-byte `oci/` diff), refresh spotless detached `/data1/ken/pcori_dev/rN-freeze` at `EXEC_HEAD`, and run authoritative freeze hygiene + dual runner pin verification:
     ```bash
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/check_round_hygiene.py \
       --repo /data1/ken/pcori_dev/rN-freeze \
       --freeze-worktree /data1/ken/pcori_dev/rN-freeze \
       --freeze-mode \
       --expected-commit <EXEC_HEAD> \
       --expected-oci-tree <OCI_TREE_SHA1> \
       --check-runner-pins \
       --expected-frozen-estimator-commit <FROZEN_EST_SHA> \
       --json-out /data1/ken/pcori_dev/rN_hygiene_m3.json
     ```
2. **M3a — Mandatory Single Read-Only Backward-Regression Pass (Reviewed Dev-Only Manifest):**
   - Execute [run_prior_dev_regression.py](./scripts/run_prior_dev_regression.py) **EXACTLY ONCE** in `--mode authoritative` on the frozen candidate vs prior champion vs `V35_BASE` across the reviewed prior-round `*_dev` manifest (`adv_r1_dev`, `adv_r2_dev`, `adv_power_dev`, `adv_r3_dev`, `adv_r4_dev`, `adv_r5_dev`, `adv_r9_dev` for Round 10; R6–R8 are explicitly excluded because they lack comparable `get_*_dev_laws` and have only permanently retired sealed suites):
     ```bash
     # Inspect approved static dev-only manifest and verify 0 sealed suites:
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py \
       --list-suites --round 10

     # Single authoritative read-only diagnostic pass (fresh output dir, CPU-locked, threshold locked at 0.05):
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
       .agents/skills/causal-round-iteration/scripts/run_prior_dev_regression.py \
       --mode authoritative \
       --repo /data1/ken/pcori_dev/rN-freeze \
       --round 10 \
       --models V35_BASE,round9_unified,round10_unified \
       --workers 12 \
       --out-dir /data1/ken/pcori_dev/r10_prior_dev_m3_<EXEC_HEAD_SHORT>
     ```
   - **Governance Policy:** Diagnostic ONLY — NEVER hill-climbed on during M2. Three explicit statuses: `COMPLETE_NO_FLAGS`, `REVIEW_REQUIRED` (any paired common-support metric crossing pre-registered thresholds in [audit-and-anti-cheating.md](./references/audit-and-anti-cheating.md) triggers explicit human review), and `INVALID_OR_INCOMPLETE` (hard nonzero blocker). Any substantive post-review estimator edit invalidates the freeze and requires an explicitly disclosed re-freeze decision.
3. **M3b — Unanimous Pre-Freeze Audit & Machine-Verifiable Pre-Unseal Authorization:**
   - Complete internal (`honesty` + `auditor`) + External Astra Pre-Freeze Audit #3 on spotless `rN-freeze` (**2-cycle hard stop**).
   - Once the diagnostic has a valid disposition AND all three Pre-Freeze audits report `0` open P0/P1, publish the machine-verifiable **`authorization_rN.json`** binding `execution_head`, `frozen_estimator_commit`, `oci_tree_sha1`, all 5 locked artifact SHA-256s, all three verdicts, `prior_dev_disposition` (incl. `summary_sha256` & human disposition), `claim_custody_authority`, and coordinator `[UNSEAL_AUTHORIZED]`, and validate it via `check_round_hygiene.py --auth-record` and `launch_sweep.sh --auth-record`.

---

## Milestone 4 — One-Shot Blind Sealed Eval, Custody & Permanent Retirement

1. **Single authorized execution (with authenticated custody & claim continuity):**
   - Execute `run_rN_sealed_eval.py --confirm-sealed-unseal --expected-git-head <EXEC_HEAD> --output-dir <OUT> --n-workers 160 --run-gate6-probes` **EXACTLY ONCE** (`adv_rN_sealed_runs: 0 -> 1`) via [launch_sweep.sh](./scripts/launch_sweep.sh) passing `--auth-record authorization_rN.json`, `--expected-git-head`, `--expected-oci-tree`, `--pull-src`, and `--pull-claim-src` (covering BOTH `--output-dir` AND external `../.rN_sealed_one_shot_claims/`).
   - `launch_sweep.sh` verifies a complete remote SHA-256 custody manifest across BOTH outputs and external claim/ledger files BEFORE stopping compute, reconciles partial starts, retries stop until confirmed `TERMINATED`, and exits nonzero on any custody or shutdown gap.
2. **Authoritative Offline Verification (NOT just exit `0`!):**
   - Preserve independent commitment SHA-256s (`emission_commitments.jsonl`, `one_shot_execution_claim.json`, `gate6_probes.json`) and run read-only offline verification:
     ```bash
     PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python scripts/swarm/run_r10_sealed_eval.py \
       --verify-only \
       --output-dir /data1/ken/pcori_dev/r10_sealed_out \
       --expected-git-head <EXEC_HEAD> \
       --expected-commitments-sha256 <COMMITMENTS_SHA256> \
       --expected-claim-sha256 <CLAIM_SHA256> \
       --expected-gate6-sha256 <GATE6_SHA256> \
       --report-out /data1/ken/pcori_dev/r10_sealed_verification_report.json
     ```
   - Explicitly assert ALL of the following fields in `verification_report.json` (verbatim keys from `scripts/swarm/run_r10_sealed_eval.py:9831-9887`): `authoritative_sealed_verified == True`, `authoritative_missing_requirements == []`, `structural_integrity_verified == True`, `verification_failed == False`, `exact_roster_verified == True`, `canonical_production_roster_verified == True`, `dual_baseline_verified == True`, `oracle_rescore_verified == True`, `full_scorecard_verified == True`, `one_shot_claim_verified == True`, `one_shot_claim_independently_anchored == True`, and `external_ledger_verified == True`. Any missing condition is a **HOLD**.
3. **Permanent Retirement (Independent of Promotion Outcome):**
   - **Immediately append `adv_rN_sealed` to `RETIRED_CONSUMED_SEALED_SUITES`** in `scripts/swarm/run_sealed_eval.py` (keeping `ACTIVE_FRESH_SEALED_SUITES == frozenset()` and `ACTIVE_SUITE_SPECS == {}`) regardless of pass/fail.
4. **Final Audit & Promotion Gate (Safety-Floor + Blind-Dominance Ratchet):**
   - Complete Final Audit #4 (`honesty`, `auditor`, external `astra` — **2-cycle hard stop**).
   - Always record the strict pre-registered `d8_strict` (or `rN_strict`) gate tally transparently with zero post-hoc threshold changes.
   - Promote the new round's candidate preset to become the new production default `UnifiedCausalPipelineV35()` (preserving prior champions and `v35_base()` as named archival presets) whenever it clears BOTH prongs of the **Safety-Floor + Blind-Dominance Ratchet**:
     1. **Hard Integrity & Safety Floors:** verified blind sealed run (`authoritative_sealed_verified == True` or independently verified hash-chain/NPZ closure), Gate 6 (`9/9` strict invariances + Probe 6 + companion attestations), `0` open leakage/cheating P0s, zero catastrophic false-abstention / contract / prior-`*_dev` regressions vs the active default, permanent suite retirement committed, and Final Audit #4 archival closure.
     2. **Clear Blind-Sealed Dominance + Explicit Human Approval:** materially outperforms the active production default (and improves overall vs prior champion) across core blind sealed metrics (ATE MAE, CI coverage, PEHE, arm calibration, trap recall) AND receives explicit human promotion sign-off recorded in `docs/swarm/round<N>/promotion_auth_r<N>.json`.
   - Any remaining unsolved stretch adversarial stress checks are carried forward transparently as seed targets for Round `N+1` instead of locking production onto an obsolete baseline. If safety floors fail or blind dominance / human approval is withheld, keep the prior production default unchanged and leave the new preset opt-in.

---

## Milestone 5 — Naive-Reader Report, Disclosure Audit & Cleanup

1. **Standalone naive-reader report:**
   - Author the technical guide and evaluation report following ALL mandatory sections (Provenance, Gates 1–6, Historical Diagnostics, Custody/Verification, Exceptions/Negative Results, Disclosure Control, Deployment Decision) in [report-template.md](./references/report-template.md).
   - Run the frozen-commit link, symbol, jargon, and disclosure verification script from [report-template.md](./references/report-template.md) and complete an independent disclosure check confirming zero sealed benchmark internals appear anywhere.
2. **Commit, push & teardown:**
   - Commit clean tracked deliverables (`git status --porcelain --ignored` = `0` bytes, zero `__pycache__`); push only when authorized.
   - Confirm zero stray running VMs (`gcloud compute instances list --project=profile-notes --filter="status=RUNNING"`), prune temporary track worktrees, and retire swarm workers.

---

## Reference Documents & Helper Scripts

- [Audit Taxonomy, 2-Cycle Astra Stop-Rule, Auth Schema & Anti-Cheating Checklist](./references/audit-and-anti-cheating.md)
- [Compute Execution Playbook (Local Burst, GCP Spot, CLI Specs & Custody Continuity)](./references/compute-execution.md)
- [Naive-Reader Report Blueprint & Frozen-Commit Verifier](./references/report-template.md)
- [Authoritative Round Hygiene Verifier (`check_round_hygiene.py`)](./scripts/check_round_hygiene.py)
- [Prior-`*_dev` Backward Regression Runner (`run_prior_dev_regression.py`)](./scripts/run_prior_dev_regression.py)
- [Authenticated Local / GCP Spot Sweep Launcher (`launch_sweep.sh`)](./scripts/launch_sweep.sh)
