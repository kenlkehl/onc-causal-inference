# Audit Taxonomy, 2-Cycle Astra Stop-Rule, Authorization Schema & Anti-Cheating Checklist

Reference companion to [SKILL.md](../SKILL.md). Defines defect severities, the bounded External Astra stop-rule, scoped M1 exception criteria, machine-verifiable execution authorization, authoritative verification checks, promotion evidence requirements, and AST/leakage invariants.

---

## 1. Defect Severity Taxonomy

| Severity | Meaning | Gate Impact | Concrete Examples |
|---|---|---|---|
| **P0 (Critical / Integrity Blocker)** | Statistical leakage, benchmark shortcut/bypass, custody/unseal flaw, silent wrong math, unpaired/invalid scoring, or unauthenticated execution | **Hard BLOCK** at every milestone (nonwaivable for scientific or custody defects); triggers `[VETO]` | Holdout `(A_va, Y_va)` leakage; query-batch dependence (`> 0.0`); sealed secret disclosed in implementor-visible docs; unpaired survivorship reversing error sign; missing adjudicator freeze pin; nonempty `ACTIVE_FRESH_SEALED_SUITES`; `audit_estimator_source` violation |
| **P1 (Material Correctness / Reliability Defect)** | Edge-case failure in estimator, adjudicator, serialization, hygiene, or Spot shutdown; incomplete anti-cheating registration; broken invariance probe | **BLOCK** at M1/M3/M4 (M1 dev-only exception strictly limited to isolated sealed-runner infra per §3) | Missing DGP helper in `anti_cheating.py`; inactive early-return path failing strict `v3` validation; active `np.empty(` call; unverified VM stop or partial-start leak; incomplete promotion attestations; broken CLI contract |
| **P2 (Polish / Non-Blocking Hardening)** | Minor doc mismatch, cosmetic formatting, or defensive diagnostics with zero correctness or custody impact | **Non-blocking** (log and clean up opportunistically or at M3 doc freeze) | `−0.0%` display formatting; raw traceback on malformed UTF-8 instead of structured JSON error; stale comment wording |

---

## 2. Hard 2-Cycle External Astra Stop-Rule & Escalation Protocol

External Astra (`astra-bridge` invoking `codex exec` strictly read-only against spotless detached `rN-freeze`) provides independent verification at **M1**, **M2**, **M3**, and **M4**.

- **Definition of a cycle:** One independently commissioned external review of a specified evidence package producing a recorded outcome. Cycles are counted **per `(round, milestone)`** — ordinary remediation commits do **NOT** reset the cycle counter. Incomplete/interrupted attempts are logged and require explicit human approval before any retry that would exceed the 2-cycle automated allowance.

### External Review Decision Table

| External Review State | Required Action |
|---|---|
| Cycle 1 complete, independent `PASS`, `0` open P0/P1 | Record external clearance |
| Cycle 1 `BLOCK` | Consolidate remediation, repeat internal review (`honesty` + `auditor`), permit Cycle 2 |
| Cycle 2 complete, independent `PASS`, `0` open P0/P1 | Record external clearance |
| Cycle 2 `BLOCK` (with or without cleanly classified P0/P1 list) | **HALT dependent milestone progression AND automated external re-audits; escalate to human** |
| Cycle 2 incomplete or inconclusive | **HOLD pending human adjudication** |
| Unauthorized Cycle 3+ follow-up | Invalid — cannot supply milestone clearance |
| Human-authorized additional review (Cycle 3+) | Record separately with explicit scope, human authorization ID, evidence identity, and verdict |
| Unresolved scientific or custody P0 | **Maintain HOLD regardless of review count (nonwaivable)** |

### Mandatory 10-Item Human Escalation Packet (Required After Cycle 2 Non-Pass)

1. Round, milestone, current hold state, and external review count (`2 / 2` + any incomplete attempts).
2. Exact reviewed commit SHA and `HEAD:oci` tree SHA-1.
3. SHA-256 digests of both external reports and all internal dispositions.
4. Remaining finding IDs and severities (highlighting any unclassified `BLOCK` items).
5. Independent reproduction evidence and exact affected components.
6. Scientific, custody, operational, and scheduling consequences.
7. Whether prior milestone evidence remains valid or is invalidated.
8. Concrete numbered options (e.g., targeted human-authorized Cycle 3 on named defect, eligible M1 dev-only exception per §3, feature deferment, or scope rollback).
9. Recommended option and rationale.
10. Explicit authorization requested and its expiration condition/timestamp.

> **Non-waivable boundary:** Human escalation may authorize a targeted additional review, scope cut, or eligible M1 dev-only exception, but **MUST NEVER** erase a consumed sealed execution, manufacture missing evidence, waive one-shot custody, or substitute for required independent clearance.

---

## 3. Scoped M1 Dev-Only Exception Contract

Permitted **ONLY** when **ALL 11 conditions** hold simultaneously:

| Requirement | Mandatory Condition |
|---|---|
| Development generator & scientific design | `0` open P0/P1 |
| Development adjudication & metric authority | `0` open P0/P1 |
| Protocol, manifest, disjointness & honesty checks | `0` open P0/P1 |
| Shared scientific dependencies (`oci/`, `anti_cheating.py`, `metrics.py`) | `0` open P0/P1 |
| Remaining defect scope | Demonstrably isolated to deferred sealed-runner infrastructure (`run_rN_sealed_eval.py`) incapable of affecting dev evidence |
| Independent internal concurrence | Required (`honesty` + `auditor` co-sign) |
| Explicit human authorization | **Required** (recorded with timestamp & scope) |
| Sealed execution hold (`[VETO/HOLD: R<N>_SEALED_UNSEAL]`) | Remains strictly active (`runs: 0`) |
| M3 freeze eligibility | Held (`[HOLD: R<N>_SEALED_RUNNER_PRE_M3]`) until all named defects close to `0/0/0` in external review |
| Disclosure | Mandatory in `honesty_rN.md` AND final report |
| Expiry | Explicitly recorded (named defect list + pre-M3 deadline) |

---

## 4. Two-Phase M3 Sequencing, Machine-Verifiable Authorization (`authorization_rN.json`) & Custody Continuity

To eliminate M3 circularity, separate **Pre-Diagnostic Freeze Identity (M3a)** from **Pre-Unseal Authorization (M3b)**:
1. **M3a (Pre-Diagnostic Freeze Identity):** Finalize `oci/`, pin both runners, refresh detached `rN-freeze`, pass `check_round_hygiene.py --freeze-mode --expected-commit <EXEC_HEAD> --expected-oci-tree <OCI_TREE> --check-runner-pins --expected-frozen-estimator-commit <FROZEN_EST_SHA>`, and execute the single authoritative prior-dev diagnostic (`run_prior_dev_regression.py --mode authoritative`, which registers its attempt in `.prior_dev_authoritative_registry.json` prior to job execution).
2. **M3b (Pre-Unseal Authorization):** Only AFTER the diagnostic finishes cleanly with human disposition AND all three Pre-Freeze audits pass (`0` open P0/P1), publish the immutable `authorization_rN.json` outside the repo (e.g., `/data1/ken/pcori_dev/rN_authorization_m4.json`) and validate it via `check_round_hygiene.py --auth-record` and `launch_sweep.sh --auth-record` before M4 blind execution:

```json
{
  "schema_version": "oci_round_auth_v1",
  "round": 10,
  "milestone": "M4_SEALED_EVAL",
  "execution_head": "<40-hex commit pinned with runner commitments>",
  "frozen_estimator_commit": "<40-hex commit where oci/ was finalized>",
  "oci_tree_sha1": "<40-hex git rev-parse HEAD:oci>",
  "locked_artifact_sha256s": {
    "protocol": "<64-hex>",
    "dgp_generator": "<64-hex>",
    "anti_cheating": "<64-hex>",
    "dev_runner": "<64-hex>",
    "sealed_runner": "<64-hex>"
  },
  "verdicts": {
    "honesty": {"status": "APPROVED", "tag": "[APPROVED: R10_SEALED_UNSEAL]", "open_p0": 0, "open_p1": 0, "report_sha256": "<64-hex>"},
    "auditor": {"status": "APPROVED", "tag": "[APPROVED: R10_M3_INTERNAL_AUDIT]", "open_p0": 0, "open_p1": 0, "report_sha256": "<64-hex>"},
    "astra_bridge": {"status": "PASS", "cycles_used": 2, "open_p0": 0, "open_p1": 0, "report_sha256": "<64-hex>"}
  },
  "prior_dev_disposition": {
    "status": "COMPLETE_NO_FLAGS",
    "summary_sha256": "<64-hex>",
    "human_disposition": "APPROVED"
  },
  "claim_custody_authority": {
    "durable_root": "/data1/ken/pcori_dev/.r10_sealed_one_shot_claims",
    "execution_host": "oci-r9-spot-cpu",
    "continuity_mode": "pull_and_verify_sha256_before_stop"
  },
  "coordinator_authorization": "[UNSEAL_AUTHORIZED]",
  "authorized_utc": "2026-12-29T00:00:00Z",
  "expires_utc": "2026-12-30T00:00:00Z"
}
```

### Local ↔ Remote External Claim Custody Continuity
`run_r10_sealed_eval.py` stores its one-shot claim and hash-chained completion ledger OUTSIDE both `--output-dir` and `REPO_ROOT` at `REPO_ROOT.parent / ".r10_sealed_one_shot_claims"` (`adv_r10_sealed.claim.json`, `adv_r10_sealed.completed_jobs.jsonl`, `adv_r10_sealed.ledger_head.json`).
1. Designate `/data1/ken/pcori_dev/.rN_sealed_one_shot_claims` on persistent NFS as the **single durable authority**.
2. Before remote launch, verify no existing completed claim exists locally or remotely.
3. On completion (or preemption), `launch_sweep.sh` pulls BOTH `--pull-src` (`--output-dir`) AND `--pull-claim-src` (`../.rN_sealed_one_shot_claims`) and verifies a remote SHA-256 custody manifest across every file BEFORE stopping compute.
4. Archive the recovered claim directory alongside the verified sealed evidence so offline `--verify-only` independently anchors both the claim receipt and external ledger!

---

## 5. Dual Freeze Pins, Authoritative Offline Verification & Promotion Package

### 5.1 Dual Runner Freeze Pins (Mandatory at M3)
- **Frozen Estimator Commit (`FROZEN_EST_SHA`):** Commit where `oci/` is finalized.
- **Execution Commit (`EXEC_HEAD`):** Subsequent commit pinning `FROZEN_EST_SHA` in **BOTH**:
  - `scripts/swarm/run_rN_dev_sweep.py::FROZEN_CANDIDATE_FREEZE_COMMIT`
  - `scripts/swarm/run_rN_sealed_eval.py::FROZEN_ESTIMATOR_BASELINE_COMMIT`
  while verifying `EXEC_HEAD:oci == FROZEN_EST_SHA:oci` (`0`-byte `oci/` diff).
- Verify both pins and dual-baseline identity preflight via `check_round_hygiene.py --freeze-mode --check-runner-pins` before M3 sign-off.

### 5.2 Authoritative Offline Verification Acceptance Checks (M4)
A `0` exit code from `--verify-only` alone is **INSUFFICIENT** (structural-only or unanchored runs can also exit `0` with `authoritative_sealed_verified=False`). Require ALL of the exact fields emitted by `scripts/swarm/run_r10_sealed_eval.py:9831-9887`:
1. Independent pre-preserved hashes supplied via `--expected-git-head`, `--expected-commitments-sha256`, `--expected-claim-sha256`, and `--expected-gate6-sha256`.
2. Verification report JSON confirms EVERY key:
   - `authoritative_sealed_verified == True`
   - `authoritative_missing_requirements == []`
   - `structural_integrity_verified == True` and `verification_failed == False`
   - `exact_roster_verified == True`, `canonical_production_roster_verified == True`, and `dual_baseline_verified == True`
   - `oracle_rescore_verified == True` and `full_scorecard_verified == True`
   - `one_shot_claim_verified == True`, `one_shot_claim_independently_anchored == True`, and `external_ledger_verified == True`
3. Any non-empty `authoritative_missing_requirements` or `external_ledger_verified != True` is an automatic **HOLD**. Permanently retire `adv_rN_sealed` into `RETIRED_CONSUMED_SEALED_SUITES` independently of the promotion decision.

### 5.3 Complete Promotion Evidence & Safety-Floor + Blind-Dominance Ratchet
- **Strict Protocol Tally (`promotion_eligible`):** `run_r10_dev_sweep.py::score_records()` sets `promotion_eligible == True` ONLY when `all_gates_1_to_5_passed == True` AND the authenticated Gate 6 report binds BOTH candidate `estimator_config_sha256` AND `oci_tree_sha1` AND satisfies `passed`, `roster_verified`, `evidence_verified`, and `promotion_evidence_complete` (all **3 companion attestations**: `static_source_audit_passed`, `legacy_regression_passed`, `golden_v2_digests_passed`, verified via Python 3.13 AST audit + pytest including the 4 frozen `v2` golden SHA-256 vectors at `tests/test_r9_track_b_feasibility_bounds_support.py:2682-2685,3175-3184`). This strict tally is ALWAYS reported verbatim with zero post-hoc threshold relaxation.
- **Production Default Promotion (Safety-Floor + Blind-Dominance Ratchet):** Keep the active production default unchanged during M1–M3 development (branching each round as an opt-in classmethod preset, e.g., `round11_unified()`). Following blind one-shot `adv_rN_sealed` execution, permanent suite retirement, and Final Audit #4 archival closure, promoting the candidate to be the new default `UnifiedCausalPipelineV35()` (preserving prior champions and `v35_base()` as named archival presets with exact canonical config SHA-256s) requires BOTH:
  1. **Hard Integrity & Safety Floors:** verified blind sealed run (`authoritative_sealed_verified == True` or independently verified hash-chain/NPZ closure), Gate 6 (`9/9` strict invariances + Probe 6 + companion attestations on the identical frozen `oci/` tree), `0` open leakage/cheating P0s, zero catastrophic false-abstention / contract / prior-`*_dev` regressions vs the current default, permanent retirement of `adv_rN_sealed` in `RETIRED_CONSUMED_SEALED_SUITES`, and Final Audit #4 closure; AND
  2. **Clear Blind-Sealed Dominance + Explicit Human Sign-Off:** material overall improvement across core blind sealed metrics (ATE MAE, CI coverage, PEHE, arm calibration, trap recall) over the active default (and prior champion) PLUS explicit human promotion authorization cryptographically recorded in `docs/swarm/round<N>/promotion_auth_r<N>.json` (`schema_version = "oci_promotion_auth_v1"`, verified by `check_round_hygiene.py`). Unsolved stretch stress checks carry forward transparently as Round `N+1` seed targets.

---

## 6. AST Anti-Cheating, Legacy Hash-Pins & Pre-Registered Prior-Dev Thresholds

### 6.1 Authoritative Freeze Hygiene Command (Python 3.13)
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
- **Python 3.13 requirement:** `anti_cheating.py` pins `_FROZEN_UNIFIED_V3_TRUSTED_REGION_TUPLES` via Python 3.13 `ast.dump(..., include_attributes=False)`. `--freeze-mode` enforces Python 3.13+, detached HEAD on both `--repo` and `--freeze-worktree`, mandatory `--expected-commit` and `--expected-oci-tree`, `0` dirty bytes pre- AND post-run (including after writing `--json-out` strictly outside protected worktrees), empty `ACTIVE_FRESH_SEALED_SUITES` & `ACTIVE_SUITE_SPECS` (with zero post-declaration AST mutations), append-only `RETIRED_CONSUMED_SEALED_SUITES` (`11/11`: `R1..R10` + `Power`), authenticated active production default (`round10_unified` `c05f6421...` bound to `docs/swarm/round10/promotion_auth_r10.json`, with zero unapproved `use_r11_*`+ flags leaking into `__init__`) PLUS exact archival preset digests for BOTH `v35_base()` (`3cd5d3d6...`) and `round9_unified()` (`dfc0b8e1...`), AST `0` `np.empty(` across active `oci/swarm_pipeline/`, and exact presence + archival SHA-256 verification of all `5/5` untouched legacy V1/V2 modules (`engine_nonlinear.py`, `engine_semiparam.py`, `featurizer.py`, `unified.py`, `unified_v2.py`) whose 4 narrow `benchmarks.swarm_bench_v1.schema` factual-schema imports are grandfathered ONLY while all 5 files exist bit-exact unchanged.
- **Complete Scientific, Archival & Leakage Audit Checklist (Mandatory Across M1–M4):**
  1. **AST Perimeter & Registration Completeness:** `audit_estimator_source(["oci/swarm_pipeline"])` returns `passed=True`, `0` violations under Python 3.13; 100% of new DGP module names, law IDs, private helpers, lexicons, templates, and `OracleTruth.metadata` keys registered in `anti_cheating.py`; zero `benchmarks` imports in active/new `oci/`; zero `pickle`/`copyreg` imports in `oci/swarm_pipeline/`.
  2. **Retired Generator & Custody Immutability:** Verify `0`-byte archival SHA-256 diff across ALL `11/11` retired DGP generator files (`R1..R10` + `Power`); zero references to any retired suite or untouched `adv_r9_prose_sealed` in `oci/`; `adv_rN_sealed_runs == 0` prior to M4; zero sealed specifics in implementor-visible docs.
  3. **Full-Argument Validation & Active/Inactive Serialization Parity:** Exercise EVERY active AND inactive/early-return diagnostic branch (including low-censoring small-$n$ RMST paths) through full-argument `CausalPrediction.validate(study.n_q, study.outcome_type, horizon=..., n_ctx=..., ctx_outcome_scale=..., a_ctx=..., y_lo_ctx=..., y_hi_ctx=..., seed=..., n_folds=...)` AND strict `v3` digest round-trip (RFC-8259 JSON, `allow_nan=False`), keeping all 4 frozen `v2` golden SHA-256 vectors (`tests/test_r9_track_b_feasibility_bounds_support.py:2682-2685,3175-3184`) bit-exact.
  4. **Decomposed Fold-Local Honesty:** Independently verify `0.0` outer-fold `(A_va, Y_va)` and inner-fold `(A_iva, Y_iva)` leakage across preprocessing/scaling/imputation, vocabularies/SVD/numeric clustering, wide & IV feature screening, propensity/Riesz/outcome/CATE learners, arm & midpoint calibration, and positivity/RMST follow-up wall detectors.
  5. **Scientific Invariances & Probes:** Raw-stamped CPU-locked (`CUDA_VISIBLE_DEVICES=""`) verification of exact `0.0` query-batch independence (`pred(Q_single) == pred(Q_batch)[0]`), treatment-label swap equivariance, continuous affine equivariance, RMST horizon-scale equivariance, all 8 strict public invariance probes, and monotone Probe 6 (`d=200`, 5 seeds).
- **API status accuracy:** `UnifiedCausalPipelineV35` defaults to promoted `round10_unified` (`c05f6421...`), preserves named archival presets `v35_base()` (`3cd5d3d6...`) and `round9_unified()` (`dfc0b8e1...`) alongside `round10_unified()`, and ships verified transductive `fit_predict()` plus zero-pickle inductive `.fit()` / `.predict()` / `.save()` / `.load()` + `compute_saved_state_digest()` (requiring external `expected_digest` pinning for untrusted saved-model interchange, zero on-disk training rows, and unchanged `4/4` frozen `v2` golden vectors in `tests/test_r9_track_b_feasibility_bounds_support.py`).

### 6.2 Pre-Registered Prior-Dev Regression Review Thresholds (Shared Contract)
Implemented identically in `run_prior_dev_regression.py` (`BOUNDARY_EPS = 1e-12`, strict `>` inequality on paired common-support `(suite, law, draw)` intersections):

| Metric | Eligibility Stratum | Target / Direction | Regression Review Trigger (`threshold = 0.05`) |
|---|---|---|---|
| **Scaled ATE MAE** | `ate_feasible == True`, paired released | ↓ lower is better | Relative increase `(C - B) / B > 0.05 + 1e-12` (if `B == 0`: absolute `C > 1e-4`, relative labeled `undefined`) |
| **Scaled PEHE** | `ate_feasible == True` & `is_null_cate == False`, paired released | ↓ lower is better | Relative increase `(C - B) / B > 0.05 + 1e-12` (zero-ref rule as above) |
| **Scaled Arm RMSE** | `ate_feasible == True`, paired released | ↓ lower is better | Relative increase `(C - B) / B > 0.05 + 1e-12` |
| **Scaled Arm ECE** | `ate_feasible == True`, paired released | ↓ lower is better | Relative increase `(C - B) / B > 0.05 + 1e-12` |
| **Binary Excess Brier** | `ate_feasible == True` & `outcome_type == "binary"`, paired released | ↓ lower is better | Relative increase `(C - B) / B > 0.05 + 1e-12` |
| **95% CI Coverage** | `ate_feasible == True`, paired released | ↑ closer to 0.95 | Absolute drop `(B - C) > 0.05 + 1e-12` (reported in `pp`) |
| **CATE Calibration Slope Error** | `ate_feasible == True` & `is_null_cate == False`, paired non-collapsed | Mean `\|slope - 1.0\|` ↓ (0.0 ideal) | Absolute worsening `(C_dev - B_dev) > 0.05 + 1e-12` (reported in slope-error units) |
| **Supported-Case Specificity** | `ate_feasible == True`, all expected draws | ↑ (1.0 ideal) | Absolute drop `(B - C) > 0.05 + 1e-12` (reported in `pp`) |
| **Trap / Wall Recall** | `ate_feasible == False`, all expected draws | ↑ (1.0 ideal) | Absolute drop `(B - C) > 0.05 + 1e-12` (reported in `pp`) |

---

## 7. Generalized Unanimous Sign-Off Ledger Format

```markdown
### Gate <G> Sign-Off Record — <Milestone Name>

- **Frozen Estimator Commit (`oci/`):** `<40-hex>` (`oci_tree_sha1 = <40-hex>`)
- **Execution Commit (`HEAD`):** `<40-hex>` (`git_dirty=False`, detached `rN-freeze` spotless pre- & post-audit)
- **Authorization Record:** `<path/to/authorization_rN.json>` (`sha256 = <64-hex>`)
- **Active Sealed Runs:** `adv_rN_sealed_runs: 0` (or `0 -> 1` at M4)
- **Prior-Dev Diagnostic (M3+):** `<status>` (`<path/to/summary.json>`, `sha256 = <64-hex>`, human disposition: `<APPROVED / N/A>`)
- **External Audit Cycles Used:** `<k>` (Automated cap: `2`; Human-authorized extra cycles: `0` or `<list with auth IDs>`)

| Sign-Off Authority | Verdict Tag | Open P0 / P1 / P2 | Evidence File & SHA-256 |
|---|---|---:|---|
| `honesty` | `[APPROVED: ...]` / `[VETO/HOLD: ...]` | `0 / 0 / 0` | `honesty_rN.md` (`<sha256>`) |
| `auditor` | `[APPROVED: ...]` / `[HOLD: ...]` | `0 / 0 / 0` | `internal_audit_0X_*.md` (`<sha256>`) |
| `astra-bridge` (Cycle `<k>`) | `PASS` / `BLOCK` | `0 / 0 / 0` | `astra_audit_0X_*.md` (`<sha256>`) |
| `coordinator` / User (M3/M4/Waiver) | `[UNSEAL_AUTHORIZED]` / `[EXPLICIT_USER_AUTH]` | — | `authorization_rN.json` / Entry `#<N>` |
```
