# Audit Severity Taxonomy, 2-Cycle External Astra Protocol & Anti-Cheating Checklist

Reference companion to [SKILL.md](../SKILL.md). Defines defect severities, the bounded External Astra escalation stop-rule, AST/leakage verification steps, and the unanimous sign-off ledger format.

---

## 1. Defect Severity Taxonomy

| Severity | Meaning | Gate Impact | Concrete Examples |
|---|---|---|---|
| **P0 (Critical / Integrity Blocker)** | Statistical leakage, benchmark shortcut/bypass, custody/unseal flaw, silent wrong math, or non-deterministic/corrupted scoring | **Hard BLOCK** at every milestone; triggers `[VETO]` | Outer/inner holdout `(A_va, Y_va)` leakage; query-batch dependence (`> 0.0`); sealed-split secret leaked into implementor-visible docs; adjudicator passing a missing/faked baseline; DGP surface shortcut bypassing intended clinical signal; `audit_estimator_source` violation |
| **P1 (Material Correctness / Reliability Defect)** | Edge-case failure in estimator, adjudicator, serialization, or crash-safe resume; incomplete anti-cheating registration; broken invariance probe | **BLOCK** at M1/M3/M4 (unless resolved or explicitly waived via a disclosed user-approved scoped exception) | Missing DGP private helper in `anti_cheating.py`; inactive early-return diagnostic failing strict `v3` `CausalPrediction.validate()`; `np.empty(` added to an active `oci/swarm_pipeline/` module; NaN/zero-range calibration slope guard missing; unverified completion-ledger truncation |
| **P2 (Polish / Documentation / Non-Blocking Hardening)** | Minor doc mismatch, redundant code, defensive warning, or style inconsistency with zero correctness or custody impact | **Non-blocking** (log and clean up opportunistically or at M3 doc freeze) | Stale comment wording; optional cosmetic formatting; redundant defensive guard already covered upstream |

---

## 2. Hard 2-Cycle External Astra Audit Escalation Protocol

External Astra (`astra-bridge` invoking `codex exec` strictly read-only against the spotless detached `rN-freeze` worktree) provides independent adversarial verification at **M1 (Benchmark/Protocol Lock)**, **M2 (Mid-Dev)**, **M3 (Pre-Freeze)**, and **M4 (Post-Sealed Final)**.

To prevent unbounded audit churn (e.g., 8–12 consecutive micro-iterations on peripheral harness edge cases), enforce this **hard 2-cycle stop-rule** at every milestone:

1. **Cycle 1 — Initial External Audit:**
   - Run `check_round_hygiene.py` and internal audits (`honesty` + `auditor`) first so obvious defects are eliminated BEFORE invoking Astra.
   - Run External Astra Audit (`#Xa`) against spotless `rN-freeze`. Archive full output in `docs/swarm/round<N>/astra_audit_*.md`.
   - If Cycle 1 returns **`0` open P0/P1** -> milestone passes external audit immediately.
2. **Remediation & Cycle 2 — Targeted Re-Audit:**
   - Fix all Cycle 1 P0/P1 defects cleanly in a single consolidated pass, commit, refresh spotless `rN-freeze`, re-verify internally (`honesty` + `auditor`), and invoke External Astra Re-Audit (`#Xb`).
   - If Cycle 2 returns **`0` open P0/P1** -> milestone passes external audit.
3. **Hard Escalation Gate (After Cycle 2):**
   - If **any P0 or P1 defect remains open after Cycle 2**, **DO NOT automatically launch Cycle 3.**
   - Pause automated re-audits and present the user a concise decision memo containing:
     1. Exact remaining P0/P1 IDs, affected files, and whether each defect affects scientific validity / estimator code vs peripheral runner/custody infrastructure.
     2. Concrete numbered options (typically: **Option A**: authorize one narrowly scoped Cycle 3 targeting ONLY the named defect; **Option B**: issue a disclosed scoped exception such as `R<N>_M1_DEV_LOCK` for `adv_rN_dev` while keeping sealed execution held; **Option C**: revert/defer the offending feature).
   - Proceed ONLY according to the user's explicit choice, logging any user-granted exception transparently in `honesty_rN.md`.

---

## 3. AST Anti-Cheating & Statistical Leakage Checklist

Run all checks on the clean detached freeze worktree (`rN-freeze`) with `PYTHONDONTWRITEBYTECODE=1`:

1. **Automated Hygiene Script (Python 3.13 Authoritative):**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 ~/thisenv/bin/python \
     .agents/skills/causal-round-iteration/scripts/check_round_hygiene.py \
     --repo /data1/ken/pcori_dev/rN-freeze \
     --freeze-worktree /data1/ken/pcori_dev/rN-freeze \
     --require-py313
   ```
   > **Python 3.13 requirement:** `benchmarks/swarm_bench_v1/anti_cheating.py` pins `_FROZEN_UNIFIED_V3_TRUSTED_REGION_TUPLES` via Python 3.13 `ast.dump(..., include_attributes=False)` normalization (which omits empty list fields by default). Always run authoritative gate audits with Python 3.13 (`~/thisenv/bin/python` + `--require-py313`). Running under Python 3.12 produces 2 known version-artifact false positives on `unified_v3.py` (`fk.mu0_q` / `fk.mu1_q`), which `check_round_hygiene.py` flags as a warning unless `--require-py313` is set.
2. **AST Perimeter & Registration Completeness:**
   - `audit_estimator_source(["oci/swarm_pipeline"])`: **`passed=True`**, **`0` violations** across all files.
   - 100% of top-level declarations, law-ID literals, private helpers, lexicons, templates, and new `OracleTruth.metadata` keys in `adversarial_healthcare_rN_dgps.py` are registered in `benchmarks/swarm_bench_v1/anti_cheating.py`.
   - Zero `benchmarks` imports inside `oci/`. Zero `pickle` or `copyreg` imports inside `oci/swarm_pipeline/`.
3. **Retired & Sealed Suite Custody:**
   - `scripts/swarm/run_sealed_eval.py` lists ALL prior consumed sealed suites in `RETIRED_CONSUMED_SEALED_SUITES` with `ACTIVE_FRESH_SEALED_SUITES == frozenset()` and `ACTIVE_SUITE_SPECS == {}`.
   - Zero references to any retired sealed suite name anywhere in `oci/`.
   - Prior retired DGP generator files have `0`-byte diffs vs archival SHA-256s.
   - Active `adv_rN_sealed` has `runs: 0` before M4, external one-shot claim directory absent, and `0` sealed secrets in implementor-visible docs (`protocol_rN.md`, `dgp_manifest_rN.md`, `theory_notes_rN.md`, `honesty_rN.md`).
4. **Memory & Serialization Hygiene:**
   - `0` `np.empty(` calls across all active/new `oci/swarm_pipeline/*.py` modules (leaving the 5 untouched legacy V1/V2 files `engine_nonlinear.py`, `engine_semiparam.py`, `featurizer.py`, `unified.py`, `unified_v2.py` untouched).
   - Every active AND inactive/early-return diagnostic path passes full-argument `CausalPrediction.validate()` and strict `v3` digest round-trip (RFC-8259 JSON, `allow_nan=False`).
   - All frozen `v2` golden SHA-256 vectors in `oci/swarm_pipeline/schema.py` remain bit-exact.
   - Zero-pickle `.fit()` / `.predict()` / `.save()` / `.load()` parity preserved with zero raw `n_ctx` training rows serialized to disk.
5. **Statistical & Invariance Integrity:**
   - Exact `0.0` query-batch dependence (`pred(Q_single) == pred(Q_batch)[0]`) on CPU across all modalities and capture-state shifts.
   - Exact fold honesty: all scalers, vocabularies, SVD/kernel bases, wide screens, IV screens, calibration maps, and wall detectors fit strictly on $D_{-k}$ (never touching $A_{D_k}, Y_{D_k}$ or query covariates).
   - All strict public invariance probes (`8/8`) AND monotone Probe 6 (`d=200`, 5 seeds) PASS raw-stamped on CPU.
   - `UnifiedCausalPipelineV35()` default preset remains strictly `V35_BASE`.

---

## 4. Unanimous Sign-Off Ledger Format

Record every milestone transition in `docs/swarm/round<N>/honesty_rN.md` (and append summary entries to `docs/swarm/honesty_guard_log.md`) using this canonical structure:

```markdown
### Gate <G> Sign-Off Record — <Milestone Name>

- **Frozen Commit SHA:** `<40-hex>` (`git_dirty=False`, `rN-freeze` spotless pre- & post-audit)
- **Worktree Content SHA-256:** `<64-hex>`
- **Active Sealed Runs:** `adv_rN_sealed_runs: 0` (or `0 -> 1` at M4)
- **Prior-Dev Backward Regression (M3+):** `<path/to/summary.json>` (`<K>` suites, `<F>` flags >5%, human review status: `<APPROVED / N/A>`)
- **Astra Cycle Count:** `<1 or 2> / 2` (Escalation triggered: `No` / `Yes -> User Option <X>`)

| Sign-Off Authority | Verdict Tag | Open P0 / P1 / P2 | Evidence File & SHA-256 |
|---|---|---:|---|
| `honesty` | `[APPROVED: ...]` or `[VETO/HOLD: ...]` | `0 / 0 / 0` | `honesty_rN.md` (`<sha256>`) |
| `auditor` | `[APPROVED: ...]` or `[HOLD: ...]` | `0 / 0 / 0` | `internal_audit_0X_*.md` (`<sha256>`) |
| `astra-bridge` (External) | `PASS` or `BLOCK` | `0 / 0 / 0` | `astra_audit_0X_*.md` (`<sha256>`) |
| `coordinator` (M3/M4) | `[UNSEAL_AUTHORIZED]` / `[ROUND_CLOSED]` | — | Ledger entry `#<N>` |
```

Standard governance tags:
- Standing holds: `[VETO/HOLD: R<N>_DEV_UNLOCK]`, `[VETO/HOLD: R<N>_SEALED_UNSEAL]`, `[HOLD: R<N>_SEALED_RUNNER_PRE_M3]`
- Unlock / approval tags: `[APPROVED: R<N>_M1_DEV_LOCK]`, `[APPROVED: R<N>_DEV_UNLOCK]`, `[APPROVED: R<N>_M1_LOCK]`, `[APPROVED: R<N>_SEALED_UNSEAL]`, `[UNSEAL_AUTHORIZED]`, `[APPROVED: R<N>_M4_FINAL]`
