# Round 9 Internal Audit Report — Milestone 1j (`internal_audit_01j_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, `scripts/`, and `tests/`)
- **Date:** 2026-12-25
- **Baseline Commit:** `f6421215abbd3c6510b3519de9b94210a2b91da3` (`swarm/bounds-and-hillclimb`)
- **Audit Scope:** Independent M1j verification of ALL External Astra Audit #1i (`#871`) closures across `protocol_r9.md`, `theory_notes_r9.md`, `dgp_manifest_r9.md`, `honesty_r9.md`, `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`, `benchmarks/swarm_bench_v1/anti_cheating.py`, `scripts/swarm/run_sealed_eval.py`, `tests/test_adversarial_healthcare_r9_dgps.py`, `tests/test_round8_guard.py`, `tests/test_round7_guard.py`, and `tests/test_unified_v35.py`.
- **Execution Discipline:** **ZERO** edits to code/benchmarks/scripts/tests; **ZERO** estimator fits on ANY retired `sealed_eval` suite (`R1..R8`, `Power`), `adv_r9_dev` (still locked), or `adv_r9_sealed` (`adv_r9_sealed_runs: 0`); **STRICT SEALED-SPLIT SECRECY FIREWALL** (zero sealed seeds, lexicons, clinical concepts, analytes, units, codes, settings, channels, sample sizes, schedules, active indices, coefficients, or per-draw/per-law sealed specifics disclosed anywhere below — aggregate/mechanism-agnostic diagnostics only).
- **Disposition:** **`[APPROVED: M1j_INTERNAL_AUDIT]`** — ALL `#871` (External Astra Audit #1i) items (`P0-D01`, `P0-D02`, `P0-D04`, `P1-D08`, `P1-D09`, `P2-N01`, `P2-D03`) are **independently verified CLOSED** with **ZERO open P0/P1 findings**, **ZERO AST production false positives**, **ZERO sealed leaks**, and **ZERO generator/manifest changes**. Under the transparent dev-only unlock exception (`#872`/`#873`), `adv_r9_dev` may unlock ONLY after the clean tracked M1j lock commit (`git_dirty=False`) and `honesty_guard_log.md` Entry 38; **`adv_r9_sealed` remains unconditionally sealed (`adv_r9_sealed_runs: 0`)** until **External Astra Audit #2 (Pre-Freeze Integrated Audit)** verifies `0` open P0/P1 across BOTH all M1j closures AND the merged `UnifiedCausalPipelineV35.round9_unified()` candidate!

---

## 1. Cryptographic Commitments, Immutability & Hygiene

All 9 M1j files match `#874`/`#879`/`#881` SHA-256 digests verbatim with zero mid-audit drift, and `git diff f6421215` across `oci/`, `schema.py`, and all `9/9` permanently retired sealed generators is **`0` bytes**:

| Artifact | SHA-256 | Audit Check |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783` | Bit-exact unchanged vs M1i (manifests bit-identical across #1g/#1h/#1i/#1j) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `2f7aade0bd3546cd875cfba6b7e5057398bbce09656bb98e2502690fd89df81a` | Verified (`0` FPs across `main`/`r9-impl-a`/`r9-impl-b`/exempt files; `13/13` Astra #1i `(i)–(xii)` caught) |
| `scripts/swarm/run_sealed_eval.py` | `37bec7cb15daf64fba4a818825749d051451d9d433a0ebfd5f417770f6f8aada` | Verified (`ACTIVE_FRESH_SEALED_SUITES == frozenset()`, `ACTIVE_SUITE_SPECS == {}`; all `§3.3 B–E` enforced) |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `ae6020be9922a86716491bd704a968e6c92f091a8ca2b2483e56949516320c6e` | **144 passed** (inside combined `168 passed` R9 + R8/R7 guard run) |
| `tests/test_unified_v35.py` | `8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248` | **`test_v35_astra60_a60_4` 1 passed** (`202.46s`) |
| `docs/swarm/round9/dgp_manifest_r9.md` | `2c953999f8787b3aef3908c20acf42d3846166e353b710f23bbb29c8028df937` | Verified (exact hashes; synced fitted-control table; `0` sealed leaks) |
| `docs/swarm/round9/theory_notes_r9.md` | `c1e637d2fed374dc4d622ca22a2ccf67b051f431fe7cc5a27c0e1278b87ef12f` | Verified (`P1-D08`, `P1-D09`, `P2-N01` closed; `0` sealed leaks) |
| `docs/swarm/round9/protocol_r9.md` | `4fc78d8ee10c53c695de966779ad283a9c877e3356ddf57d8d0a424364fdfb23` | Verified (`P0-D01`, `P1-D09`, `#872`/`#873` transparent dev-only exception in §5; `0` sealed leaks) |
| `docs/swarm/round9/honesty_r9.md` | `12c98d5569ec1140358e076be2c355a1e4fc3ed3fed94a134d6b94b52ca0fce8` | Verified (M1j SHA-256 ledger synced + `#872`/`#873` exception; `0` sealed leaks) |
| `adv_r9_dev` manifest (`compute_r9_dev_manifest()`) | `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9` | Bit-identical to M1g/M1h/M1i |
| `adv_r9_sealed` manifest (`compute_r9_sealed_eval_manifest()`) | `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6` | Bit-identical to M1g/M1h/M1i (`adv_r9_sealed_runs: 0`) |

- **Protected-File Immutability:** `git diff f6421215` across `oci/`, `benchmarks/swarm_bench_v1/schema.py`, and ALL `9/9` permanently retired sealed generators (`R1..R8`, `Power`) = **`0` bytes**.
- **Static AST Production Baseline:** `audit_estimator_source` returns **`0` violations** across ALL 4 targets: `main` (`27` files), `r9-impl-a @ e2f865af` (`29` files), `r9-impl-b @ fdec30f7` (`29` files), AND all `6` scoped-exemption modules (`oci/__init__.py`, `oci/models/__init__.py`, `oci/longitudinal/tinyoncbert.py`, `oci/longitudinal/clinical_splade.py`, `scripts/swarm/round7_factual.py`, `scripts/swarm/round8_factual.py`).
- **Word-Boundary Sealed-Split Secrecy Scan:** **`0` leaks** across `dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, and `honesty_r9.md`.

---

## 2. Independent Verification of All External Astra Audit #1i (`#871`) Closures

| Finding ID | Independent Verification & Quantitative Evidence | Status |
|---|---|---|
| **`P0-D01`** (Shared Display-Rounded `N=250k` All-58 Pop Check, Tie Regression & Doc Sync) | (1) Independently reproduced ONE shared display-rounding step BEFORE constructing ALL 58 `N = 250,000` evaluation + `250,000` reference population features, centering means, empirical pools, and tie-averaged midranks across both splits: **`max r^2 = 3.353938e-05 <= 0.001`** (`0 / 1,044` exceedances; frozen test streams verified at `4.060e-5 <= 0.001`). (2) `test_numeric_notes_display_rounding_tie_regression` PASSED inside the full pytest run. (3) Verified `protocol_r9.md §1.3` & `dgp_manifest_r9.md` sync verbatim: no stale `"value-blind spline"` claim, exact fitted-control-by-target matrix frozen, honest MC empirical-tolerance qualification, explicit auxiliary per-split mean label alongside primary pooled 108-comparison mean, and `4.060e-5` displayed-value provenance cited accurately. | **CLOSED** |
| **`P0-D02`** (ALL 12 Astra #1i `(i)–(xii)` AST Mutations + Full Producer-to-Consumer & Exemption Pinning) | **`13 / 13` real-file & synthetic Astra #1i `(i)–(xii)` mutations CAUGHT (`0` escaped)** while preserving **`0` production FPs**: `(i)` `fold_kwargs_list.reverse()` before dispatch, `(ii)` `va = va[::-1]` inside consumer loop, `(iii)` `k = 0` overwrite inside loop, `(iv)` `fk.mu0_va = fk.mu1_va`, `(v)` `mu0_qf[k] = 0.0`, `(vi)` `fk = None` before dispatch, `(vii)` `@(lambda f: f)` decorator on `_fit_outer_fold_universe`, `(viii)` swapped `ProcessPoolExecutor` import origin, `(ix)` `tinyoncbert.py::main` `parser.parse_args([], namespace=None)`, `(x)` separate function mutating `_LAZY_EXPORTS` in `oci/__init__.py`, `(xi)` replacement non-frozen `BlockFeatures` + `merge_block_features` in `neural_text.py`, `(xii-a)` `import os as dataclasses` alias & `(xii-b)` relative `from .schema import ...` in `round8_factual.py`. | **CLOSED** |
| **`P0-D04`** (ALL `§3.3 B–E` Independent Custody Anchor, Prediction-Less Refusal, Closed 96-Key ACTIVE Record, `tol=0.0`, & Nested Diagnostic Schemas) | (1) Positive `48/48` M1j registry-pinned-custody `ACTIVE` replay certifies **`authoritative_sealed_verified = True`** & **`emission_commitments_verified = True`**. (2) **`§3.3 B` unpinned caller ledger:** passing caller `emission_commitments` without registry pin strictly yields `authoritative_sealed_verified = False` & `emission_commitments_verified = False`. (3) **`§3.3 E` prediction-less `ACTIVE` merge:** `predictions_dir=None` strictly raises `ValueError`. (4) **`§3.3 C` closed 96-key ACTIVE record & `tol=0.0` (`9 / 9` attacks REJECTED):** extra `oof_selection` on record, extra `riesz_weights_arm0` on record, `5e-10` weight bump (`tol=0.0`), dropped `suite`/`seed`/`runtime_sec`/`peak_vram_gib`, negative `runtime_sec = -1.5`, negative `peak_vram_gib = -0.2`. (5) **`§3.3 D` nested diagnostics & MIL enums (`5 / 5` attacks REJECTED even WITH freshly matched pinned custody ledger!):** `riesz_weights_arm0="str"`, `riesz_weights_arm0={"a": -0.5, "b": 1.5}`, `rmst_support_lrt_diag=True`, `oof_selection=123`, `neural_mil_mode="bogus_mode"`. | **CLOSED** |
| **`P1-D08`** (Residual-Guard Discontinuity, Omitted-Residual `Delta_num`, Adaptive-Projector Scope, & Full-Block `Q_B`) | Verified `theory_notes_r9.md §4.1`: explicit full-block $Q_B(v) = n_{\text{tr}}\|U_{\perp,:\text{df}_{\text{eff}}}^\top v\|_2^2$ & `chi2.isf(0.01/max(M_blocks, 1), df=df_eff)`; `guard_stable := (abs(sigma_e - 1e-8) > 100*eps) and (abs(sigma_r - 1e-12) > 100*eps)` evaluated FIRST (verified catches `1.000002e-12` and `9.99985e-13` while passing `1.203e-4`); well-defined `r_active=False` branch `100*eps*kappa_perp*max(Q_B, 1)` (incl. `sigma_r=0`); explicit fixed-subspace restriction vs adaptive-projector inverse-norm conditioning; all 4 fixtures locked for M2 (and already synced in Track A `r9-impl-a @ e2f865af`). | **CLOSED** |
| **`P1-D09`** (Regime C Stage-0 Case U-B, 14-Key Fold Metrics, Per-Row Horizon Dispatch, Boundary Branches, & Harmonized `r9_pred_digest_v2`) | Verified `theory_notes_r9.md §2.4–2.5` & `protocol_r9.md §3`: complete raw-data Case U-B verification across Regime B Stage 0, Regime C Stage-0 `class == 0` (ineligible folds & zero-horizon rows), and Regime C Tier-1 crossover; exact `lo == hi` on `class == 2` (supported & full-horizon rows); Stage-1 global-demotion precedence over Case U-A/all-full demotion; 14-key `fold_arm_tr_support_metrics` (`min_elig_t_raw_tr` authenticating exact `t_fb_tr == min(t_pool_tr, min_elig_t_raw_tr)`); per-row `ctx_row_t_max_arm0/1` & `ctx_row_horizon_class_arm0/1`; all 4 boundary branches (zero-arm `[-H, +H]`, `n <= 1` `s_L = s_U = 0.0`, zero/empty targeting weights -> `1.0`, float64 translation boundary qualification near `1e-7 * ctx_outcome_scale`); and 100% harmonized 7-section `r9_pred_digest_v2` matching actual `oof_selection`, nested `rmst_support_lrt_diag`, and `stratified_assumptions` (already synced in Track B `r9-impl-b @ fdec30f7`). | **CLOSED** |
| **`P2-N01` & `P2-D03`** | Verified per-nonzero-entry normal-range lower bound `min_{Y_i != 0}|Y_i| >= 1e-250` cleanly excludes `(-1, 1, 2^-1074)` (`min_nz = 4.94e-324 < 1e-250`); verified `honesty_r9.md` M1j SHA-256 sync (`12c98d55...`) + transparent `#872`/`#873` dev-only unlock exception in `protocol_r9.md §5` and `honesty_r9.md`. | **CLOSED** |

---

## 3. Pytest Verification Summary

- `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py tests/test_round8_guard.py tests/test_round7_guard.py -q`: **`168 passed in 652.85s`** (`144` Round 9 + `13` Round 8 guard + `11` Round 7 guard; `0` failures, `0` skips).
- `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q`: **`1 passed, 49 deselected in 202.46s`** (archived R5 merger non-regression intact).

---

## 4. Sign-Off

- **M1j Internal Audit Verdict:** **`[APPROVED: M1j_INTERNAL_AUDIT]`** (`0` open P0/P1 findings; `0` AST FPs; `0` sealed leaks; `adv_r9_sealed_runs: 0`).
- **Next Gate:** Clean tracked M1j lock commit (`git_dirty=False`) + `honesty_guard_log.md` Entry 38 (binding external `honesty_r9.md` SHA-256) -> **`[APPROVED: R9_DEV_UNLOCK]`** (`adv_r9_dev` ONLY under `#872`/`#873`; **`adv_r9_sealed` remains unconditionally sealed at `runs: 0` until External Astra Audit #2 at M3**).
