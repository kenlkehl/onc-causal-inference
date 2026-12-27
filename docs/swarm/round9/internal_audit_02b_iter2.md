# Round 9 Internal Audit — Milestone 2b Iter-2 Integrated Audit (`internal_audit_02b_iter2.md`)

- **Auditor:** `auditor-r9` (Strict Read-Only on `oci/`, `benchmarks/`, `scripts/`, `tests/`)
- **Audited Integrated Commit:** `49bddd3f726fc45fa01ecb36c2478041d9c09b27` (`swarm/r9-impl-b`, Iter-2 merge of Track A `6845b1b1` + Track B `4d86c6d7` on M1j lock `c8370880`)
- **Audit Mode:** Immutable archived snapshot (`oci/`, `benchmarks/`, `tests/` at `49bddd3f`) run in parallel with Sweep 3 and External Astra Audit #2a (`#919`) with zero interference on live worktrees.
- **Sealed-Split Integrity Status:** **`adv_r9_sealed_runs: 0`**; **ZERO** estimator fits on `adv_r9_sealed`, `adv_r9_prose_sealed`, or any retired sealed suite (`R1..R8`, `Power`).
- **Verdict:** **`[HOLD_FOR_ITER3: M2b_INTERNAL_AUDIT_ITER2]`** — Independently reproduces `0` M1j AST violations, `0` active `np.empty(`, `0` executable shortcut hits, `9/9` Gate 6 strict invariance probes (incl. Probe 6), `0.0` `P0-F01` State-S3 singleton/duplicated/reversed query-batch independence, `7/7` hostile edge cases, and exact component invariances on `arm_calibration` (`2.22e-16`), `wide_screen` (`corr=True`), and `followup_support` (`interaction_screen=True`). Concurs with External Astra Audit #2a (`#919`, `HOLD`: 6 P0, 9 P1, 2 P2) and adds **1 additional bare-`V35_BASE` leak (`HG9-G2-1c`: `phrase_adjustment.py`)** plus **1 Probe-6 margin watchlist (`M2b-W1`)** for Iter-3 closure before M3 pre-freeze.

---

## 1. Diff Scope, Static Security & Anti-Shortcut Audit (`4635e7a8..49bddd3f` & `c8370880..49bddd3f`)

| Check | Scope / Result | Status |
|---|---|---|
| **Iter-2 Diff Scope (`4635e7a8..49bddd3f`)** | `12` files (`+3,270 / -355`): `9` files in `oci/swarm_pipeline/`, `3` test files in `tests/`; **`0` bytes** in `benchmarks/`, `scripts/`, `docs/`, `tests/test_adversarial_healthcare_r9_dgps.py`, or retired suites vs M1j lock `c8370880` | **PASS** |
| **M1j Frozen `anti_cheating.py` SHA-256** | `2f7aade0bd3546cd875cfba6b7e5057398bbce09656bb98e2502690fd89df81a` (exact match) | **PASS** |
| **M1j AST Perimeter** | `audit_estimator_source(["oci/swarm_pipeline"])`: `passed=True`, **`0` violations** across all `31` files | **PASS** |
| **Active `np.empty(` Scan** | All `26` active V3.5+ / Round 9 modules in `oci/swarm_pipeline/`: **`0` occurrences** | **PASS** |
| **Executable `HG9-LD1..LD4` / Shortcut Scan** | AST-stripped scan for `adv_r9_*` law IDs, suite strings, hardcoded EHR section headers, `notes[-1]`/`notes[-2]`: **`0` hits** | **PASS** |

---

## 2. Independent Component, Edge-Case & `P0-F01` Stress Verification (`49bddd3f`, `440.2s`)

| Independent Stress Check | Observed Result on `49bddd3f` | Status |
|---|---|---|
| **`arm_calibration._fit_beta_calibration_binary`** | Label-swap symmetry `(p, y) <-> (1-p, 1-y)`: **`max_err = 2.22e-16`** (1 ULP); constant `p = 0.5` + all-zero `y = 0` returns finite parameters *(note Astra `#919` `P1-03` on constrained box optimization vs post-clipping)* | **PASS** *(see `P1-03`)* |
| **`wide_screen.select_columns(use_correlated_screen=True)`** | Correlated 60-col block (`n=240`) triggers Ledoit-Wolf sphericity -> `reduced (8/60)`; **EXACT** column-permutation invariance, **EXACT** negative-affine (`-2.5*Y+100`) invariance, **EXACT** treatment-swap invariance; `n=68 < 80 -> small` (all columns kept) | **PASS** |
| **`followup_support.screen_followup_support(interaction_screen=True)`** | Detects synthetic 2-way `(X[:,0] > 0 & encounter present)` RMST wall via `block_index_gbdt2` (`p_adj = 5.817e-03`); **EXACT** column-permutation invariance, **EXACT** singleton query-batch independence, **EXACT** `2.5x` horizon scaling invariance *(note: fold-0 outcome perturbation confirmed global landmark-selection sensitivity, matching Astra `#919` `P0-01`!)* | **PASS** *(see `P0-01`)* |
| **`P0-F01` State-S3 Query-Batch Independence** (`n_ctx=160`, multimodal cont, unseen query missingness) | `singleton_0`, `singleton_5`, `dup_00`, `rev_50` all remain **State S3**, pass full-arg `validate(...)` + `digest(..., strict=True)` + `json.dumps(extra, allow_nan=False)`, with **exact `0.0`** max error on `mu0`/`mu1`/`cate`/`ate` and **`0`** `unseen_modality_capture_query_mask` mismatches | **PASS** |
| **Hostile Numerical Edge Cases (`7/7`)** | `n1=0` (fail-closed `ValueError`), `n1=1` (sparse 1-fold S1 `n_folds_effective=1`), tiny-`n=12` binary/continuous/RMST (clean S1 `insufficient_sample_size`), `NaN`+all-zero+empty-notes+const `Y=3.14` (clean S2 `ate=0, ptp=0`), all-zero binary `Y=0` (clean S2): **7/7 PASS** with full-arg `validate` + `digest(strict=True)` + `allow_nan=False` | **PASS** |

---

## 3. Independent Gate 6 Reproduction (`run_r9_strict_invariance_probes`, `49bddd3f`, `803.55s`)

Executed verbatim against frozen `V35_BASE@f6421215` (`8111175c784a...`): **`9/9 PASS` (`rep.passed == True`)**.

| # | Frozen Mandatory Probe | Key Metric(s) on `49bddd3f` | vs Iter-1 (`4635e7a8`) | Status |
|---|---|---|---|---|
| 1 | `treatment_swap_equivariance` | `max_norm_err = 2.14e-08` (`bin = 2.14e-08`, `cont = 8.21e-10`) | `1.08e-08` | **PASS** |
| 2 | `continuous_affine_equivariance` | `max_norm_err = 1.36e-08` (`neg = 2.85e-09`, `neg ate = 2.75e-15`) | `1.95e-08` | **PASS** |
| 3 | `column_permutation_and_coding_invariance` | **`max_err = 1.72e-08`** (`cate/ate = 2.88e-12`, tol `2e-3`) | **`1.35e-03 -> 1.72e-08`** *(78,500x tighter!)* | **PASS** |
| 4 | `query_batch_independence` | **`max_err = 0.0`** (`mu0 = 0.0`, `mu1 = 0.0`, `cate = 0.0`) | `0.0` | **PASS** |
| 5 | `confounded_null_and_prognostic_pair_falsification` | All 4 sub-checks PASS (`rev_gap = 1.35e-03`, `false_het_sd <= 3.47e-18`) | `6.62e-04` | **PASS** |
| 6 | `text_note_order_and_boilerplate_invariance` | `note_order = 0.0`, `boilerplate_shift = 5.90e-04` (tol `0.05`) | `3.53e-03` | **PASS** |
| 7 | `small_n_stability` | `bin ate_err = 0.0421`, `cont ate_err = 0.1121` (`coh <= 1.11e-16`) | `0.0487` / `0.1066` | **PASS** |
| 8 | `rmst_swap_and_horizon_equivariance` | `swap = 4.67e-16`, `horizon_scale = 2.06e-14` (tol `2e-3`) | `5.55e-16` / `3.30e-12` | **PASS** |
| 9 | **`high_dim_noise_do_no_harm_multiseed` (Probe 6)** | `mean_pehe_clean = 0.2791` (`-10.9%` vs `0.3131`); `mean_pehe_noisy = 0.3380` (**`-31.9%`** vs `0.4962`); `all_noisy_nonflat_078 = True`; `3/5 <= 0.68 * flat`; `5/5` ATE (`mean 0.0754 / 0.0726`) | `0.2731 / 0.3306` (`4/5 -> 3/5 <= 0.68*flat`, see `M2b-W1`) | **PASS** |

---

## 4. Additional Internal Audit Findings & Iter-3 Checklist Additions

In addition to fully concurring with External Astra Audit #2a (`#919`: `P0-01..P0-06`, `P1-01..P1-09`, `P2-01..P2-02`) and Honesty Guard (`#918` `HG9-G2-1b`), `auditor-r9`'s manual diff review of `c8370880..49bddd3f` identified:

1. **`HG9-G2-1c` (NEW — Expands `P0-04` / `HG9-G2-1b` Bare-`V35_BASE` Isolation):**
   - `oci/swarm_pipeline/phrase_adjustment.py:111, 270, 297` still executes `strip_copy_forward_blocks_for_numeric(...)` AND adds the `"novel"` sentence view unconditionally inside `_parse_row()`, `_basis_parts()`, and `_lexical_matrix()` without opt-in `use_copy_forward_dedup` gating.
   - **Action (Iter-3):** Gate `phrase_adjustment.py` copy-forward stripping and `"novel"` view behind opt-in R9 flag alongside `unified_v3.py:1392–1452` (`_modality_balanced_screen_cols`), `unified_v3.py:10379` (`m_resmlp anti_symmetrize=True`), and `P0-04`'s shared primitives check. (Verified `encounter_features.py` is already cleanly gated behind `encounter_rich_features=False`!)
2. **`M2b-CV-1` (Independently Confirms Astra `#919` `P2-01`):**
   - `oci/swarm_pipeline/unified_v3.py:11934, 14494` sets `_R9_CANON_GRAM_TIEBREAK` without `try: ... finally: _R9_CANON_GRAM_TIEBREAK.reset(_r9_canon_tok)` — an exception inside `_fit_outer_fold_universe` leaks `True` to subsequent bare `UnifiedCausalPipelineV35()` calls in the same process.
3. **`M2b-W1` (Watchlist — Probe 6 Margin):**
   - While Gate 6 passes `9/9`, Probe 6's `n_seeds_noisy_le_068_flat` tightened from `4/5` (Iter-1) to `3/5` (exact `>= 3/5` floor) and Seed 2 `pehe_noisy / flat = 0.7597` (`<= 0.78` ceiling). Monitor Probe 6 margins closely during Iter-3 (`P0-05`/`P1-01`/`P1-02`/`P1-08`).
