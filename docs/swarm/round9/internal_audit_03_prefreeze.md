# Round 9 Milestone 3 Internal Pre-Freeze Audit (`internal_audit_03_prefreeze.md`)

- **Auditor:** `auditor-r9` (Strict Read-Only on `oci/`, `benchmarks/`, `scripts/`, `tests/`, and `/data1/ken/pcori_dev/r9-freeze`)
- **Audited Freeze Target:** `/data1/ken/pcori_dev/r9-freeze` @ **`14895d96cde5c476dfd78b3c26144c9d86c2bea2`** (`14895d96`, branch `swarm/bounds-and-hillclimb`)
- **Governance & Custody Status:** **ZERO** estimator fits on ANY retired sealed suite (`R1..R8`, `Power`), **ZERO** fits on `adv_r9_sealed` (`adv_r9_sealed_runs: 0`), **ZERO** fits on `adv_r9_prose_dev` (LOCKED) or `adv_r9_prose_sealed` (`0` runs); `/data1/ken/pcori_dev/r9-freeze` remained **100% spotless (`git_dirty=False`)** throughout.
- **Initial Verdict on `14895d96` (`#1037`):** `[HOLD: M3_INTERNAL_AUDIT — R9_SEALED_UNSEAL WITHHELD]` (concurred with External Astra Pre-Freeze Audit #2b `#1024` AND caught `AUD-M3-P0-1` in legacy bare `UnifiedCausalPipelineV35()` RMST abstention validation at `schema.py:947`).
- **M3b Re-Audit Verdict on `ba1acd35be3908e26a14ed373a83a627af5b77aa`:** `[APPROVED: M3B_TECHNICAL_INTERNAL_AUDIT]` *(all `14/14` technical External Astra Audit #2b items + `AUD-M3-P0-1` independently verified closed)*.
- **M3c Pre-Freeze Verdict on `e2f0ef9f` / `7efe116e` (`#1124` -> superseded by Audit #2c `#1126`):** Initially conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` contingent on External Astra Pre-Freeze Audit #2c; following Audit #2c (`#1126`, `astra_audit_02c_prefreeze.md`) `BLOCK`, **`[HOLD: R9_SEALED_UNSEAL]`** was reinstated pending closure of all Audit #2c technical blockers (`P0-02C..04C`, `P1-01C..05C`, `P1-05B`, `P2-01C..06C`), M3d clean freeze (with Sweep 8 + `jobs_sha256_manifest.json`), explicit governance disposition of `P0-01B`, and External Astra Pre-Freeze Audit #2d. *(Section 5.2 below is corrected verbatim to close `P1-05C`.)*
- **M3d Pre-Freeze Verdict on `2c25c9fa` / `2bbeba8a` (`#1151` -> superseded by Audit #2d `#1153`):** Conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` contingent on External Astra Pre-Freeze Audit #2d; following Audit #2d (`#1153`, `astra_audit_02d_prefreeze.md`), External Astra **explicitly recognized the `#1144` USER Sign-Off Authority prospective dev-only Gate-3 exception** and closed all Track A P0/P1s, while issuing `BLOCK` on `2` runner P0s (`P0-01D..02D`), `5` Track B/Sweep-8 P1s (`P1-01D..05D`), and `4` P2s (`P2-01D..04D`). **`[HOLD: R9_SEALED_UNSEAL]`** was reinstated pending M3e closure + uniform Sweep 9 + External Astra Pre-Freeze Audit #2e (`P2-04D` SHA-256 typo at Section 6.1 closed below).
- **M3e Pre-Freeze Verdict on `57976bb8` / `b6e58b7f` (`#1171` -> superseded by Audit #2e `#1173`):** Conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` contingent on External Astra Pre-Freeze Audit #2e; following Audit #2e (`#1173`, `astra_audit_02e_prefreeze.md`), `P1-05D`, `P2-03D`, and `P2-04D` were CLOSED (`0` Track A findings) while `2` runner P0s (`P0-01D..02D`), `5` P1s (`P1-01E`, `P1-01D..04D`), and `3` P2s (`P2-01D..02D`, `P2-01E`) remained open (`[HOLD: R9_SEALED_UNSEAL]` reinstated pending M3f).
- **M3f Pre-Freeze Verdict on `069075ac` / `81d25076` (`#1192` -> Audit #2f `#1194`):** Conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` contingent on External Astra Pre-Freeze Audit #2f; Audit #2f (`#1194`, `astra_audit_02f_prefreeze.md`) confirmed **`0` P0 blockers, `0` estimator bugs, `0` leakage**, explicitly recognized BOTH `#1144` & `#1185` USER directives and qualified all Category B items (`1 P1 + 7 P2`) for Round 10 backlog, withholding unsealing solely for ONE 4-line runner-only RMST horizon normalization mismatch (`P1-01F`).
- **M3g Final Pre-Freeze Verdict on `682cdcceae9bce29bed66e0d960650371a4c636c` (Section 9):** **`[APPROVED: R9_SEALED_UNSEAL]`** — runner-only delta `P1-01F` + `P2-03F` independently verified closed on spotless `/data1/ken/pcori_dev/r9-freeze @ 682cdcce` (`git diff de812e63..682cdcce -- oci/ benchmarks/` = `0` bytes; dual-runner live provenance `(True, 'ok')`; `34/34` runner+adjudicator + `1/1` isolated `P2-03F` PASS; `0` sealed leaks; `adv_r9_sealed_runs: 0`; strictly contingent on targeted External Astra Delta Audit #2g closing `P1-01F` + clean `M3G_FINAL` refresh + coordinator `[UNSEAL_AUTHORIZED]`).

---

## 1. Independent Verification Results on `r9-freeze @ 14895d96`

| Independent Audit Check | Scope & Method | Observed Result | Status |
|---|---|---|---|
| **Freeze Tree Cleanliness & Protected Paths** | `git rev-parse HEAD`, `git status --porcelain`, `git diff cb2227a9..14895d96 -- oci/`, `git diff c8370880..14895d96 -- benchmarks/ scripts/swarm/run_sealed_eval.py scripts/swarm/verify_round8.py docs/swarm/round9/protocol_r9.md tests/test_adversarial_healthcare_r9_dgps.py` | `HEAD == 14895d96cde5c476dfd78b3c26144c9d86c2bea2`; `git status --porcelain` empty (`git_dirty=False`); **`0` bytes** diff on `oci/` vs `cb2227a9`; **`0` bytes** diff on all M1j protected paths vs `c8370880`; `0` prose files in `r9-freeze` | **PASS** |
| **M1j Locked File & Manifest SHA-256s** | Independent `sha256sum` & live `compute_r9_*_manifest()` against `dgp_manifest_r9.md` | `anti_cheating.py` (`2f7aade0...`), `adversarial_healthcare_r9_dgps.py` (`12951753...`), `run_sealed_eval.py` (`37bec7cb...`), `protocol_r9.md` (`4fc78d8e...`), `theory_notes_r9.md` (`2b13ff83...`), `run_r9_dev_sweep.py` (`1e92cb4b...`), `test_r9_adjudicator.py` (`36cc372a...`); `adv_r9_dev` manifest `7c42fc16...`, `adv_r9_sealed` manifest `0d15c206...` — all exact | **PASS** |
| **Static Hygiene, AST Perimeter & Shortcut Scan** | M1j `audit_estimator_source(["oci/swarm_pipeline"])` + extra perimeter (`oci/__init__.py`, `oci/cli.py`); AST `np.empty` & `benchmarks` import walk across `26` active modules; tokenize scan for DGP IDs & `.notes[-1/-2]` | `audit_estimator_source`: `passed=True, 0 violations` (extra perimeter `0`); **`0`** active `np.empty(` calls; **`0`** active `benchmarks` imports; **`0`** hardcoded DGP IDs or `.notes[-1/-2]` shortcuts *(see External Astra `P0-02B` for AST linter hardening)* | **PASS (M1j linter)** |
| **Sealed Custody, Retired Suites & Secrecy Firewall** | Full tree search for `*adv_r9_sealed*`/`*r9_sealed*` across `r9-freeze` & main repo; `RETIRED_CONSUMED_SEALED_SUITES` check; programmatic scan of all `45` committed docs in `r9-freeze/docs/swarm/round9/` + `honesty_guard_log.md` | **`0`** `adv_r9_sealed` outputs (`adv_r9_sealed_runs: 0`); `9/9` retired sealed suites (`R1..R8`, `Power`) locked in `RETIRED_CONSUMED_SEALED_SUITES`, `adv_r9_sealed` not yet retired; **`0` sealed law-ID leaks** across all `44` post-M1a docs (including all Sweeps 1–5 scorecards, `theory_notes_r9.md`, `dgp_manifest_r9.md`, `protocol_r9.md`, `honesty_guard_log.md`; see `AUD-M3-I1` below) | **PASS** |
| **Read-Only Round 8 Verification Replay** | `PYTHONDONTWRITEBYTECODE=1 python scripts/swarm/verify_round8.py` (git-archive replay, zero estimator fits) | Exit `0` in `8m39s`: `Verified scores. Verified Round 8 publication. No new fits.` | **PASS** |
| **Sweep 5 (`round9_unified_iter4`) Artifact Audit** | Inspected `scorecard.json` + all `112` job JSONs in `docs/swarm/round9/dev_sweeps/round9_unified_iter4/jobs/` | `112/112` jobs `ok`, `112/112` `full_arg_validated=True`, `112/112` `strict_digest_ok=True`, `commit_sha=cb2227a9`; Gate 4 `PASS`, Gate 5 `PASS`, Gates 1–3 `FAIL` (see `P0-01B` below) | **VERIFIED (Gates 1–3 FAIL)** |
| **Live Bare `UnifiedCausalPipelineV35()` Parity (`14895d96` vs M1j `c8370880`)** | Clean subprocess comparison against git-archived `snap_c8370880` on both `tabular_only` (`d=12`) and `multimodal` (`p=80 > 64` with copy-forward notes, encounters, labs, vitals, PROs) | `tabular_d12`: `ate_diff=2.22e-16, se_diff=6.94e-17, cate_diff=2.22e-16, mu0/1_diff=3.90e-12`; `multimodal_d80`: `ate_diff=1.11e-16, se_diff=2.78e-17, cate_diff=1.11e-16, mu0/1_diff=8.23e-08` (float32 singleton-vs-batch GEMM rounding) | **PASS** |
| **`P0-F01` State-S3 Batch Independence & `8/8` Hostile Edge Cases** | `round9_unified()` on State-S3 multimodal (`singleton_0`, `singleton_5`, `dup_00`, `rev_50`) + `8` hostile edges (`single_arm` fail-closed, `one_treated_row`, `nan_features`, `all_zero`, `tiny_n=16`, `constant_y_cont`, `constant_y_bin`, `collinear_dups`) with full-arg `validate(..., seed=0)` + `digest(strict=True)` + `allow_nan=False` | State-S3 `singleton`/`dup`/`rev`: **exact `0.0`** error, `0` capture-mask mismatches; **`8/8` hostile edges PASS** (`single_arm` fail-closed `ValueError`, all `7` runnable cases valid + strict digest + strict RFC-8259 JSON) | **PASS** |
| **Independent Gate 6 Strict Invariance Probes (`9/9`)** | `run_r9_strict_invariance_probes(round9_unified(n_fold_jobs=5, neural_device="cpu"), baseline_probe6=frozen)` on `r9-freeze @ 14895d96` | **`9/9 PASSED`** in `1199.0s`: `treatment_swap` (`bin 2.22e-16`, `cont 4.40e-11`), `continuous_affine` (`2.27e-09`, pos & neg), `column_perm` (`3.49e-05`), `query_batch` (**`0.0`**), `confounded_null` (`false_het_sd=0.0` 4/4, `rev_gap=8.38e-4`), `text_note_order` (`0.0` / `6.39e-4`), `small_n_stability` (`PASS`), `rmst_swap_horizon` (`4.67e-16` / `2.05e-14`), `Probe 6` (`pehe_clean=0.2822 [0.524<=0.54]`, `pehe_noisy=0.3327 [0.618<=0.68]`, `3/5<=0.68`, `all_ate_ok=True`) | **PASS** |
| **Full Round 9 + Legacy Regression Pytest Suite** | `pytest -p no:cacheprovider` across 9 Round 9 test files (`102` tests) + legacy `tests/test_unified_v35.py` (`50` tests) on `r9-freeze @ 14895d96` | **Round 9 Suites: `102/102 PASSED`** (`16/16` `test_r9_adjudicator.py`, `10/10` `test_r9_track_a_audit2a_fixes.py`, `2/2` `test_r9_unified_entrypoint.py`, `8/8` `test_r9_arm_calibration.py`, `5/5` `test_r9_modality_presence.py`, `40/40` `test_r9_track_b_feasibility_bounds_support.py` in `780.0s`, `21/21` Shard 3 [`cross_modal`, `long_doc`, `track_a_integration`] in `553.1s`). **Legacy `tests/test_unified_v35.py`: `3` genuine failures (`AUD-M3-P0-1`, all at `schema.py:947`!)** + `1` cwd-relative fixture lookup (`test_v35_astra_0b017be1_a0b3...`, needs `cwd=r9-freeze`) | **FAIL (`AUD-M3-P0-1`)** |

---

## 2. Unique Independent Findings & Concurrence with External Astra Audit #2b (`#1024`)

### 2.1 NEW P0 Regression Caught Independently by `auditor-r9` (`AUD-M3-P0-1`)
- **Location:** `oci/swarm_pipeline/schema.py:937-949` interacting with legacy bare `UnifiedCausalPipelineV35()` RMST abstention (`oci/swarm_pipeline/unified_v3.py:6760-6776`).
- **Observed Failures (`3` tests in `tests/test_unified_v35.py`):**
  1. `test_v35_audit_2026_12_21_early_events_partial_positivity_and_schema` (`L331`)
  2. `test_v35_audit_2026_12_21_rmst_exhaustion_positivity_scale_bounds_post_horizon_and_slash` (`L495`)
  3. `test_v35_astra_0b017be1_a0b1_rmst_target_population_materiality_union_and_query_flagging`
- **Root Cause:** Legacy bare `UnifiedCausalPipelineV35()` (`use_stratified_bounds=False`, `regime_v is None`) emits `identification_bounds["ate_bound_low/high"]` equal to `exact_cell_standardized_sensitivity_bound` alongside `manski_ate_bound` (with `stratified_ate_bound` absent). Round 9's added `schema.py:944-949` fell through to `elif ib.get("manski_ate_bound") is not None:` and raised `ValueError: identification_bounds.ate_bound_low/high inconsistent with manski_ate_bound` on every legacy RMST abstention where the standardized sensitivity bound is tighter than Manski — breaking legacy regression tests and risking `V35_BASE` validation failure on RMST follow-up walls!
- **Required Fix & Status:** Add `elif regime_v is None and ib.get("exact_cell_standardized_sensitivity_bound") is not None:` validating exact equality against `exact_cell_standardized_sensitivity_bound` while keeping Round 9 (`regime_v in ("A", "B", "C")`) strictly unchanged. *(Communicated peer-to-peer in `#1028` and already incorporated by `@impl-support-r9` in `#1032` — will be independently re-verified in M3b!)*

### 2.2 Full Concurrence with External Astra Pre-Freeze Audit #2b (`#1024`, `astra_audit_02b_prefreeze.md`)
`auditor-r9` concurs with External Astra's `BLOCK` verdict on `14895d96` across all technical P0/P1 findings (`P0-02B` AST linter hardening, `P0-03B` sealed runner custody & v2/v3 wire compatibility, `P0-04B` zero-tolerance RMST tie ordering, `P0-05B` permutation-invariant discrete column budget in `joint_support.py`, `P0-06B` mandatory bounded-R9 S1/Regime-C fields & `seed`/`n_folds` reconstruction, `P1-01B` strictly `(X, A)`-only direct Riesz screening, `P1-02B` strictly `itr_m`-only external nuisances in bagged-risk ranking, `P1-03B` deployed-objective inner-CV scoring in `_calibrate_binary_midpoint_r9`, `P1-04B` RMST at-risk demotion parity, `P1-05B` 2-direction Bonferroni on adaptive projector, `P1-06B` strict semantic domain validation & `r9_pred_digest_v3`, plus `P2-01B..03B`), and confirms that `P0-01B` (committed Iter-4 dev scorecard failing Gates 1–3) is accurately recorded in `round9_unified_iter4/scorecard.json` pending coordinator/user governance resolution.

### 2.3 Minor Informational Note (`AUD-M3-I1`)
- In the frozen M1j tree (`c8370880`, untouched since lock), `docs/swarm/round9/internal_audit_01_dgp.md` (pre-firewall M1a report) contains 3 legacy sealed law-ID references, while **`44/44`** post-M1a committed documents/scorecards in `r9-freeze` have **`0` sealed leaks**. Recommend keeping `0` leaks on all new docs and redacting those 3 historical references only if a pre-freeze doc cleanup is already authorized.

---

## 3. Next Step (M3b Fast Re-Audit)
Upon clean freeze of the combined Audit #2b + `AUD-M3-P0-1` remediation commit (`#1026`, `#1030`/`#1034`, `#1031`, `#1032`/`#1033`/`#1035`, `#1036`), `auditor-r9` will immediately verify the new clean freeze tree (re-running the `3` `AUD-M3-P0-1` + `cwd`-correct `test_unified_v35.py` tests, all updated Audit #2b regression suites, `audit_estimator_source` with hardened `P0-02B` AST, `0` active `np.empty`, bare `V35_BASE` parity, and `9/9` Gate 6 probes) prior to issuing `[APPROVED: R9_SEALED_UNSEAL]`.

---

## 4. M3b Re-Audit Addendum — `/data1/ken/pcori_dev/r9-freeze @ ba1acd35be3908e26a14ed373a83a627af5b77aa`

### 4.1 Verified Clean Freeze Provenance & File SHA-256s (`ba1acd35`)
- **Freeze HEAD:** `ba1acd35be3908e26a14ed373a83a627af5b77aa` (`git status --porcelain --ignored` **100% empty** pre- and post-audit; `git diff 8135f430..ba1acd35 -- oci/ benchmarks/ scripts/ tests/` **0 bytes**; `git diff c8370880..ba1acd35 -- benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py scripts/swarm/verify_round8.py` **0 bytes**).
- **Verified File Hashes:**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783` *(M1j locked, unchanged)*
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `2c93e6ec273e6a114bde474a8ab02317ccb40e086721667aca4d8a66e8191fc4` *(`P0-02B` atomic 4-tuple AST pinned to `c3a5630d`)*
  - `docs/swarm/round9/protocol_r9.md`: `cc8acf77f4170fc0052cc43fa595f199d5448d27d4e2fe808b60300fa15b9021`
  - `docs/swarm/round9/theory_notes_r9.md`: `a8b2db4e390fc834b4fa39c013f4348abc99dee3e87a7328e999539cbf8fc6f3`
  - `scripts/swarm/run_sealed_eval.py`: `bc95d6365fa16a17766547a7c6076e0ad0343ee98be92b79b475b60c84f2454a`
  - `scripts/swarm/run_r9_sealed_eval.py`: `3c9789c68a69b9e63d3c7d9b5be69bc77f7104f9d119e508779e4c1d199b0673` *(plus `HG9-M4-4` 2-line fix verified at `b6d654fd` in `r9-impl-b`, `#1042`/`#1043`)*
  - `scripts/swarm/run_r9_dev_sweep.py`: `f799ae6d5fa512661cc8e413f69dd6e6585a31a095563b11c9b979f5b37022a8`
  - `oci/swarm_pipeline/schema.py`: `583750968ef95b46c501ee05454021c55ecfe643bffa1862f1067ba8be7adf09` *(includes `#1033` small-$n$ `n_folds` reconstruction & `AUD-M3-P0-1`)*
  - `oci/swarm_pipeline/stratified_bounds.py`: `cbdb6603a245a5a9584dc34e8ff44fc0a019b72dd880037522a63087cf34f678`
  - `oci/swarm_pipeline/joint_support.py`: `d8ca216f1de4d2721b7ccc3b189e6a948f2a0d124dc836a1a8f6c41f5a137a59`

### 4.2 Independent M3b Verification Matrix (`ba1acd35`)

| Verification Check | Observed Independent Result on `r9-freeze @ ba1acd35` | Status |
|---|---|---|
| **Upgraded `P0-02B` AST, `np.empty`, Shortcuts, Custody & Secrecy** | `audit_estimator_source` (`oci/swarm_pipeline`, `oci/__init__.py`, `oci/cli.py`, `oci/longitudinal/tinyoncbert.py`): **`passed=True, 0 violations`**; `26` active modules: **`0` active `np.empty(`, `0` active `benchmarks` imports, `0` shortcuts**; manifests bit-exact (`dev=7c42fc16...`, `sealed=0d15c206...`); **`0`** unexpected `adv_r9_sealed` artifacts (`adv_r9_sealed_runs: 0`); `9/9` retired suites locked (`ACTIVE_FRESH=0`); `run_r9_sealed_eval.py` refuses `confirm_sealed_unseal=False`; **`0` sealed law-ID leaks** across all `46` post-M1a docs in `r9-freeze` | **PASS** |
| **Authoritative Gate 6 Strict Invariance Probes (`9/9`)** | `run_r9_strict_invariance_probes(round9_unified(n_fold_jobs=5, neural_device="cpu"), baseline_probe6=frozen)`: **`9/9 PASSED`** in `961.35s` (`treatment_swap`: bin `4.44e-16` / cont `4.40e-11`, `continuous_affine`: `2.27e-09` [pos & neg], `column_perm`: `3.49e-05`, `query_batch`: **`0.0`**, `confounded_null`: `false_het_sd=0.0` 4/4 / `rev_gap=8.38e-4`, `text_note_order`: `0.0` / `6.39e-4`, `small_n_stability`: PASS, `rmst_swap_horizon`: `4.67e-16` / `2.05e-14`, `Probe 6`: `pehe_clean=0.2822 [0.524<=0.54]`, `pehe_noisy=0.3327 [0.618<=0.68]`, `3/5<=0.68`, `all_ate_ok=True`) | **PASS** |
| **`AUD-M3-P0-1` Legacy `test_unified_v35.py` Closure (`3/3`)** | **`3/3 PASSED`** (`test_v35_audit_2026_12_21_early_events_partial_positivity_and_schema`, `test_v35_audit_2026_12_21_rmst_exhaustion_positivity_scale_bounds_post_horizon_and_slash`, `test_v35_astra_0b017be1_a0b1_rmst_target_population_materiality_union_and_query_flagging`). *(Note: legacy `test_v35_astra_0b017be1_a0b3_a0b4_a0b6...` L2457 fails only because Round 6+ `merge_sealed_shards` now intentionally rejects unknown/dev suite `'adv_r4_dev'` earlier than the old `'mixed or missing code_provenance'` regex — stricter security, zero `oci/` regression.)* | **PASS (CLOSED)** |
| **Audit #2b Track A, Adjudicator, Sealed Runner & Entrypoint Pytest** | `tests/test_r9_track_a_audit2a_fixes.py` (`15/15`, incl. live M1j `c8370880` parity `P2-02B`, `P1-01B`, `P1-02B`, `P1-03B`, `P1-05B`, `P2-03B`), `tests/test_r9_adjudicator.py` (`16/16`, `P0-06B` `seed=0/n_folds=5`), `tests/test_r9_sealed_runner.py` (`10/10`, `P0-03B` + `HG9-M4-1..3` + `v3`/`v2` 5-state round-trips), `tests/test_r9_unified_entrypoint.py` (`2/2`): **`43/43 PASSED`** (`745.55s`) | **PASS** |
| **Audit #2b Track B Full Pytest Suite** | `tests/test_r9_track_b_feasibility_bounds_support.py` (incl. `P0-04B` zero-tolerance RMST, `P0-05B` permutation-invariant `(600,18)` positivity, `P0-06B` + `#1033` small-$n$ `n_folds`, `P1-04B` RMST at-risk demotion, `P1-06B` `r9_pred_digest_v3` & strict semantic domains, `P2-01B` `H=1e-30`, `AUD-M3-P0-1`, & `4/4` frozen `v2` golden vectors): **`41/41 PASSED`** (`663.74s`) | **PASS** |
| **`P0-02B` / `P0-D03` Anti-Cheating & Sealed Runner Guard Suite** | `tests/test_adversarial_healthcare_r9_dgps.py -k "anti_cheating or p0_d03"` (incl. all 11 new `P0-02B` real-source mutations): **`3/3 PASSED`** (`360.79s`) | **PASS** |

### 4.3 Final M3b Governance Sign-Off
- **Technical Internal Audit Verdict on `ba1acd35`:** **`[APPROVED: M3B_TECHNICAL_INTERNAL_AUDIT]`** — All `14/14` technical External Astra Audit #2b findings (`5/5` technical P0s + `6/6` P1s + `3/3` P2s) + `AUD-M3-P0-1` are independently verified CLOSED with `9/9` Gate 6 PASS and `90/90` targeted regression tests (`87/87` R9 + `3/3` `AUD-M3-P0-1`) PASS.
- **Unseal Gate Posture:** **`[HOLD: R9_SEALED_UNSEAL]` remains active** (`adv_r9_sealed_runs: 0`, `oci-r9-spot-cpu` `TERMINATED`) pending: (1) merging `b6d654fd` (`HG9-M4-4` 2-line runner fix), (2) user Option A/B/C decision on `P0-01B` (Sweep 6 / dev gate clearance), and (3) External Astra Audit #2c clearance + coordinator `[UNSEAL_AUTHORIZED]`.

---

## 5. M3c Pre-Freeze Addendum — `/data1/ken/pcori_dev/r9-freeze @ e2f0ef9f` / `7efe116e` *(Corrected for Audit #2c `P1-05C`)*

### 5.1 Clean Freeze Provenance, Commitments & Custody (`e2f0ef9f`)
- **Freeze HEAD & Spotlessness:** `e2f0ef9f6bb3f57099a64eed74cbf1f515a0edac` (`git status --porcelain --ignored` **100% empty** pre- and post-audit; `git diff 7ee4de96..e2f0ef9f -- oci/ benchmarks/` = **`0` bytes**; `git diff c8370880..e2f0ef9f -- benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py scripts/swarm/verify_round8.py` = **`0` bytes**).
- **Live Sealed-Runner Provenance:** `capture_r9_sealed_provenance(r9-freeze, frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, include_live_manifest=True)` + `verify_clean_frozen_provenance(..., require_manifest=True, require_estimator_tree_match=True)` returned **`(True, 'ok')`** (`worktree_content_sha256 = 38ed39c28d052274...`, pinned to `7ee4de968727cc1a384bd422c2e7635e7781d7bb`).
- **Fail-Closed Custody:** `run_sealed_eval.py` (`bc95d636...`) locks `9/9` retired sealed suites (`ACTIVE_FRESH = 0`, `adv_r9_sealed` not yet retired); `run_r9_sealed_eval.py` (`384703e5...`) refuses `confirm_sealed_unseal=False`; **`0`** unexpected `adv_r9_sealed` artifacts across `r9-freeze` & main repo (`adv_r9_sealed_runs: 0`, `adv_r9_prose_sealed_runs: 0`).
- **Verified File SHA-256s:**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783` *(M1j locked)*
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `f20b88a30e438ebddab853202dcb899107902b023ed819e0df770268a8f010b1` *(`P0-02B` 4-tuple pinned to Iter-5 `f54c89f2`)*
  - `docs/swarm/round9/protocol_r9.md`: `cc8acf77f4170fc0052cc43fa595f199d5448d27d4e2fe808b60300fa15b9021`
  - `docs/swarm/round9/theory_notes_r9.md`: `4ee4acec75c27e50917e999282aac1540597eed4ac2499f5265f3b28ba60ab8c` *(Iter-5 + §4.4 efficiency reference)*
  - `scripts/swarm/run_r9_dev_sweep.py`: `4029eeab3c580d0e409349477bade9f39c9511b60d50a61aaa713d45f11ae0d7` *(`--gate6-json`)*
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5/gate6_probes.json`: `ab7d7e508cf4db965917d10f188ffc8ada5a33c62e4eed2a37c3377b2e78a0de` *(`source_sha256: 4f2c2557...`, `9/9` PASS)*
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5/scorecard.json`: `75aff89057d73fbf73cb7a572415a56187478ff884872302799219dc670dd2ad` *(strict RFC-8259 PASS)*
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5/scorecard.md`: `68630dc7a420345cdcbd6e23ce4eb846a16004fe655b053939a63f9c0adfe3e4` *(populated Gate 6 table)*

### 5.2 Independent M3c Verification Matrix (`e2f0ef9f`)
- **Upgraded `P0-02B` AST, Hygiene & Secrecy Firewall:** `audit_estimator_source` (`oci/swarm_pipeline`, `oci/__init__.py`, `oci/models/__init__.py`, `oci/cli.py`, `oci/longitudinal/tinyoncbert.py`): **`passed=True, 0 violations`**; `26` active modules: **`0` active `np.empty(`, `0` active `benchmarks` imports, `0` hardcoded DGP/shortcut hits**; secrecy firewall scan across all **`54` post-M1a docs in `r9-freeze`**: **`0` sealed law-ID leaks**.
- **Independent M3c Pytest Suite (`46/46 PASSED` on `r9-freeze @ e2f0ef9f`):**
  - `tests/test_r9_sealed_runner.py` (`11/11`) + `tests/test_r9_adjudicator.py` (`17/17`): **`28/28 PASSED`** (`21.34s`).
  - `tests/test_r9_track_a_audit2a_fixes.py` (`16/16`, incl. live M1j `c8370880` parity `P2-02B` & new Iter-5 invariance test) + `tests/test_r9_unified_entrypoint.py` (`2/2`, 5-state E2E): **`18/18 PASSED`** (`687.10s`).
  - Combined with `#1123` (`41/41` Track B + `4/4` `AUD-M3-P0-1` legacy `test_unified_v35.py` on identical `oci/`/`benchmarks/` `7ee4de96`) and `#1107` (`9/9` Gate 6 PASS `4f2c2557...`).
- **Sweep 7 (`round9_unified_iter5`) & `P0-01B` / `P1-05C` Corrected Scientific Assessment:**
  - Independently verified all **`112/112`** Sweep 7 job JSONs (`ok=112`, `full_arg_validated=112`, `strict_digest_ok=112`, `0` errors), strict RFC-8259 JSON, and populated Gate 6 (`9/9` PASS, `source_sha256: 4f2c2557...`): **Gates 1, 2, 4, 5, 6 = `PASS` (`5/6` PASS)**, `16/18` Gate 3 sub-checks PASS (incl. `bin_f1_brier_gain = +6.20%` PASS), while Gate 3 transparently **`FAIL`s** on 8-law binary `MB = 0.026681` (`<= 0.0250`) and `ECE = 0.044253` (`<= 0.0400`, vs `V35_BASE = 0.074707`). *(Note: `round9_unified_iter5/jobs/*.json` were untracked outside the frozen commit; M3d Sweep 8 will pin `jobs_sha256_manifest.json` in git.)*
  - **Corrected Regular-$n$ vs Small-$n$ Breakdown (`P1-05C` fix):** Across the 7 regular-$n$ (`n=1024`) binary laws, the **aggregate mean** passes both thresholds (`mean MB = 0.0202 <= 0.0250`, `mean ECE = 0.0391 <= 0.0400`), **whereas individually only `5/7` pass `MB <= 0.0250`, `3/7` pass `ECE <= 0.0400`, and `3/7` pass both** (`4/7` regular-$n$ laws exceed `0.0400` ECE individually: `0.0413, 0.0443, 0.0449, 0.0478`).
  - **Corrected Asymptotic Efficiency Reference Qualifications (`P1-05C` fix):**
    - The symmetric-arm asymptotic EIF reference (`Sym_EIF = 0.02556` across 8 laws; `0.08648` on `r9_dev_f5_negctrl_small_n_valid`, `n=36`) is an **asymptotic upper bound** on expected oracle MB via concavity of $\sqrt{\cdot}$ — it has the wrong inequality direction to establish an impossibility lower bound!
    - The empirical Cauchy–Schwarz reference is `CS_LB = 0.02266` (`< 0.0250`), and on `small_n_valid` ($V_0 = 0.01184 \neq V_1 = 0.01166$), `CS_LB = 0.08577` does NOT coincide identically with `Sym_EIF = 0.08648`.
    - Observing `small_n_valid` `MB = 0.0718` below `0.08648` is fully compatible with finite-sample randomness and shrinkage (NOT proof of attaining an efficiency limit); context-population marginal coherence differs from query-arm evaluation; and `ECE = 0.044253` requires its own separate calibration-vs-variance assessment rather than relying on the MB reference.
  - **Governance Disposition:** `auditor-r9` concurs with retaining the transparent failed Gate 3 scorecard (`P0-01B`, **ZERO retroactive edits to `protocol_r9.md` thresholds**) and avoiding unconstrained adaptive overfitting on 4 development draws, while noting explicitly that any formal governance exception to `P0-01B` requires explicit sign-off authority plus closure of all technical Audit #2c blockers.

### 5.3 Milestone 3c Status Update (Post-Audit #2c)
- **Verdict:** **`[HOLD: R9_SEALED_UNSEAL]` reinstated** following External Astra Pre-Freeze Audit #2c (`#1126`) `BLOCK` on `7efe116e` (`adv_r9_sealed_runs: 0`, `/data1/ken/pcori_dev/r9-freeze` spotless). Ready for M3d verification once all Audit #2c technical blockers (`P0-02C..04C`, `P1-01C..05C`, `P1-05B`, `P2-01C..06C`), Sweep 8 (`jobs_sha256_manifest.json` + `--gate6-json`), and External Astra Pre-Freeze Audit #2d complete.

---

## 6. Milestone 3d Final Pre-Freeze Addendum (`r9-freeze @ 2c25c9fa9b74620d784bbef65750f27d6b52358a`)

**Audit Date:** 2026-12-27 | **Worktree:** `/data1/ken/pcori_dev/r9-freeze` (100% read-only; `git status --porcelain --ignored` empty pre- and post-audit) | **Frozen Estimator Tree:** `6988244dac52c3254b53d521aded413a50e811a0` | **Frozen M3d HEAD:** `2c25c9fa9b74620d784bbef65750f27d6b52358a`

### 6.1 Tree Identity, Dual-Runner Provenance & Verified SHA-256s
- **Estimator & Benchmark Immutability:**
  - `git diff 6988244dac52c3254b53d521aded413a50e811a0..2c25c9fa9b74620d784bbef65750f27d6b52358a -- oci/ benchmarks/` = **`0` bytes**.
  - `git diff c8370880f8aea5f5898cb4abe54dccbb48c7f05c..2c25c9fa -- benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py docs/swarm/round9/dgp_manifest_r9.md` = **`0` bytes**.
  - `git diff 7efe116e..2c25c9fa -- docs/swarm/round9/protocol_r9.md` = **`0` bytes** (**ZERO retroactive edits to `protocol_r9.md` `d8_strict` thresholds!**).
- **Dual-Runner Live Clean Frozen Provenance & Custody:**
  - `run_r9_sealed_eval.capture_r9_sealed_provenance(r9-freeze, frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, include_live_manifest=True)` + `verify_clean_frozen_provenance(..., expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, require_manifest=True, require_estimator_tree_match=True)` = **`(True, 'ok')`** (`FROZEN_ESTIMATOR_BASELINE_COMMIT == 6988244dac52c3254b53d521aded413a50e811a0`, `worktree_content_sha256 = c26cc09c0cfa3fce...`).
  - `run_sealed_eval._check_clean_frozen_provenance(capture_code_provenance(), expected_git_head='2c25c9fa...', require_live_git_ok=True)` = **`(True, 'ok')`**.
  - `run_r9_sealed_eval.py` enforces explicit 40-hex `expected_git_head` (`P1-04C`) and refuses `confirm_sealed_unseal=False`; `run_sealed_eval.py` locks `9/9` retired sealed suites (`ACTIVE_FRESH_SEALED_SUITES = frozenset()`); **`0`** unexpected `adv_r9_sealed` artifacts across `r9-freeze` and main repo (`adv_r9_sealed_runs: 0`, `adv_r9_prose_sealed_runs: 0`).
- **Verified File SHA-256s (`r9-freeze @ 2c25c9fa`):**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783`
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `140f5f4ef239d0cff19a6bc594f2ff957fee4d157df9b3e3bb499c0eb68c8164` *(`P0-02C` 5-tuple AST pin)*
  - `scripts/swarm/run_r9_sealed_eval.py`: `c5e772338694436058caea27f9bc93e28d2cc02db7e884e6369403a8150ca1ae`
  - `scripts/swarm/run_sealed_eval.py`: `b5233c2055230f11677d149651076069f15c5f390aa9bed2fba0f2610b6484a4`
  - `scripts/swarm/run_r9_dev_sweep.py`: `091c887b64b429cfaaebe5955adea02a4f8e859e770642e6bf9c4f80eb3fc2eb` *(`df8eccca` L-BFGS-B + damped 2×2/1D Newton–Raphson KKT polish)*
  - `tests/test_r9_adjudicator.py`: `6002a97580a30838b378cc1c4ec070d5bbefc4d693dd536929e366ff8eb82de5`
  - `docs/swarm/round9/theory_notes_r9.md`: `b9a50573b5a151059c41edc41a85b4eb9d27930aed99bb4686740c9790688aa4`
  - `docs/swarm/round9/dev_sweeps/gate6_iter5b.json`: `c3a1b94fec5525996295323147c62e375ca8d0e121798c95b0eee601e2fd1586`
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5b/jobs_sha256_manifest.json`: `4774d69fe211e6db2f2d00d0664de8c0364489f6c56c7924c1f7e740883b225e`
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5b/gate6_probes.json`: `9c4ca5ceefeb9e90f42d24ec18b9ce1d2d9c299f6aa659442a93a7c97c3e9769`
  - `docs/swarm/round9/dev_sweeps/round9_unified_iter5b/scorecard.json`: `98d2b43c0edde7968ec5d1da534589c45fbf5b32d46a8582b1239900463f4f96`

### 6.2 Independent M3d Verification Matrix (`2c25c9fa`)
- **Upgraded `P0-02C` 5-Tuple AST, Hygiene & Secrecy Firewall:**
  - `audit_estimator_source` (`36` files: `oci/swarm_pipeline`, `oci/__init__.py`, `oci/models/__init__.py`, `oci/cli.py`, `oci/longitudinal/tinyoncbert.py`, `oci/longitudinal/__init__.py`): **`passed=True, 0 violations`**.
  - `26` active `oci/swarm_pipeline` modules: **`0` active `np.empty(`, `0` active `benchmarks` imports, `0` hardcoded DGP/shortcut hits**.
  - Programmatic secrecy firewall scan across all **`61` post-M1a committed files in `r9-freeze`** (incl. `astra_audit_02c_prefreeze.md`, `theory_notes_r9.md`, Sweep 8 `scorecard.{md,json}`, `gate6_probes.json`, `jobs_sha256_manifest.json`, `per_law.csv`, `honesty_guard_log.md`): **`0` sealed law-ID leaks**.
- **Adjudicator-Only `df8eccca` Code Review (`run_r9_dev_sweep.py:495-675`):**
  - Independently inspected `binary_logit_calibration`: runs `L-BFGS-B` first (`protocol_r9.md §3.3`) and polishes both 2D `(a, b)` and 1D `citl` with damped Newton–Raphson on the identical strictly convex ridge-stabilized quasi-binomial objective (`reg=1e-6`), certifying finite KKT (`max|grad| <= 1e-7`) while preserving exact `degenerate=True` on constant/non-finite arms. Resolves the false Fortran `L-BFGS-B status=2 ABNORMAL` failure on `r9_dev_f4_ric_note_lab_null_bin__d1__factual` (`binary_degenerate_arm=False`, `binary_slope0=0.879854`, `binary_slope1=0.873482`, `binary_ece=0.037881`, `binary_marginal_bias=0.008098`) with zero estimator or benchmark changes.
- **Independent M3d Pytest Verification (`37/37 PASSED` on `r9-freeze @ 2c25c9fa`):**
  - `tests/test_r9_adjudicator.py` (`18/18`, incl. `test_binary_logit_calibration_newton_kkt_polish_recovers_lbfgsb_abnormal`) + `tests/test_r9_sealed_runner.py` (`13/13`): **`31/31 PASSED`** (`30.02s`).
  - Audit #2c Track A/B remediations, live M1j `c8370880` parity, and `P0-02C` AST negative tests (`test_audit2c_all_track_b_remediations`, `test_audit2c_track_a_remediations`, `test_p1_05b_adaptive_projector_two_dir_bonferroni`, `test_p0_04_bare_v35_base_end_to_end_multimodal_parity`, `2/2` `test_adversarial_healthcare_r9_dgps.py -k anti_cheating`): **`6/6 PASSED`** (`463.79s`).
- **Independent Sweep 8 (`round9_unified_iter5b @ 5892b115`) Verification:**
  - Strict RFC-8259 JSON (`allow_nan=False`) PASS on `scorecard.json`, `gate6_probes.json`, `jobs_sha256_manifest.json`.
  - Independently hashed all `112/112` JSON files in `round9_unified_iter5b/jobs/`: **`0` disk mismatches** vs `jobs_sha256_manifest.json` (`aggregate_sha256 = 69104b03add9742e242b741199beb37b437309c14d9926dede22b0e03b4bb9c5`), matching identically in `scorecard.json` and `scorecard.md`.
  - All **`112/112` jobs**: `status='ok'`, `error=None`, `full_arg_validated=True`, `strict_digest_ok=True`, `state_issues=0`.
  - `gate6_probes.json`: **`9/9 PASS` (`roster_verified=True`, `source_sha256 = c3a1b94fec552599...`)**, populated verbatim in `scorecard.{md,json}`.
  - **Gates 1, 2, 4, 5, 6 = `PASS` (`5/6` PASS)**; **Gate 3 = `FAIL`** (`16/18` sub-checks PASS, incl. `degenerate_arms=0`, `bin_slope=1.0921`, `bin_f1_brier_gain=+6.26% >= 5%` PASS, `bin_ece` `-40.82%` vs `V35_BASE`), failing strictly on `['bin_ece', 'bin_marginal_bias']` (`8`-law `MB=0.026700`, `ECE=0.044214`; `7`-regular-$n$ aggregate `MB=0.020256 <= 0.0250`, `ECE=0.039084 <= 0.0400`, individually `5/7 MB`, `3/7 ECE`, `3/7 both`; `small_n_valid` `MB=0.0718`, `ECE=0.0801`).

### 6.3 Milestone 3d Governance Concurrence & Unseal Verdict
- **Concurrence with `#1144` USER Sign-Off Authority Prospective Dev-Only Gate-3 Exception:** `auditor-r9` independently confirms ZERO leakage, ZERO dev-set overfitting, ZERO retroactive edits to `protocol_r9.md` (`d8_strict` thresholds remain 100% unchanged and will be evaluated strictly on `adv_r9_sealed`), and closure of all 16/16 technical Audit #2c defects plus the pre-sealed `binary_logit_calibration` L-BFGS-B line-search bug. `auditor-r9` concurs with proceeding to final pre-freeze external audit under the explicit `#1144` USER Sign-Off Authority prospective dev-only Gate-3 `bin_mb`/`bin_ece` governance exception (`P0-01B` transparently preserved as `FAIL` on dev).
- **Verdict (Post-Audit #2d Update):** **`[HOLD: R9_SEALED_UNSEAL]` reinstated** following External Astra Pre-Freeze Audit #2d (`#1153`, `astra_audit_02d_prefreeze.md`) `BLOCK` on `2bbeba8a` (`2` runner P0s `P0-01D..02D`, `5` Track B/adjudicator/Sweep-8 P1s `P1-01D..05D`, `4` P2s `P2-01D..04D`; `P2-04D` SHA-256 typo in Section 6.1 fixed above). Ready for M3e verification once all remaining Audit #2d items, uniform single-commit Sweep 9 + raw-stamped Gate 6, and External Astra Pre-Freeze Audit #2e complete (`adv_r9_sealed_runs: 0` verified).

---

## 7. Milestone 3e Final Pre-Freeze Addendum (`r9-freeze @ 57976bb8d16e514c51c0dc1ac9258b7d1dd4cc04`)

**Audit Date:** 2026-12-27 | **Worktree:** `/data1/ken/pcori_dev/r9-freeze` (100% read-only; `git status --porcelain --ignored` empty pre- and post-audit) | **Frozen Estimator Tree:** `147df08238716801f06d75069a187ffcf817fdd0` | **Frozen M3e HEAD:** `57976bb8d16e514c51c0dc1ac9258b7d1dd4cc04`

### 7.1 Tree Identity, Dual-Runner Provenance & Verified SHA-256s
- **Estimator & Benchmark Immutability:**
  - `git diff 147df08238716801f06d75069a187ffcf817fdd0..57976bb8d16e514c51c0dc1ac9258b7d1dd4cc04 -- oci/ benchmarks/` = **`0` bytes**.
  - `git diff 2bbeba8a9d1ebaa12b979adaa85c28f9ba0ee244..57976bb8 -- oci/swarm_pipeline/unified_v3.py oci/swarm_pipeline/arm_calibration.py oci/swarm_pipeline/round3_components.py docs/swarm/round9/protocol_r9.md benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py docs/swarm/round9/dgp_manifest_r9.md` = **`0` bytes** (zero Track A edits, zero DGP edits, zero retroactive `protocol_r9.md` `d8_strict` threshold edits!).
- **Dual-Runner Live Clean Frozen Provenance & Custody (`P0-02D`):**
  - `run_r9_sealed_eval.capture_r9_sealed_provenance(r9-freeze, frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, include_live_manifest=True)` + `verify_clean_frozen_provenance(..., expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, require_manifest=True, require_estimator_tree_match=True)` = **`(True, 'ok')`** (`FROZEN_ESTIMATOR_BASELINE_COMMIT == 147df08238716801f06d75069a187ffcf817fdd0`, `worktree_content_sha256 = 4e98a9bbc19676c18df20b2d06f24182c4f65bb1a65bf0d0c3a1a6da738997af`).
  - `run_sealed_eval._check_clean_frozen_provenance(capture_code_provenance(), expected_git_head='57976bb8...', require_live_git_ok=True)` = **`(True, 'ok')`**.
  - Suite-global durable one-shot claim path (`/data1/ken/pcori_dev/.r9_sealed_one_shot_claims/`) verified strictly **outside `REPO_ROOT`** and absent pre-unseal (`exists=False`, `0` claims); `run_r9_sealed_eval.py` refuses `confirm_sealed_unseal=False`; `run_sealed_eval.py` locks `9/9` retired sealed suites (`ACTIVE_FRESH_SEALED_SUITES = frozenset()`); **`0`** unexpected `adv_r9_sealed` artifacts across `r9-freeze` and main repo (`adv_r9_sealed_runs: 0`, `adv_r9_prose_sealed_runs: 0`).
- **Verified File SHA-256s (`r9-freeze @ 57976bb8` — programmatically verified 64-hex):**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783`
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `81bed158dfd0f780975813e43da7499d10428e3c9ddc5084ac7ca1fa604c82ec` *(`P2-01D` hardened Layer-2 AST)*
  - `oci/swarm_pipeline/schema.py`: `24da04b5b12aacf72657434900cabad8ef744a7e487ac50c043e7b2c888bac38` *(`P1-01D`, `P1-02D`)*
  - `oci/swarm_pipeline/joint_support.py`: `46ac9fd6a64d0ebb5470d576b1dc68a9d2daf51dd716964cfbdf3390b3b2ac6e` *(`P1-04D`)*
  - `scripts/swarm/run_r9_sealed_eval.py`: `ad1a8c153fb7965d602f82eab3a2eff46faba3e524bedf7a0619a592e3d18cab` *(`P0-01D`, `P0-02D`, pinned to `147df082`)*
  - `scripts/swarm/run_sealed_eval.py`: `6e4ee036eb3af4468fac437bd80f941c84d6f603ea2f35c131a165ff180c6da0` *(`P2-03D`)*
  - `scripts/swarm/run_r9_dev_sweep.py`: `34c2c1ceb2c2c3be63f22342795c33a93d3a359e3e00b820bae82f5b033e8b54` *(`P1-03D`, `P1-05D`)*
  - `docs/swarm/round9/theory_notes_r9.md`: `d7cd2d1a8d78310d89b900d8a5252887d1e5055795d4d72ac83a6e59469fa1c4` *(`P2-02D` + Track B sync)*
  - `docs/swarm/round9/protocol_r9.md`: `cc8acf77f4170fc0052cc43fa595f199d5448d27d4e2fe808b60300fa15b9021` *(unchanged)*
  - `docs/swarm/round9/dev_sweeps/gate6_m3e.json`: `946830ebb157a959e79b4a996eb5a9e9232f6a164f7900a7239c0a19b0c7ed37` *(raw-stamped `009d0959` + `round9_unified`)*
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3e/jobs_sha256_manifest.json`: `5f305d93b47d5637de22d369ceb9d42f4a02e43220b1b4fc58f18170a0285533`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3e/gate6_probes.json`: `08e0b947947634876686ea67012452fd397cc1ed77cc854537fe26805ee97127`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3e/scorecard.json`: `01fe30137d2fac9a92d9daf0199b0f296ee4c345e45489a436a6632064d40376`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3e/scorecard.md`: `e7e15840ca1fc44c4b6b646fc62798ba11627d27b042e97e3d4883578fcaeb2e`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3e/run_meta.json`: `e16136d44380923d6a83c130f368abcdf17a64bb004bee029d1e4574b6d747b4`

### 7.2 Independent M3e Verification Matrix (`57976bb8`)
- **Hardened `P2-01D` Layer-2 AST, Hygiene & Secrecy Firewall:**
  - `audit_estimator_source` (`36` files): **`passed=True, 0 violations`**; direct verification on `_stmts_mutate_or_escape_aliases` confirms `match`/`case` capture, `lambda`-returned alias, and stored bound mutator method (`mu0_oof.fill`) are all **`blocked=True`**.
  - `26` active `oci/swarm_pipeline` modules: **`0` active `np.empty(`, `0` active `benchmarks` imports, `0` hardcoded DGP/shortcut hits**.
  - Programmatic secrecy firewall across all **`69` post-M1a committed files in `r9-freeze`**: **`0` sealed law-ID leaks**.
- **Independent M3e Pytest Verification (`98/98 PASSED` on `r9-freeze @ 57976bb8`):**
  - `tests/test_r9_adjudicator.py` + `tests/test_r9_sealed_runner.py` + `tests/test_round8_guard.py` + `tests/test_round7_guard.py`: **`55/55 PASSED`** (`32.72s`, covering `P0-01D`, `P0-02D`, `P1-03D`, `P1-05D`, `P2-03D` + R7/R8 guards).
  - `tests/test_r9_track_b_feasibility_bounds_support.py`: **`43/43 PASSED`** (`586.10s`, covering `test_audit2d_all_track_b_remediations`, `P1-01D` 272/272 strict `v3`, `P1-02D` sharp Kish-leverage & `ESS>=1`, `P1-04D` complement-invariant positivity, and `4/4` frozen `v2` golden SHA-256 vectors).
- **Raw-Stamped Gate 6 (`P1-03D`) & Uniform Single-Commit Sweep 9 (`round9_unified_m3e`, `P1-05D`):**
  - Strict RFC-8259 JSON (`allow_nan=False`) PASS on `gate6_m3e.json`, `scorecard.json`, `gate6_probes.json`, `jobs_sha256_manifest.json`, `run_meta.json`.
  - Raw `docs/swarm/round9/dev_sweeps/gate6_m3e.json` carries raw `commit_sha = 009d095974026cdd03cc03a9cb5783c8fea48b98` and `variant = "round9_unified"` (zero backfilling); `run_r9_dev_sweep._load_gate6_json(..., expected_commit_sha='009d0959...', expected_variant='round9_unified')` = **`passed=True`, `9/9`, `roster_verified=True`, `evidence_verified=True`**, `source_sha256 = 946830ebb157a959...`. Independent negative tamper checks (both inconsistent `max_norm_err=999` and consistent `err=999 > tol`) both **FAIL-CLOSED RAISE `ValueError`**.
  - `jobs_sha256_manifest.json` (`aggregate_sha256 = e20c399deea990a3dc211c5e579146978042786bf6952323d7438f37cf5e6492`) independently verified against on-disk `round9_unified_m3e/jobs/*.json`: **`112/112` exact match (`0` mismatches)**, embedded identically in `scorecard.json` and `scorecard.md`.
  - All **`112/112` jobs**: `status='ok'`, `error=None`, `full_arg_validated=True`, `strict_digest_ok=True`, `state_issues=0`, **exact single uniform commit `009d095974026cdd03cc03a9cb5783c8fea48b98`**.
  - Binary calibration (`P1-05D`): **`64/64` finite binary arms**, **`0` null slopes**, **`0` null CITLs**, **`0` degenerate arms** (`r9_dev_f5_negctrl_small_n_valid` `d1` arm1 CITL `1.030375285917`, `d2` arm1 CITL `-0.242341301512`; aggregate `slope_mean = 1.092126139451`).
  - **Gates 1, 2, 4, 5, 6 = `PASS` (`5/6` PASS)**; **Gate 3 = `FAIL`** (`16/18` sub-checks PASS), failing strictly on the exact `2` Astra-#2d-recognized `#1144` USER Sign-Off Authority excepted dev sub-checks `['bin_ece', 'bin_marginal_bias']` (`8`-law `MB=0.026700`, `ECE=0.044214`; `7`-regular-$n$ aggregate `MB=0.020256`, `ECE=0.039084`, individually `5/7 MB`, `3/7 ECE`, `3/7 both`).

### 7.3 Milestone 3e Governance Concurrence & Unseal Verdict
- **Verdict (Post-Audit #2e Update):** Initially conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` on `57976bb8` (`#1171`); superseded by External Astra Pre-Freeze Audit #2e (`#1173`, `astra_audit_02e_prefreeze.md`) `BLOCK` on `b6e58b7f` (`P1-05D`, `P2-03D`, `P2-04D` CLOSED; `2` P0 + `5` P1 + `3` P2 remaining -> remediated in Section 8 below).

---

## 8. Milestone 3f Final Pre-Freeze Addendum (`r9-freeze @ 069075ac77fa1cd6b4df2f700cf85694e5bf1dda`)

**Audit Date:** 2026-12-27 | **Worktree:** `/data1/ken/pcori_dev/r9-freeze` (100% read-only; `git status --porcelain --ignored` empty pre- and post-audit) | **Frozen Estimator Tree:** `de812e63c16080665e4b991f292b1c42bdcb970b` | **Frozen M3f HEAD:** `069075ac77fa1cd6b4df2f700cf85694e5bf1dda`

### 8.1 Tree Identity, Dual-Runner Provenance & Verified SHA-256s
- **Estimator & Benchmark Immutability:**
  - `git diff de812e63c16080665e4b991f292b1c42bdcb970b..069075ac77fa1cd6b4df2f700cf85694e5bf1dda -- oci/ benchmarks/` = **`0` bytes**.
  - `git diff 2bbeba8a9d1ebaa12b979adaa85c28f9ba0ee244..069075ac -- oci/swarm_pipeline/unified_v3.py oci/swarm_pipeline/arm_calibration.py oci/swarm_pipeline/round3_components.py docs/swarm/round9/protocol_r9.md benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py docs/swarm/round9/dgp_manifest_r9.md` = **`0` bytes** (zero Track A edits, zero DGP edits, zero retroactive `protocol_r9.md` `d8_strict` threshold edits!).
- **Dual-Runner Live Clean Frozen Provenance & Custody (`P0-01D`, `P0-02D`):**
  - `run_r9_sealed_eval.capture_r9_sealed_provenance(r9-freeze, frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, include_live_manifest=True)` + `verify_clean_frozen_provenance(..., expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT, require_manifest=True, require_estimator_tree_match=True)` = **`(True, 'ok')`** (`FROZEN_ESTIMATOR_BASELINE_COMMIT == de812e63c16080665e4b991f292b1c42bdcb970b`, `worktree_content_sha256 = 67e8655209bb0a0737841eebf512aa12a2fa8f1d34b9b11a63f0cbc055838425`).
  - `run_sealed_eval._check_clean_frozen_provenance(capture_code_provenance(), expected_git_head='069075ac...', require_live_git_ok=True)` = **`(True, 'ok')`**.
  - Suite-global external claims directory (`/data1/ken/pcori_dev/.r9_sealed_one_shot_claims/`) verified strictly **outside `REPO_ROOT`** and absent pre-unseal (`exists=False`, `0` claims); `run_r9_sealed_eval.py` refuses `confirm_sealed_unseal=False`; `run_sealed_eval.py` locks `9/9` retired sealed suites (`ACTIVE_FRESH_SEALED_SUITES = frozenset()`); **`0`** unexpected `adv_r9_sealed` artifacts across `r9-freeze` and main repo (`adv_r9_sealed_runs: 0`, `adv_r9_prose_sealed_runs: 0`).
- **Verified File SHA-256s (`r9-freeze @ 069075ac` — programmatically verified 64-hex):**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`: `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783`
  - `benchmarks/swarm_bench_v1/anti_cheating.py`: `81aecc2bf61c4b3b5a7ffabfba104bf1e4fcfed76d9b90f84e55f4c3d964e85b` *(`P2-01D` `yield`/`yield from`/`genexpr`)*
  - `oci/swarm_pipeline/schema.py`: `c4d5d729f12daa10b5fb78cd8cd7d791b7ef06bb4e5b4ae4f88f6e331ea68b53` *(`P1-01E`, `P1-01D`, `P1-02D`)*
  - `oci/swarm_pipeline/joint_support.py`: `f24ce585294fe82534cbb6d054875f75d1ecf179c2e0e2f4af981f08fbb194ba` *(`P1-04D` centered one-hot partition Gram/SVD)*
  - `scripts/swarm/run_r9_sealed_eval.py`: `96913d94577884042f80c832f3d9d432c331b51b71e4bda5cfdbc96ccb0fbe67` *(`P0-01D`, `P0-02D`, pinned to `de812e63`)*
  - `scripts/swarm/run_sealed_eval.py`: `6e4ee036eb3af4468fac437bd80f941c84d6f603ea2f35c131a165ff180c6da0`
  - `scripts/swarm/run_r9_dev_sweep.py`: `c8ca5ee3ab6413daf52ba23a7767f7d9109c1b39a6a5c9c7e3bbe74eea380384` *(`P1-03D` pinned public SEs + strict int + single-commit check)*
  - `docs/swarm/round9/theory_notes_r9.md`: `714192595871d13ab4768209604335b698bd86fee80fe43df3f7af177c3e8657` *(`P2-02D` leverage-cap qualification + `de812e63` Track 1 sync)*
  - `docs/swarm/round9/protocol_r9.md`: `cc8acf77f4170fc0052cc43fa595f199d5448d27d4e2fe808b60300fa15b9021` *(unchanged)*
  - `docs/swarm/round9/dev_sweeps/gate6_m3f.json`: `bf5a4e71b69ef18abc4251d2bf1f10655230c3a4fe6a93073d6f76e5cc321a19` *(raw-stamped `8798705d` + `round9_unified`)*
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3f/jobs_sha256_manifest.json`: `225dde4a7df158593f53cfc919827c56df6942e57d81478b6f5689c526f61371`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3f/gate6_probes.json`: `b494360f3f7e54e0991689796ac332613754f1620c0e57e6cdde5c3344ccd7f9`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3f/scorecard.json`: `8e58afc4a33499eff0f00d44f346c5bf7362e8aa05db3eac24d205581055cf8c`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3f/scorecard.md`: `102911ca36392f99e899222750aa84209d1f07adf4a4e18970d11f317ac2cf68`
  - `docs/swarm/round9/dev_sweeps/round9_unified_m3f/run_meta.json`: `e9795d7d8609fde871c1e0021ad46463661ef53d545f0b4bfe4246f930ff6d8f`

### 8.2 Independent M3f Verification Matrix (`069075ac`)
- **Hardened `P2-01D` AST, Hygiene & Secrecy Firewall:**
  - `audit_estimator_source` (`36` files): **`passed=True, 0 violations`**; direct verification on `_stmts_mutate_or_escape_aliases` confirms `yield_alias`, `yield_from_alias`, and `genexpr_alias` are all **`blocked=True`**.
  - `26` active `oci/swarm_pipeline` modules: **`0` active `np.empty(`, `0` active `benchmarks` imports, `0` hardcoded DGP/shortcut hits**.
  - Programmatic secrecy firewall across all **`77` post-M1a committed files in `r9-freeze`**: **`0` sealed law-ID leaks**.
- **Independent M3f Targeted Audit #2e Closure Pytest (`59/59 PASSED` on `r9-freeze @ 069075ac`):**
  - `tests/test_r9_sealed_runner.py` (`14/14`, incl. `test_audit2e_p0_01d_and_p0_02d_closures`) + `tests/test_r9_adjudicator.py` (`18/18`, incl. `P1-03D` counterexamples) + `tests/test_round8_guard.py` (`13/13`) + `tests/test_round7_guard.py` (`11/11`): **`56/56 PASSED`** (`33.06s`).
  - `tests/test_r9_track_b_feasibility_bounds_support.py -k "audit2e or audit2d or golden"` (`test_audit2e_all_track_b_remediations`, `test_audit2d_all_track_b_remediations`, `test_r9_pred_digest_v2_frozen_golden_sha256_vectors`): **`3/3 PASSED`** (`6.73s`; confirming `P1-01E`, `P1-01D`, `P1-02D`, `P1-04D`, and `4/4` frozen `v2` goldens bit-exact; complements full `44/44` Track B pass on identical `0bea808f` & `100/100` cross-track pass on `8798705d`).
- **Hardened Raw-Stamped Gate 6 (`P1-03D`) & Uniform Single-Commit Sweep 10 (`round9_unified_m3f`):**
  - Strict RFC-8259 JSON (`allow_nan=False`) PASS on `gate6_m3f.json`, `scorecard.json`, `gate6_probes.json`, `jobs_sha256_manifest.json`, `run_meta.json`.
  - Raw `docs/swarm/round9/dev_sweeps/gate6_m3f.json` carries raw `commit_sha = 8798705dc6b8beb91de08b7e18c13b7b88cd191f` and `variant = "round9_unified"` (zero backfilling); `run_r9_dev_sweep._load_gate6_json(...)` = **`passed=True`, `9/9`, `roster_verified=True`, `evidence_verified=True`**, `source_sha256 = bf5a4e71b69ef18a...`. Independent hardened negative tamper checks (`joint_small_n_999` changing both `ate_err=999` and `eif_se_n=999`, AND `fractional_n_passed_9.8`) BOTH **FAIL-CLOSED RAISE `ValueError`**.
  - `jobs_sha256_manifest.json` (`aggregate_sha256 = 55d6a66cb7ec151c4fd56a8c83d0e7b153dac57e4ea46e4f25659a788be0e62e`) independently verified against on-disk `round9_unified_m3f/jobs/*.json`: **`112/112` exact match (`0` mismatches)**, embedded identically in `scorecard.json` and `scorecard.md`.
  - All **`112/112` jobs**: `status='ok'`, `error=None`, `full_arg_validated=True`, `strict_digest_ok=True`, `state_issues=0`, **exact single uniform commit `8798705dc6b8beb91de08b7e18c13b7b88cd191f`**; **`64/64` finite binary arms**, **`0` null slopes**, **`0` null CITLs**, **`0` degenerate arms** (`slope_mean = 1.092126139451`).
  - **Gates 1, 2, 4, 5, 6 = `PASS` (`5/6` PASS)**; **Gate 3 = `FAIL`** (`16/18` sub-checks PASS), failing strictly on the exact `2` Astra-#2d-recognized `#1144` USER Sign-Off Authority excepted dev sub-checks `['bin_ece', 'bin_marginal_bias']` (`8`-law `MB=0.026700`, `ECE=0.044214`; `7`-regular-$n$ aggregate `MB=0.020256`, `ECE=0.039084`, individually `5/7 MB`, `3/7 ECE`, `3/7 both`).

### 8.3 Milestone 3f Governance Concurrence & Unseal Verdict
- **Verdict (Post-Audit #2f Update):** Initially conditionally approved `[APPROVED: R9_SEALED_UNSEAL]` on `069075ac` (`#1192`); External Astra Pre-Freeze Audit #2f (`#1194`, `astra_audit_02f_prefreeze.md`) confirmed **`0` P0 blockers, `0` estimator bugs, `0` leakage**, accepted all Category B items (`1 P1 + 7 P2`) into Round 10 backlog under USER `#1185`, and flagged ONLY ONE 4-line runner-only RMST horizon normalization mismatch (`P1-01F`) -> closed in Section 9 below.

---

## 9. Milestone 3g Runner-Only Delta Addendum (`r9-freeze @ 682cdcceae9bce29bed66e0d960650371a4c636c`)

**Audit Date:** 2026-12-27 | **Worktree:** `/data1/ken/pcori_dev/r9-freeze` (100% read-only; `git status --porcelain --ignored` empty pre- and post-audit) | **Frozen Estimator Tree:** `de812e63c16080665e4b991f292b1c42bdcb970b` | **Frozen M3g HEAD:** `682cdcceae9bce29bed66e0d960650371a4c636c`

### 9.1 Runner-Only Delta Scope, Dual-Runner Provenance & Verified SHA-256s
- **Zero Estimator / Benchmark / Protocol Changes:**
  - `git diff de812e63c16080665e4b991f292b1c42bdcb970b..682cdcceae9bce29bed66e0d960650371a4c636c -- oci/ benchmarks/` = **`0` bytes**.
  - `git diff 81d250761e0a611de5b4d4584741276eb77619d1..682cdcce --stat` modifies strictly `5` files: `scripts/swarm/run_r9_dev_sweep.py` (`15 +-`), `scripts/swarm/run_r9_sealed_eval.py` (`17 +-`), `tests/test_r9_adjudicator.py` (`+125`), `tests/test_r9_sealed_runner.py` (`+79`), and `docs/swarm/round9/astra_audit_02f_prefreeze.md` (`+648`).
- **Dual-Runner Live Clean Frozen Provenance & Custody:**
  - `run_r9_sealed_eval.verify_clean_frozen_provenance(..., expected_frozen_estimator_commit=de812e63..., require_manifest=True, require_estimator_tree_match=True)` = **`(True, 'ok')`** (`FROZEN_ESTIMATOR_BASELINE_COMMIT == de812e63c16080665e4b991f292b1c42bdcb970b`, `worktree_content_sha256 = a58af1072d19e1ba3a43aa53c8e89592cb110cf736c4896f6add0bfbcf109fef`).
  - `run_sealed_eval._check_clean_frozen_provenance(capture_code_provenance(), expected_git_head='682cdcce...', require_live_git_ok=True)` = **`(True, 'ok')`**.
  - External `.r9_sealed_one_shot_claims/` directory verified absent (`exists=False`, strictly outside `REPO_ROOT`), `9/9` retired sealed suites locked (`ACTIVE_FRESH=0`), **`adv_r9_sealed_runs: 0`**, **`adv_r9_prose_sealed_runs: 0`**, and programmatic secrecy firewall scan across all `5` delta files = **`0` sealed law-ID leaks**.
- **Verified Delta File SHA-256s (`r9-freeze @ 682cdcce` — programmatically verified 64-hex):**
  - `scripts/swarm/run_r9_dev_sweep.py`: `db0b346e62b00f7f33b78afd543d4e706942849aa66da1dda9fd0122478fa07c` *(`P1-01F` normalized RMST horizon)*
  - `scripts/swarm/run_r9_sealed_eval.py`: `1c2911f605497221523d6d402abd8ba56238f43b608c4b9140d9a54227c90179` *(`P1-01F` normalized RMST horizon)*
  - `tests/test_r9_adjudicator.py`: `11e20199047aeeb98322703f954c7337468f1930aa1858ed2d0496dbef94c0c3`
  - `tests/test_r9_sealed_runner.py`: `f3e69e71cbc6c2bb5f99c0c6ec87361fef589bc20d2b4a613db1a1c32f8b4b5a` *(`P1-01F` + `P2-03F`)*
  - `docs/swarm/round9/astra_audit_02f_prefreeze.md`: `012213b5329679e5beca09b23ec1055bd1752001da646a8a65e51700bf49fce1`

### 9.2 Independent `P1-01F` & `P2-03F` Code Review and Pytest Verification
- **Line-by-Line Diff Inspection (`run_r9_dev_sweep.py:265-278`, `run_r9_sealed_eval.py:1151-1164`):** Both runners now compute identically `t_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / h_val; y_lo = np.clip(t_norm, 0.0, 1.0) * h_val; observed = (np.asarray(study.event_indicator_ctx) == 1) & (t_norm < 1.0 - 1e-12); y_hi = np.where(observed, y_lo, h_val)` with fail-closed `math.isfinite(h_val) and h_val > 0.0` guard, matching `unified_v3.py` / `stratified_bounds.py` verbatim.
- **Independent Pytest on spotless `/data1/ken/pcori_dev/r9-freeze @ 682cdcce`:**
  - `tests/test_r9_sealed_runner.py` (`15/15`, incl. `test_p1_01f_sealed_runner_rmst_normalized_horizon_full_arg_validate`) + `tests/test_r9_adjudicator.py` (`19/19`, incl. `test_p1_01f_dev_runner_rmst_normalized_horizon_full_arg_validate`): **`34/34 PASSED`** (`22.62s`, covering `H in {1e-30, 1e-14, 1e-12, 1e-10, 1e-6 (event at H - 5e-13), 1.0, 1000.0}`).
  - Isolated `P2-03F` check (`tests/test_r9_sealed_runner.py -k test_audit2e_p0_01d_and_p0_02d_closures`): **`1/1 PASSED`** (`2.82s`).

### 9.3 Milestone 3g Final Unseal Verdict
- **Verdict:** **`[APPROVED: R9_SEALED_UNSEAL]`** on `/data1/ken/pcori_dev/r9-freeze @ 682cdcceae9bce29bed66e0d960650371a4c636c` under BOTH Astra-#2f-recognized USER Sign-Off Authority directives (`#1144` & `#1185`; `0` bytes `oci/`/`benchmarks/` diff vs `de812e63`; `d8_strict` unchanged; `P1-01F` + `P2-03F` closed; strictly contingent on targeted **External Astra Delta Audit #2g closing `P1-01F`** + clean `M3G_FINAL` refresh + coordinator `[UNSEAL_AUTHORIZED]`; `adv_r9_sealed_runs: 0` verified).
