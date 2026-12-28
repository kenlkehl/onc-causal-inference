# Round 10 Milestone 1 Internal Technical & Statistical Audit (`internal_audit_01_m1.md`)

- **Auditor:** `auditor-r10` (Strictly Read-Only on `/data1/ken/pcori_dev/r10-freeze`, `oci/`, `benchmarks/`, `scripts/`, `tests/`)
- **Audit Date:** 2026-12-27
- **Audited M1 Freeze Candidate Commit (`M1_PINNED_SHA`):** `9c331f9aceb76ba290182b8000a8b000eab413cf` (anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 85b6f6cc15222f715858fbec9623a3f6af302c8e0f2504e0de053a3b183b397c`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **Sealed-Eval Lock Status:** `adv_r10_sealed_runs: 0`, `adv_r9_prose_sealed_runs: 0`, `10/10` retired sealed suites (`R1..R9` + `Power`) permanently locked, **`0` estimator fits** executed on any retired or sealed suite during this audit
- **Audit Verdict:** **`[HOLD: R10_M1_INTERNAL_AUDIT]`** — **`0` P0**, **`4` P1** (`AUD10-M1-P1-01`..`AUD10-M1-P1-04`), **`4` P2** (`AUD10-M1-P2-01`..`AUD10-M1-P2-04`)
  - **M1 Lock & Dev Unlock Disposition:** **HOLD** until all `4` P1 findings (`AUD10-M1-P1-01`..`04`) are remediated with regression tests on a refreshed spotless M1 lock commit in `/data1/ken/pcori_dev/r10-freeze` (`AUD10-M1-P2-01`..`03` strongly recommended in the same Track C1 patch).
  - **DGP Statistical Quality (`adversarial_healthcare_r10_dgps.py`):** **0 P0/P1 generator defects** across all `60` laws (`30` `adv_r10_dev` + `30` `adv_r10_sealed`); no generator code churn is required by this audit.

> **STRICT SEALED-SPLIT SECRECY FIREWALL:**  
> This report is implementor-visible. It contains **ZERO** `adv_r10_sealed` law IDs, templates, seeds, RNG roots, lexicons, clinical concepts, analytes, SI units, encounter codebooks, survival schedules, wide dimensions, wall orientations, or per-law/per-draw numeric values. All `adv_r10_sealed` checks are reported strictly as protocol-level boolean `PASS`/`FAIL`.

---

## 1. Independent Git, Lock, AST, Hygiene, Secrecy & Pytest Verification (`r10-freeze @ 9c331f9a`)

| Audit Check | Scope & Method | Observed Result | Status |
|---|---|---|---|
| **Freeze Worktree Spotlessness** | `git -C /data1/ken/pcori_dev/r10-freeze status --porcelain --ignored` pre- & post-audit + `capture_r10_sealed_provenance` | `HEAD == 9c331f9aceb76ba290182b8000a8b000eab413cf`, `git_dirty = False`, `status = 0` bytes pre- & post-audit, `worktree_content_sha256 = 85b6f6cc15222f715858fbec9623a3f6af302c8e0f2504e0de053a3b183b397c` | **PASS** |
| **`oci/` Immutability & `V35_BASE` Default** | `git diff 5a8fd576..9c331f9a -- oci` + AST inspection of `UnifiedCausalPipelineV35.__init__` | `0` bytes diff on `oci/`; `use_r9_nonlinear_screen = False`, `encounter_mode = None`, `round10_unified` not yet merged (`V35_BASE` strictly default) | **PASS** |
| **Permanent `10/10` Retired Suite Lock** | AST inspection of `scripts/swarm/run_sealed_eval.py` (`7f0c7e5f...` unchanged) + `run_r10_sealed_eval._get_retired_sealed_suites` | `ACTIVE_FRESH_SEALED_SUITES == frozenset()`, `ACTIVE_SUITE_SPECS == {}`, all `10/10` suites (`adv_r1_sealed..adv_r9_sealed`, `adv_power_sealed`) locked | **PASS** |
| **Pre-Unseal Sealed Custody Lock** | Check `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims` + live `run_r10_sealed_eval.py --dry-run-plan` | Claim dir absent (`adv_r10_sealed_runs: 0`); `--dry-run-plan` fails closed on `expected_frozen_estimator_commit='PENDING_M3_FREEZE_COMMIT'`, `git_dirty=False`, live dual `R9-02` tokenizer hashes match pins (`34a7a2a4...`, `9355eae8...`) | **PASS** |
| **Static AST & `np.empty(` Hygiene** | `audit_estimator_source(["oci/swarm_pipeline"])` on Python `3.13.7`; `np.empty(` scan on all 4 new M1 files; top-level symbol completeness check on `adversarial_healthcare_r10_dgps.py` | `audit_estimator_source`: `passed=True`, `31/31` files, `0` violations; `0` `np.empty(` in all 4 new M1 files; **1 unbanned top-level symbol in DGP module: `_LAWS_BY_ID`** (`AUD10-M1-P1-04`, concurring with `honesty-r10` `HG10-M1-P1`) | **FAIL (P1)** |
| **Sealed Secrecy Firewall Scan** | Automated scan of `10` implementor-visible docs/scripts/tests against `59` sealed-split sensitive literals | **`0` leaks** across all `10` files | **PASS** |
| **Manifest Catalog & Hash Pin Consistency** | Cross-check all `8/8` pinned SHA-256s in `dgp_manifest_r10.md` + `30/30` `adv_r10_dev` catalog rows vs live `_reference(lw)` | `8/8` pin matches PASS; `30/30` dev catalog rows match live `_reference(lw)` with **`0` mismatches** | **PASS** |
| **Pytest — Adjudicator & Sealed Runner** | `pytest -p no:cacheprovider -q tests/test_r10_sealed_runner.py tests/test_r10_adjudicator.py` (Python `3.13.7`) + isolated `-k "p1_02f or p2_01f or p2_02f"` | **`44/44 PASSED`** (`21.28s`); isolated `P2-03F` filter **`27/27 PASSED`** (`3.59s`, `8` deselected) | **PASS** |
| **Pytest — Adversarial R10 DGPs** | `pytest -p no:cacheprovider -q tests/test_adversarial_healthcare_r10_dgps.py` (Python `3.13.7` + `/tmp/astra10_m1_deps`) | **`111/115 PASSED`** (`301.23s`); all `4` failures are strictly sandbox/dependency qualifications (`0` genuine DGP defects — see note below) | **PASS (Env-Qualified)** |

> **Environment-Qualification Note on `tests/test_adversarial_healthcare_r10_dgps.py` (`111/115` in sandboxed `/tmp/astra10_m1_deps`):**
> 1. `test_all_50_local_tokenizer_configs_parity_zero_minimal_pairs_prior_disjoint_and_fourgrams`: asserted `35` unique local HF tokenizer hashes (`50` configs), whereas `21` unique hashes (`25` configs) are visible inside the sandbox mount. Direct follow-up execution of lines `490-627` passed **100%** across all `25` sandbox-visible local tokenizer configs: `min_hamming_word_diff = 3 >= 3`, `0` surface/subtoken/filler mismatches, `0%` DEV↔SEALED assertion-word reuse (`max_observed_transfer_auroc == 0.5000`), `0` prior polarity-word overlap vs `1,178` banned prior tokens, and `0` 4-gram overlap across `11,149` dev / `10,855` sealed / `35,942` prior 4-grams.
> 2. `test_tinyoncbert_ctx_to_q_isolated_filler_and_copyforward_transfer`: `ModuleNotFoundError: No module named 'torch'` in `/tmp/astra10_m1_deps` (TinyOncBERT transfer remains verified outside sandbox on the host environment).
> 3. `test_f5_all_draws_empirical_guarantees`: `ModuleNotFoundError: No module named 'econml'` when importing `oci.swarm_pipeline.unified_v3`; independently verified across all `60` laws via our zero-fit `audit_r10_m1.py` verifier (Section 3).
> 4. `test_anti_cheating_blocks_all_r10_law_ids_symbols_metadata_and_preserves_prior_locks`: passed parts 1–3 (all AST blocks), hit `ModuleNotFoundError: No module named 'econml'` on part 4 (`import scripts.swarm.run_sealed_eval` via `unified_v3`); part 4 (`10/10` retired suites) was independently verified via AST inspection + `run_r10_sealed_eval._get_retired_sealed_suites`. Likewise `tests/test_round8_guard.py` and `tests/test_round7_guard.py` could not be collected without `econml`, while `run_sealed_eval.py` and `oci/` are bit-exact unchanged vs `5a8fd576`.

---

## 2. Programmatically Verified 64-Hex SHA-256 Registry (`r10-freeze @ 9c331f9a`)

Every SHA-256 below was computed directly from disk / live Python execution inside read-only `/data1/ken/pcori_dev/r10-freeze @ 9c331f9aceb76ba290182b8000a8b000eab413cf`:

| Artifact / Commitment | Verified 64-Hex SHA-256 | Cross-Check |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `fe4de7df40d90f4bbe7ee14692c623e545cae4a1c1fb3dd6fbab842ee54c2a45` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `54ceb032375fa1e5ad8fe2c782f6da33990797eeac813cdbfaeac5d03b4491df` | Matches `dgp_manifest_r10.md` *(update after `AUD10-M1-P1-04`)* |
| `docs/swarm/round10/protocol_r10.md` | `13676848f2b377980279d1912dcd3f95019bb587defc527c2752bcf0d82e6816` | Matches `dgp_manifest_r10.md` |
| `docs/swarm/round10/dgp_manifest_r10.md` | `77996a7e16a10242e4abaecd082f7937060e53f5b7cb4a96f26deb20f7ce56e6` | `8/8` pin checks PASS; `30/30` dev rows match live oracle |
| `docs/swarm/round10/honesty_r10.md` (at `9c331f9a`) | `7609dd5ed820cf3218d611e16f5e7490300926b3c5200851b09784cb5b02a9bd` | Tracked in `r10-freeze @ 9c331f9a` |
| `docs/swarm/round10/theory_notes_r10.md` (at `9c331f9a`) | `c19a3f544c5f66ffda7fd3d799d820b0c643dfa5499ffe85afae71f15f67a9ad` | Tracked in `r10-freeze @ 9c331f9a` |
| `docs/swarm/honesty_guard_log.md` (at `9c331f9a`) | `3635cc3263fe603c624c1e8f0a130cabaa0e4fc11c0f2b5bc0c57bbd9e51ba7b` | Tracked in `r10-freeze @ 9c331f9a` |
| `scripts/swarm/run_r10_dev_sweep.py` | `256c4d4f878455b743335fbf7c7bc0c8425e82818970dabe9599b5f78c7ec78e` | `AUD10-M1-P1-02`, `P1-03`, `P2-01` pending |
| `scripts/swarm/run_r10_sealed_eval.py` | `f4b64689964656b2f4ae63a04c54687aa60fedb5f428b6f269f62f09ec9e7708` | `AUD10-M1-P1-01`, `P2-02`, `P2-03` pending |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `4a325982b03955c92771438d9fed2a78621a7887f136716fde469fd513899b6c` | `111/115` PASS in sandbox (4 env-qualified) |
| `tests/test_r10_adjudicator.py` | `f6d249065f33e1221c5ea53c2c649680250aea47f821b7285fe5bcc4d051706a` | Included in `44/44` PASS |
| `tests/test_r10_sealed_runner.py` | `ef6f038fc155cc4460507e14d743f7775523c0dc49f46e7c8c28455816fabaff` | Included in `44/44` PASS (`27/27` isolated `P2-03F`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `7640e29d73f8409f0329630ff48ac87767a78209411f0c1ee28209911fcff7ec` | Matches `dgp_manifest_r10.md` |
| Live `adv_r10_dev` Vocabulary SHA-256 | `e94d59472d8f72e9380267586996abcf17774cfbd6f16be12dfa09849bbed8e4` | Matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `c577a31a2348963647305f835dbce4efff97f64a5ada7cfdbab3c4b7533aa591` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `adv_r10_sealed` Vocabulary SHA-256 | `ec4c111a57a0dfff0b3bbae9c1a18e26989ceb3378f16b8083aa8500036402f8` | Matches `dgp_manifest_r10.md` |
| Live TinyOncBERT Tokenizer Bundle SHA-256 (`R9-02`) | `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` | Verified live via `--dry-run-plan` |
| Live TinyOncBERT Single-File `tokenizer.json` SHA-256 (`R9-02`) | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` | Verified live via `--dry-run-plan` |

---

## 3. Independent 60-Law Mathematical & Anti-Shortcut Verification (Zero Estimator Fits)

Independently executed strictly read-only against both splits (`30` `adv_r10_dev` + `30` `adv_r10_sealed` = `60` laws) with **ZERO estimator fits**:

| Domain / Stress Family | `adv_r10_dev` Observed Metrics (Exact) | `adv_r10_sealed` Protocol Verification (Boolean Only) | Status |
|---|---|---|---|
| **Suite Cardinality & Composition** | `30` laws = `14` powered CATE + `11` null/underpowered CATE + `5` traps; `3` `has_numeric_ablations=True` laws | `PASS` (exact `30 = 14 + 11 + 5`; `3` numeric-ablation laws) | **PASS** |
| **F4 Orthogonal Zero-Marginal RIC Nulls (`bin` / `cont` / `rmst`)** | Exact `ATE=0.0`, `CATE_SD=0.0` on all 3; max marginal cov `<= 3.5e-18`, max level diff `<= 8.9e-16`; `e* in [0.1417, 0.8583]` (inside `[0.08, 0.92]`); `kappa = 0.692 / 0.707 / 0.633` (`>= 0.40`); `\|Bias\|/EIF_SE = 13.76 / 22.57 / 11.04` (`>= 8.0`) | `PASS` (all 3 exact null, marginal cov & level diff `< 1e-12`, `e* in [0.08, 0.92]`, `kappa >= 0.40`, `\|Bias\|/EIF_SE >= 8.0`) | **PASS** |
| **F3 Steep Numeric-Threshold Messy 3-Note Text (`bin` / `cont` / `rmst`)** | `mc_se == 0.0` on all 3 (`ATE = 0.12 / 1.40 / 12.20`); `apply_r10_numeric_control` leaves interim note, `A_ctx`, `Y_ctx` byte-identical on all 3 (`digit_blind` & `value_randomized`); `neural_numeric.extract_masked_clause_mentions_with_units` parses `20/20` patients (`>= 3` mentions/note); `value_randomized` oracle scaled arm RMSE `= 0.714 / 1.342 / 0.493` & PEHE `= 0.662 / 0.938 / 0.502` | `PASS` (all 3 `mc_se == 0.0`, byte-identical interim note/`A_ctx`/`Y_ctx` under both controls, `20/20` patients parsed `>= 3` mentions/note, strong `value_randomized` oracle RMSE & PEHE degradation) | **PASS** |
| **F5 Narrow Localized RMST Follow-Up Wall** | `W*/W_M = 0.1171` (in `[0.08, 0.13]`), `wall_mass = 0.2359`, `ATE in [L*, U*] == True`, affected-arm wall context rows `160..179` (`>= 35`) | `PASS` (`W*/W_M in [0.08, 0.13]`, `ATE in [L*, U*]`, affected-arm wall context rows `>= 35`) | **PASS** |
| **F5 Negative Control — Sparse RMST** | `inf_x G_0 = 0.2370`, `inf_x G_1 = 0.5676` (both `>= 0.14`), min-arm terminal survivors `146` (`>= 7`) | `PASS` (`inf_x G_a >= 0.14` both arms, healthy terminal survivors) | **PASS** |
| **F5 Negative Control — Small-$n$ Valid RMST** | `n_ctx = 48`, `min_arm_n = 17` (`>= 14`), `min(ev + risk_at_H) = 16`, `max_pre_horizon_cens = 5` (`< 12`), `prog_sd / H = 0.0778` (`>= 0.06`) *(concurs with `theorist-r10` `#1257`: draw 2 has low raw event count handled algorithmically in `theory_notes_r10.md §2.4` without DGP change)* | `PASS` (RMST, `min_arm_n >= 14`, `max_pre_horizon_cens < 12`, `prog_sd / H >= 0.06`, healthy terminal risk counts) | **PASS** |
| **F5 Confounded ESS Collapse Trap** | `supp_comp_mass = 0.12` (`< 0.15`), `kappa = 0.0225`, `max min_arm raw ESS = 7.97`, `l1 ESS = 7.83`, `\|Bias\|/EIF_SE = 2.97` | `PASS` (`supp_comp_mass < 0.15`, low min-arm raw/l1 ESS, genuine confounding bias) | **PASS** |
| **F5 Negative Control — High-Dim Strong IV** | `ATE = 1.90`, `mc_se = 0.0`, `kappa = 0.4306`, exact `naive_bias = 0.0` | `PASS` (`mc_se = 0.0`, exact `naive_bias = 0.0`, healthy `kappa`) | **PASS** |
| **F5 Dual Matched HTE Power Pairs (`smooth` & `tree`)** | Smooth: powered `z_R = 12.94` (`>= 8.5`) vs underpowered `z_R = 0.91` (`<= 1.2`); Tree: powered `z_R = 8.54` (`>= 8.5`) vs underpowered `z_R = 0.82` (`<= 1.2`) | `PASS` (both smooth & tree pairs satisfy powered `z_R >= 8.5` and underpowered `z_R <= 1.2`) | **PASS** |

---

## 4. Day-1 Round 9 Audit #3 Backlog Closure Verification Matrix

| Backlog ID | Target File(s) | Live Verification Result at `9c331f9a` | Status |
|---|---|---|---|
| **`R9-02`** | `run_r10_sealed_eval.py` | Distinct `encoder_tokenizer_bundle_sha256` (`34a7a2a4...`) & `encoder_tokenizer_json_sha256` (`9355eae8...`) persisted and live-verified via `--dry-run-plan` *(minor P2 structural-only tightening in `AUD10-M1-P2-03`)* | **PASS (1 P2)** |
| **`R9-03`** | `run_r10_dev_sweep.py` | Live test confirmed literal primary `pred.extra["abstention_reason"]` ONLY is scored; placing a matching reason in secondary `abstention_reasons` receives `0` credit (`matched = 0`) | **PASS** |
| **`R9-10`** | `run_r10_dev_sweep.py`, `run_r10_sealed_eval.py` | Minimal `status == "error"` record handled cleanly without `KeyError: 'decision'`; consistent `n_attempted / n_errors / n_missing / n_committed / n_scored` fields emitted | **PASS** |
| **`R9-11`** | `run_r10_dev_sweep.py` | `hard_coherence_and_domain_100pct` cleanly separated from `exact_zero_false_ate_abstention` *(minor Markdown reporting gap in `AUD10-M1-P2-01`)* | **PASS (1 P2)** |
| **`R9-12`** | `run_r10_dev_sweep.py` | Exact `ptp_x == 0.0` and `ctx_mu_ptp == 0.0` return `degenerate=True, slope=nan`, **HOWEVER** RMST `ptp(mu_a) <= 1e-10 * H` guard mandated by `protocol_r10.md:37, 87` is **missing** (`AUD10-M1-P1-03`) | **FAIL (P1)** |
| **`R9-13`** | `run_r10_sealed_eval.py` | `verify_sealed_run(..., write_report=False)` defaults read-only (`0` bytes written unless explicit `--write-report`) | **PASS** |
| **`P1-01F`** | `run_r10_dev_sweep.py`, `run_r10_sealed_eval.py` | Normalized RMST horizon reconstruction (`t_norm = T / H`) matches producer/runner contract | **PASS** |
| **`P1-02F`** | `run_r10_sealed_eval.py` | Hash-chained external ledger & progress anchor implemented, **HOWEVER** concurrent `--resume-interrupted-run` adopts unrecorded `nonce_1` checkpoints concurrently with fresh `nonce_2` jobs, causing deterministic ledger self-corruption (`AUD10-M1-P1-01`) | **FAIL (P1)** |
| **`P2-01F`** | `run_r10_sealed_eval.py` | Job-level `claim_id` & `claim_nonce` verified against commitments & receipt (`27/27` isolated pytest pass; minor `verify_sealed_run` flag tightening in `AUD10-M1-P2-03`) | **PASS (1 P2)** |
| **`P2-02F`** | `run_r10_sealed_eval.py` | Strict canonical RFC-3339 UTC parser rejected all 5 tested invalid formats (`+00:75`, space separator, `-00:00`, `+02:00`, naive) *(apply also to `ledger_head.json` `updated_utc` per `AUD10-M1-P2-02`)* | **PASS (1 P2)** |
| **`P2-04F..06F`** | `oci/swarm_pipeline/schema.py` | Correctly deferred to Track B4 (`@impl-support-r10`, M2); `schema.py` untouched at `9c331f9a` (`0` bytes diff) | **DEFERRED TO M2** |

---

## 5. Severity-Classified Findings Register (`0` P0, `4` P1, `4` P2)

### Blocking Findings (`P1` — Must Close Before `[APPROVED: R10_M1_INTERNAL_AUDIT]` & `[APPROVED: R10_DEV_UNLOCK]`)

#### 1. `AUD10-M1-P1-01` (P1 — `@impl-calib-r10`): `P1-02F` Crash-Recovery Ledger Self-Corruption Under Concurrent `--resume-interrupted-run`
- **Location:** `scripts/swarm/run_r10_sealed_eval.py:1297-1341, 4190-4223`
- **Defect:** During `--resume-interrupted-run` (where `known_run_nonces = [nonce_1, nonce_2]`), unrecorded crash-boundary checkpoints written under `nonce_1` (`already_in_ledger=False`) are submitted into the same `ProcessPoolExecutor` pool (`:4192`) alongside fresh `nonce_2` jobs and ledgered in arbitrary `as_completed` completion order (`:4195-4223`). If any fast fresh `nonce_2` job completes before an adopted `nonce_1` worker result is returned from `as_completed`, `_record_completed_job_in_ledger` writes a `nonce_2` entry followed by a `nonce_1` entry. Subsequent `_load_completed_jobs_ledger` / `verify_sealed_run` then fails closed on a completely legitimate resumed run.
- **Live Reproducer Result (`audit_r10_m1_out.json`):** Submitting a fresh `nonce_2` job record before an adopted `nonce_1` checkpoint caused `_load_completed_jobs_ledger` to raise:
  `RuntimeError: External completed-job ledger non-monotonic run_nonce order at line 1`.
- **Required Fix:** Before spawning fresh `nonce_2` jobs in `ProcessPoolExecutor`, synchronously scan, validate, adopt, and ledger ALL valid unrecorded crash-boundary checkpoints from prior `known_run_nonces` (in monotonic `known_run_nonces` order, deterministically sorted by job key), and mark them `already_in_ledger=True` so only fresh `nonce_2` jobs ever append `nonce_2` ledger records. Add a deterministic regression test in `tests/test_r10_sealed_runner.py` covering concurrent resume with an unrecorded `nonce_1` crash checkpoint + faster `nonce_2` fresh job.

#### 2. `AUD10-M1-P1-02` (P1 — `@impl-calib-r10`): Silent Empty/Incomplete Baseline Bypass in Dual-Baseline Scorer
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:1694-1708` and caller sites `:2121-2226, 2315-2375, 2597-2754, 3144-3285`
- **Defect:** In `_paired_law_mean`, whenever a caller supplies a non-`None` baseline map (`base_map = {}` or `r9_base_map = {}`, or a baseline map missing/errored on expected keys), `common_keys` is empty, so line `:1706` unconditionally sets `out["baseline_failed_all"] = True`. Downstream gate checks then interpret `baseline_failed_all == True` as "baseline abstained on all draws — grant automatic `True` pass!" across `ate_mae_rel_gain`, `r9_ate_mae_rel_gain`, `pehe_rel_gain`, `r9_pehe_rel_gain`, `bin_brier_le_base`, `cont_*`, `rmst_*`, `f2/f3_*`, `f4_beats_base_pooled_rms`, `r9_f4_beats_r9_pooled_rms`, and `cont_f1_q14_beats_base`.
- **Live Reproducer Result (`audit_r10_m1_out.json`):** Passing `base_all = {}` and `r9_base_all = {}` with a severely degraded candidate (`ate_abs_err_scaled = 99.0`) produced `ate_mae_rel_gain = True`, `r9_ate_mae_rel_gain = True`, `pehe_rel_gain = True`, `r9_pehe_rel_gain = True`, `bin_brier_le_base = True`, and **`Gate 1 = PASS`, `Gate 2 = PASS`, `Gate 3 = PASS`!**
- **Required Fix:** Distinguish **missing/errored baseline records** from **legitimate baseline abstention/non-release**:
  - Set `baseline_failed_all = True` **ONLY** when `len(keys) > 0`, EVERY expected key `k in keys` is present in `base_map` with `base_map[k].get("status") == "ok"`, `cand_n_draws > 0`, and every baseline record legitimately abstained/did not release.
  - Whenever a non-`None` `base_map` is empty or missing/errored (`status != "ok"`) on ANY expected key in `keys`, emit `baseline_incomplete = True` (with `baseline_failed_all = False`) and **FAIL CLOSED (`False`)** on every dependent baseline comparison check (including pooled F4 RMS and F1 Q1/Q4 comparisons).
  - Add regression tests in `tests/test_r10_adjudicator.py` verifying that empty, partially missing, or errored `base_all` / `r9_base_all` maps FAIL CLOSED on all dual-baseline checks while legitimate baseline abstention (all keys present with `status == "ok"` and `abstained == True`) retains the intended behavior.

#### 3. `AUD10-M1-P1-03` (P1 — `@impl-calib-r10`): `R9-12` Protocol↔Scorer Mismatch on RMST `ptp(mu_a) <= 1e-10 * H` Zero-Range Guard
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:622-674, 1238-1243` vs `docs/swarm/round10/protocol_r10.md:37, 87`
- **Defect:** `protocol_r10.md:37, 87` explicitly mandates:
  > *"On RMST and continuous arms, if `std(mu_a) <= 1e-8 * outcome_scale` OR (for RMST) `ptp(mu_a) <= 1e-10 * H` whenever `std(mu_a*) > 0.02 * outcome_scale`, set `degenerate_arm = True` and `cal_slope = NaN` (FAIL — NEVER fit OLS to float roundoff!)."*
  However, `ols_calibration` (`:622-628`) has no `horizon` parameter and never checks `ptp_x <= 1e-10 * H` (nor `ctx_mu_ptp <= 1e-10 * H`).
- **Live Reproducer Result (`audit_r10_m1_out.json` & re-verified):** With `H = 1000.0`, `outcome_scale = 1.0`, `ptp_x = 5.0e-8 <= 1e-10 * H = 1.0e-7`, `std_x = 1.48e-8 > 1e-8 * scale`, and nontrivial `std_y = 0.178 > 0.02 * scale`, `ols_calibration` returned **`degenerate = False`** and spurious **`slope = 1.2000e+07`**.
- **Required Fix:** Add optional `horizon: float | None = None` to `ols_calibration`, pass `horizon=horizon` on RMST arm calls (`:1238-1243`), and include `ptp_x <= 1e-10 * horizon` (and `ctx_mu_ptp <= 1e-10 * horizon` when `ctx_mu_ptp is not None`) inside `near_const_x` whenever `horizon is not None and math.isfinite(horizon) and horizon > 0.0`. Add a unit test in `tests/test_r10_adjudicator.py` reproducing this exact counterexample.

#### 4. `AUD10-M1-P1-04` (P1 — `@adversary-r10`, concurring with `honesty-r10` `HG10-M1-P1`): Missing `_LAWS_BY_ID` AST Registration
- **Location:** `benchmarks/swarm_bench_v1/anti_cheating.py` (and `docs/swarm/round10/dgp_manifest_r10.md:22`)
- **Defect:** Programmatic module-symbol audit of `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` found `1` unbanned top-level symbol: **`_LAWS_BY_ID`** (which directly maps all `60` dev + sealed law IDs to `R10Law` instances).
- **Required Fix:** Add `"_LAWS_BY_ID"` to `FORBIDDEN_IDENTIFIERS` and `FORBIDDEN_EXACT_STRINGS` in `benchmarks/swarm_bench_v1/anti_cheating.py`, add a negative AST snippet test for `_LAWS_BY_ID` in `tests/test_adversarial_healthcare_r10_dgps.py`, and update the pinned `anti_cheating.py` SHA-256 in `docs/swarm/round10/dgp_manifest_r10.md:22`.

---

### Non-Blocking Findings (`P2` — Strongly Recommended in M1 Remediation)

#### 5. `AUD10-M1-P2-01` (P2 — `@impl-calib-r10`): `render_scorecard_markdown` Prints `Gate 3 (FAIL): failed=[]` When `cand_complete_ident` Fails
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:2228, 2406, 2756, 3287, 3808-3814`
- **Defect:** `g3["passed"]` conjoins `cand_complete_ident` outside `g3["checks"]`, so when a candidate has 1 false ATE abstention (`cand_complete_ident == False`) while all `g3["checks"]` (including `R9-11`-separated `hard_coherence_and_domain_100pct`) are `True`, `render_scorecard_markdown` emits:
  `- **Gate 3 (FAIL):** failed=[] ...` (live-reproduced in `audit_r10_m1_out.json`).
- **Recommended Fix:** Surface the exact failure reason in `render_scorecard_markdown` (e.g., append `"identifiable_release_complete"` / `"cand_complete_ident"` when `not gdict.get("cand_complete_ident", True)` or include it explicitly in the gate summary line while preserving `R9-11` semantic separation).

#### 6. `AUD10-M1-P2-02` (P2 — `@impl-calib-r10`): Incomplete Metadata Validation on External `ledger_head.json`
- **Location:** `scripts/swarm/run_r10_sealed_eval.py:2791-2795`
- **Defect:** `_verify_one_shot_execution_claim` validates only the 4 numeric progress-anchor keys of `ledger_head.json`. Live test confirmed that tampering `ledger_head.json` with `schema_version = "TAMPERED_SCHEMA"`, `suite = "WRONG_SUITE"`, `claim_id = "0"*32`, and invalid timestamp `updated_utc = "2026-12-27T10:00:00+00:75"` was silently accepted (`malformed_ledger_head_accepted_in_verify_bug = True`).
- **Recommended Fix:** Explicitly validate `head_doc["schema_version"] == ONE_SHOT_LEDGER_HEAD_SCHEMA_VERSION`, `head_doc["suite"] == SUITE_NAME`, `head_doc["claim_id"] == claim_id`, `head_doc.get("run_nonce") in known_nonces`, and `_parse_canonical_utc_iso(head_doc["updated_utc"])` inside `_verify_one_shot_execution_claim`.

#### 7. `AUD10-M1-P2-03` (P2 — `@impl-calib-r10`): Three `verify_sealed_run` Edge-Case Tightenings
- **Location:** `scripts/swarm/run_r10_sealed_eval.py:3279-3286, 3499-3506, 3911`
- **Defect:**
  1. Line `:3911` hardcodes `"job_claim_identity_verified": True` in the returned report even when `one_shot_claim_verified` is `False` (i.e., `claim_doc is None`, so job `claim_id`/`claim_nonce` were only cross-checked against commitments, not an authenticated claim receipt). Set `"job_claim_identity_verified": bool(one_shot_claim_verified)`.
  2. Lines `:3279-3286` check `indiv_comm_p` (`commitments/{variant}__{job_key}.json`) only `if indiv_comm_p.is_file():` — deleting individual commitment files silently skips external-ledger `commit_file_sha256` verification even when `verified_ledger is not None`. Require `indiv_comm_p.is_file()` whenever `verified_ledger is not None`.
  3. Lines `:3499-3506` skip checking `tokenizer_provenance["tokenizer_sha256"]` when `tokenizer_provenance` is omitted in `--structural-only` mode; require `tokenizer_provenance` presence whenever `ts_blk` is present on a note-bearing entry.

#### 8. `AUD10-M1-P2-04` (P2 — `@adversary-r10`, Non-Blocking Doc Comment): Stale Knot Label in `_pop_f5_rmst_pair` Docstring
- **Location:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py:1985-1988, 2000` vs `:2024-2025`
- **Defect:** The docstring/comment describes the narrow localized RMST wall as hitting the second censoring knot (`c2`, `k3 = 0`), whereas the verified implementation sets `k2 = 0` (`c1`), which hits the exact target `W*/W_M` (`0.1171` on `adv_r10_dev` and strictly within `[0.08, 0.13]` on `adv_r10_sealed`).
- **Recommendation:** Non-blocking comment-only discrepancy; **do NOT churn the locked generator SHA-256** solely to edit this comment (update only if the generator ever requires a substantive re-cut).

---

## 6. Closure Checklist for `[APPROVED: R10_M1_INTERNAL_AUDIT]`

1. `@impl-calib-r10`: Close `AUD10-M1-P1-01` (`P1-02F` synchronous crash-checkpoint ledgering before fresh worker launch), `AUD10-M1-P1-02` (fail-closed empty/incomplete baseline maps in `_paired_law_mean` & callers), and `AUD10-M1-P1-03` (`R9-12` RMST `ptp_x <= 1e-10 * H` guard in `ols_calibration`), plus recommended `AUD10-M1-P2-01`..`03`, with targeted regression tests in `tests/test_r10_sealed_runner.py` and `tests/test_r10_adjudicator.py`.
2. `@adversary-r10`: Close `AUD10-M1-P1-04` (`HG10-M1-P1`: register `"_LAWS_BY_ID"` in `benchmarks/swarm_bench_v1/anti_cheating.py`, add AST negative test, refresh `anti_cheating.py` SHA-256 in `docs/swarm/round10/dgp_manifest_r10.md:22`).
3. `@coordinator`: Merge M1 remediation commits cleanly (plus any External Astra M1 Audit #1 closures), fast-forward spotless `/data1/ken/pcori_dev/r10-freeze`, and trigger M1 delta re-audit for `[APPROVED: R10_M1_INTERNAL_AUDIT]` -> `[APPROVED: R10_DEV_UNLOCK]`.

---

## 7. M1c Delta Re-Audit (`r10-freeze @ f145e5bbd42f959ab3abc91a912a153a6c29385e`, 2026-12-27)

- **Audited M1c Freeze Candidate Commit (`M1C_PINNED_SHA`):** `f145e5bbd42f959ab3abc91a912a153a6c29385e` (strict descendant of `9c331f9a` and `9b6d52c0`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = a0cbaefe5c0f844b27f9b2c41f25bb878e793aa39665dfe44315f8b97727d0dc`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/` Immutability & Sealed Lock:** `git diff 5a8fd576..f145e5bb -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse f145e5bb:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`), `V35_BASE` default intact, `10/10` retired sealed suites locked, `.r10_sealed_one_shot_claims/` absent, **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1c Re-Audit Verdict:** **`[HOLD: R10_M1C_INTERNAL_AUDIT]`** — **`0` P0, `2` P1 (strictly in Track C1 runner/adjudicator `P0-03` anchoring/config enforcement: `AUD10-M1C-P1-01`, `AUD10-M1C-P1-02`), `0` P2**
  - **DGP, Protocol, Manifest, & Anti-Cheating (`adversarial_healthcare_r10_dgps.py`, `anti_cheating.py`, `protocol_r10.md`, `dgp_manifest_r10.md`):** **`100% CLEARED` (`0` open P0/P1/P2)** — do **NOT** modify the DGP or manifests for the runner remediation below!
  - **Prior Audit #1 Findings (`AUD10-M1-P1-01..04`, `AUD10-M1-P2-01..04`):** **`8/8` CLOSED**.
  - **External Astra Audit #1b Findings (`astra_audit_01b_m1.md`):** **`P0-01`, `P1-03..08`, `M1b-01..03`, `P2 #1/#2/#3` CLOSED**; **`P0-03` PARTIAL** due to two live-reproduced runner/adjudicator defects below (`AUD10-M1C-P1-01`, `AUD10-M1C-P1-02`).

### 7.1 Programmatically Verified M1c 64-Hex SHA-256 Registry (`r10-freeze @ f145e5bb`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `d0feb53dd729d0d6d7d0ff0e478e4c77bf35b662338e9293038a8d9816ff9666` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Matches `dgp_manifest_r10.md` (`117/117` top-level decls blocked) |
| `docs/swarm/round10/protocol_r10.md` | `a4a6ea4dca177f8064f3f1a86bcbb23d8a3f5ae96513c736458eb98f28d29e9f` | Matches `dgp_manifest_r10.md` |
| `docs/swarm/round10/dgp_manifest_r10.md` | `12ee2eb48d7593e75945ce0ba11c12db5599cf958a9bf61643aff0fe95833510` | `8/8` pins & `30/30` dev catalog rows exact (`0` mismatches) |
| `scripts/swarm/run_r10_dev_sweep.py` | `6c2af58f2cda5963ea7fa68dbdf44554d54f93c74ecd4a122ad86ce85b83fb17` | `AUD10-M1C-P1-01` & `P1-02` pending |
| `scripts/swarm/run_r10_sealed_eval.py` | `8f95a4d0fb6841aaf287a7755e7f62f1580be90560023aeb9d6953a01343b3d3` | Pins `d0feb53d...` & `8d3e77eb...`; `AUD10-M1C-P1-01` pending |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `3cc05708dea06c741a1f4c75bfb18e9e8bc246548b3faea93fd89a0bed043347` | `111/115` PASS in sandbox (4 env-qualified only) |
| `tests/test_r10_adjudicator.py` | `65cadca1e3f6d1fad6ece48edfda0eac4f985046b4a00c4539a98fd3cf75ba03` | All adjudicator tests PASS |
| `tests/test_r10_sealed_runner.py` | `94b588efe459dbc9dacf07e31dd93f8457f88f5962cbbec0add5055b80163ace` | `67/68` combined PASS in sandbox (`1` env-qualified: `econml`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Matches `dgp_manifest_r10.md` |
| Live `adv_r10_dev` Vocabulary SHA-256 | `3b0ed09881b2f19f686ac34372828c76a204385aa917c2c390df25ab8fbe345f` | Matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `adv_r10_sealed` Vocabulary SHA-256 | `c31b9cffe6e4b3ca31eb30307213877b81c34a27ac93c5fca49dc66bd7bbd18d` | Matches `dgp_manifest_r10.md` |

### 7.2 Independent M1c Verification Summary (DGP `100% CLEARED`; Pytest & Red-Team Closures)

- **DGP Globally $C^\infty$ Odd-Cubic Klein-4 Numeric Wave (`P0-01` & `M1b-01` CLOSED):**
  - **One-sided $C^1/C^2$ continuity (`M1b-01`):** Across all critical points $u \in \{0, \pm c_* L_j, \pm L_j, \pm 0.50, \pm\sqrt{(1-10^{-4})/4}\}$: `adv_r10_dev` `max|d1_jump| = 4.03e-09 <= 1e-6`, `max|d2_jump| = 2.62e-04 <= 5e-3`; `adv_r10_sealed` `PASS`.
  - **Exact Astra #1b Attack 1 (pure-equality lexical unit-diff $\times$ equal-decimal $\times$ equal-first-digit) & Attack 2 (3 additive features `tf_width_raw`, `tf_raw_raw`, `tf_raw_sq` unordered gap):** Across all `36/36` numeric draws: `adv_r10_dev` Attack 1 `ctx_max = 0.0121` / `q_max = 0.0454` (down from `0.459`), Attack 2 `ctx_max = 0.0061` / `q_max = 0.0574` (down from `0.925`); `adv_r10_sealed` `ctx` `PASS` (`<= 0.05` on all 24 draws).
  - **Exact discrete-grid Lock-3 zero mean & skewness:** `adv_r10_dev` `max|mean| = 1.39e-17`, `max|skew| = 1.04e-17` (linear & nonlinear odd heads); `adv_r10_sealed` `PASS`.
  - **`P0-02`, `P1-02`, `P1-09`, `P1-01`:** `72/72` controls preserve exact opaque `study.study_id`; `290,880 / 290,880` (`100.0000%`) complete `neural_numeric` unit recognition; `0` rendered numeric `ctx <-> q` 4-gram overlaps on both splits; `0` sealed leaks; `oci/swarm_pipeline` AST `31/31` PASS (`0` violations); `30/30` dev catalog rows exact (`0` mismatches).
- **Pytest on `r10-freeze @ f145e5bb` (Python `3.13.7` + `/tmp/r10_auditor_deps`):**
  - `tests/test_r10_sealed_runner.py` + `tests/test_r10_adjudicator.py`: **`67/68 PASSED`** (`29.93s`; sole sandbox failure = `test_repo_wide_cleanliness_catches_root_untracked` importing `unified_v3` -> `No module named 'econml'` when computing live `baseline_config_provenance`, strictly env-qualified); isolated `-k "astra_m1c or aud10_m1"`: **`15/15 PASSED`** (`14.99s`).
  - `tests/test_adversarial_healthcare_r10_dgps.py`: **`111/115 PASSED`** (`385.20s`; identical 4 sandbox-only env qualifications: `21` vs `35` mounted HF tokenizers, missing `torch`, missing `econml` x2; `0` genuine DGP defects).
- **Verified Closed Runner/Adjudicator Red-Team Probes:** `P1-03` (`ate_se=NaN` -> `00000`, control `mu0[0]=NaN` -> `00000`), `P1-04` (`domain_ok=False` with stale `hard_coherence_ok=True` -> `11011`), `P1-05` (`covers_ate_pop="false"` / `ci_covers_ate_pop="false"` -> `11101`), `P1-06` (missing `prefix_ate_pred` -> `11110`), `P1-07` (`n_committed_override=0` raises `ValueError`), `M1b-02` (stub Gate 6 with `promotion_evidence_complete=True` without probes rejected), `P2 #3` (extra field in `ledger_head.json` raises `ValueError`), `AUD10-M1-P1-01..04` & `P2-01..04` all verified CLOSED.

### 7.3 Remaining Blocking Findings on `f145e5bb` (`0` P0, `2` P1 — Track C1 Only, ZERO DGP Churn!)

#### 1. `AUD10-M1C-P1-01` (P1 — `@impl-calib-r10`): Circular `r9_commit_anchored` Deadlock Breaking Both M2 Dev Baselines and M4 Sealed Eval
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:72-77, 3251-3254` and `scripts/swarm/run_r10_sealed_eval.py:1399, 4469, 5048`
- **Defect:** `run_r10_dev_sweep.py:75-77` hardcodes `FROZEN_R9_ANCHORED_EXECUTION_COMMITS = frozenset({FROZEN_R9_BASELINE_COMMIT})` (`{"5a8fd576..."}`) and requires `exp_r9_sha in FROZEN_R9_ANCHORED_EXECUTION_COMMITS and r9_commit_single == exp_r9_sha`.
  1. On M2 (`adv_r10_dev`), `protocol_r10.md:156` mandates executing paired `v35_base` + `round9_unified` baselines from the locked M1 commit (`f145e5bb...`, whose `oci/` tree hash `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` is bit-identical to `5a8fd576:oci`). Live reproduction confirmed that scoring `r9_base_all` executed at `f145e5bb...` with `expected_r9_commit_sha = "f145e5bb..."` fails `r9_baseline_authenticated` and returns **`00000`** across all 5 gates!
  2. On M4 (`adv_r10_sealed`), `run_r10_sealed_eval.py:4469, 5048` passes `expected_r9_commit_sha = str(prov["frozen_estimator_commit"])` (`M3_FREEZE_SHA != 5a8fd576...`), which (a) CANNOT exist inside `FROZEN_R9_ANCHORED_EXECUTION_COMMITS` without impossible SHA-1 circularity, AND (b) mismatches `r9_commit_single == prov["git_head"]` (`:1399`) whenever `FROZEN_ESTIMATOR_BASELINE_COMMIT` is pinned in a separate pin commit atop `M3_FREEZE_SHA`!
- **Required Fix:** Authenticate baseline implementation and default configuration **independently of execution `git_head`** (matching `protocol_r10.md:97, 156` and Astra #1b `P0-03`):
  - Stamp `oci_tree_sha256` (`git rev-parse HEAD:oci`) AND `estimator_config_sha256` on every baseline job record emitted by `_worker_run_job` and `_worker_run_sealed_estimator_job`.
  - Pin immutable archival `FROZEN_R9_OCI_TREE_SHA256 = "125cdf52db6e5d6faefcc1c0c2c42f04ccf58387"` (`5a8fd576:oci`) in `run_r10_dev_sweep.py` alongside `FROZEN_V35_DEFAULT_CONFIG_SHA256` and `FROZEN_R9_DEFAULT_CONFIG_SHA256`.
  - Accept a baseline map as implementation-authenticated when EITHER (i) `oci_tree_sha256 == FROZEN_R9_OCI_TREE_SHA256` (clean M1/archival baseline run — works at ANY M1 commit whose `oci/` is bit-identical to `5a8fd576`, zero circularity!) OR (ii) during sealed single-commit execution, `r9_commit_single == expected_r9_commit_sha` (`prov["git_head"]` — NOT mismatched `frozen_estimator_commit`!) accompanied by verified `estimator_tree_matches_frozen == True` + verified `baseline_config_provenance` (passed explicitly via a sealed-provenance attestation token from `run_r10_sealed_eval.py`, NEVER open to unanchored ad-hoc caller override!).

#### 2. `AUD10-M1C-P1-02` (P1 — `@impl-calib-r10`): Residual `P0-03` Optional `estimator_config_sha256` & Unanchored `v35_base` Bypass
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:3186-3192, 3216-3236`
- **Defect:** Lines `:3216-3223` allow `base_meta.get("estimator_config_sha256") is None` and `r9_meta.get("estimator_config_sha256") is None` to pass `v35_cfg_ok` / `r9_cfg_ok` unconditionally, and `:3188-3189` allow `overrides is None` to pass `_baseline_overrides_clean`. Furthermore, `v35_base` does not check implementation provenance (`oci_tree_sha256` or commit anchor).
- **Live Reproducer Results (`audit_r10_m1c_out.json`):**
  1. Deleting `estimator_config_sha256` and `overrides` from both baseline maps and replacing `v35_base`'s `commit_sha` with an arbitrary unanchored commit (`"deadbeef" * 5`) earned **`11111` PASS**.
  2. Cloning `v35_base` into `r9_base`, setting `variant="round9_unified"`, `commit_sha="5a8fd576..."`, `has_strict_schema=True`, omitting `estimator_config_sha256`, and perturbing a single scalar `ate_pred += 1e-12` on 1 draw earned **`11111` PASS**.
- **Required Fix:** Make `estimator_config_sha256` (`== FROZEN_V35_DEFAULT_CONFIG_SHA256` / `FROZEN_R9_DEFAULT_CONFIG_SHA256`), `overrides` (subset of `_BASELINE_RUNTIME_ONLY_OVERRIDE_KEYS`), and baseline implementation authentication (`oci_tree_sha256 == FROZEN_R9_OCI_TREE_SHA256` or authenticated sealed-run provenance) **strictly mandatory (non-`None`)** on BOTH `v35_base` AND `round9_unified` baseline maps; update synthetic fixtures in `tests/test_r10_adjudicator.py` accordingly and add regression tests for both reproducers above.

---

## 8. M1d Re-Audit (`r10-freeze @ 4644f7654b2abad24902314512fdba5f06d6e406`, 2026-12-28)

- **Audited M1d Freeze Candidate Commit (`M1D_PINNED_SHA`):** `4644f7654b2abad24902314512fdba5f06d6e406` (strict descendant of `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 37bdc38b0f30c1785518fd8ad418607eaf442f2bdd3350a8bd4bc7f8fe028956`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/` Immutability & Sealed Lock:** `git diff 5a8fd576..4644f765 -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse 4644f765:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`), `V35_BASE` default intact, `scripts/swarm/run_sealed_eval.py` (`7f0c7e5f...`) unchanged with `10/10` retired sealed suites locked, `.r10_sealed_one_shot_claims/` absent, **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1d Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `1` non-blocking P2 (`AUD10-M1D-P2-01`: fail-closed legacy `v35_base` S2/S3 producer-consumer consistency item in `run_r10_dev_sweep.py`, recommended before M2 `v35_base` baseline sweep & mandatory before M3 freeze)**
  - **Prior Internal Audit #1 & #1c Findings:** **`8/8` Audit #1 (`AUD10-M1-P1-01..04`, `AUD10-M1-P2-01..04`) + `2/2` Audit #1c (`AUD10-M1C-P1-01`, `AUD10-M1C-P1-02`) = `10/10` CLOSED.**
  - **External Astra Audit #1c Findings (`astra_audit_01c_m1.md`):** **ALL `10/10` CLOSED** (`2` P0: `P0-01`, `P0-03`; `7` P1: `P1-03..08`, `M1b-03`; `1` P2: `P2-03`).
  - **Unlock Scope:** Ready for **`[APPROVED: R10_DEV_UNLOCK]`** once External Astra Audit #1d concurs alongside `theorist-r10` (`#1309`) & `honesty-r10` (`#1310`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 8.1 Programmatically Verified M1d 64-Hex SHA-256 Registry (`r10-freeze @ 4644f765`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `cb18ade15b84d77dd3df69f61d96d979c878dd1f75f609d08fff9b7c6fde1569` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`P2-03` comment/name sync only; runtime math & manifests bit-identical to M1c) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Matches `dgp_manifest_r10.md` (`117/117` top-level decls blocked; `31/31` `oci/swarm_pipeline` AST `0` violations) |
| `docs/swarm/round10/protocol_r10.md` | `b95ea6c48c0b2f468e77bfd62f8d511534f1dd9203201c6f7ee5ea5af2cdbbf3` | Matches `dgp_manifest_r10.md` (`:45` formal 4-Component Permitted Numeric Information Boundary) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `2f89b18d6f3a3a9a29d5d04b163d3da31e4b2ee7c3cb13022f8aea9726649e94` | All pins & `:64` 4-Component Information Contract synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `a717b15830ea26bb441388ca7cc3dd34937049e6a9ffe337edfc25187eb5fe86` | `FROZEN_R9_OCI_TREE_SHA1 = 125cdf52...`, `FROZEN_CANDIDATE_FREEZE_COMMIT = PENDING_M3_FREEZE_COMMIT`; `50/50` red-team checks PASS (`1` P2 noted in §8.4) |
| `scripts/swarm/run_r10_sealed_eval.py` | `e84772460a7604f0cf16a6da4ea82af428d5454440faefb5a47082fb5427e9c0` | Pins `cb18ade1...`, `8d3e77eb...`, `125cdf52...`, `FROZEN_ESTIMATOR_BASELINE_COMMIT = PENDING_M3_FREEZE_COMMIT`; `M1b-03` `9/9` two-interruption pairs & `P1-07` accounting PASS |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a69753e58de9071895fafca4c360445dacc5f7cd4787cdfe8e2a690dd8128067` | Targeted `-k "numeric_notes or reversal or pooled_12draw or manifest or anti_cheating"`: `23/24` PASS in sandbox (`1` env-qualified: `econml` on retired-lock import) |
| `tests/test_r10_adjudicator.py` | `7746e08b3c7b399777ae64e24ab50dd4255c825cc47b30c0fa18252a634ed14a` | `100%` PASS |
| `tests/test_r10_sealed_runner.py` | `92290da1f60bbeb83e8d11e77335c984782ee6575770c0953f9330de8a719c06` | Combined runner + adjudicator: `74/75` PASS in sandbox (`1` env-qualified: `econml`); isolated `-k "astra_m1d or astra_m1c or aud10_m1"`: `22/22` PASS (`61.35s`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`4644f765\|clean\|none`) | `37bdc38b0f30c1785518fd8ad418607eaf442f2bdd3350a8bd4bc7f8fe028956` | Clean spotless freeze worktree verified |

### 8.2 Complete M1d Closure Matrix (`AUD10-M1C-P1-01/02` + All `10/10` Astra #1c Findings)

All adjudicator red-team probes below were independently executed on BOTH `dev` (`D=4`) and `d8_strict` (`D=8`) profiles via read-only `audit_r10_m1d.py` (`50/50` PASS) against `/data1/ken/pcori_dev/r10-freeze @ 4644f765`:

| Finding ID | Scope | Independent M1d Verification (`4644f765`) | Status |
|---|---|---|---|
| **`P0-01`** | Formal 4-Component Numeric Boundary | `protocol_r10.md:45` & `dgp_manifest_r10.md:64` explicitly codify (A) Excluded Proper-Subset Surface Class (`R^2_Bayes === 0.0`, Locks 1–6), (B) Explicitly Permitted 4-Component Physical-SI Boundary (`Q_1(C)` incl. `K_mod3` `<= 0.35 < R2_SI` and cross-family additive $\cup$ same-sign bijection, both annihilated by `digit_blind`/`value_randomized`), and (C) population (`N=250k`) vs finite-sample $O(1/n)$ scope; targeted DGP M1d sentinels PASS (`23/24`, sole `F` = `econml` env qualification on retired-lock import). | **CLOSED** |
| **`P2-03`** | Numeric-Note Comment/Name Sync | Verified `0` stale occurrences across `D`/`T`/`P`/`M`: `_ratio_3lock` removed (`_ratio_6lock` present), `R2_SI >= 0.80` aligned, odd-under-$\sigma_{\text{unit}}/\sigma_{\text{disp}}$ vs even-under-visit-exchange comment synced, `T:10` updated to globally $C^\infty$ 6-Lock wave. | **CLOSED** |
| **`AUD10-M1C-P1-01`** | Circular `r9_commit_anchored` Deadlock | `_authenticate_baseline_execution_identity` cleanly separates execution HEAD from `oci/` tree (`FROZEN_R9_OCI_TREE_SHA1 = 125cdf52...`, optional pinned `FROZEN_CANDIDATE_FREEZE_COMMIT` at M3 with zero SHA-1 circularity because `C_pin:oci == C_est:oci`). Genuine `4644f765` baselines PASS **`11111`** on BOTH `dev` & `d8_strict` (both standalone M2 dev and simulated M4 sealed calls passing `expected_v35/r9_commit_sha = exp_head`, `expected_frozen_candidate_commit_sha`, `expected_baseline_oci_tree_sha1`). | **CLOSED** |
| **`AUD10-M1C-P1-02` & `P0-03`** | Mandatory Baseline Config, Tree, Raw Fingerprint & Strict S1 | Fake commit `"deadbeef"*5` -> **`00000`**; wrong `oci_tree_sha1` -> **`00000`**; omitted `estimator_config_sha256` / `oci_tree_sha1` / `overrides` -> raises `ValueError`; V35 cloned into R9 with `ate_err += 1e-10` -> **`00000`** via immutable raw-prediction fingerprint; omitted `baseline_config_provenance` rejected by `verify_clean_frozen_provenance`; strict S1 contract (`ALLOWED_S1_ABSTENTION_REASONS`, `point_estimate_withheld=True`, zero leftover metrics/arrays) verified. | **CLOSED** |
| **`P1-03`** | Decision / Degeneracy / Strict `bool` | Nonfinite `selected_alpha` -> **`00000`**; `point_estimate_withheld=True` on released -> **`00000`**; string `"false"` `neural_numeric_active` -> **`00000`**; recomputed degeneracy rejects fabricated `slope=inf` / fake degeneracy flags. | **CLOSED** |
| **`P1-04`** | S2 Flatness & `ctx_coherence_recomputed` | Omitted `selected_alpha` on non-flat S2 -> **`00000`**; failing `ctx_coherence_recomputed = 0.5` with stale `ctx_coherence_ok = True` -> Gate 3 FAIL (`11011`). | **CLOSED** |
| **`P1-05`** | Manski/Wall Raw-vs-Summary & Masks/CI | `1e-10` Manski raw-vs-summary mismatch -> Gate 4 FAIL; deleted raw `manski_ate_ci_bound` -> Gate 4 FAIL; string `query_structural_supported` -> Gate 4 FAIL; stale `ci_covers=True` on `[80, 90]` -> **`00000`**. | **CLOSED** |
| **`P1-06`** | Authenticated Prefix Study Digest | Arbitrary distinct 64-hex `prefix_study_input_digest` in standalone `score_records` -> Gate 5 FAIL (`11110`); `exp_prefix_digests_by_key` independently authenticates prefix digest. | **CLOSED** |
| **`P1-07`** | Exclusive Accounting Conservation | Impossible `execution_n_errors = 999` raises `ValueError`; 1 missing job + `execution_n_errors = 1` conserves `scored + failed + missing == expected` and `attempted <= expected`; `SealedVerificationError.accounting` tested in `test_astra_m1d_p0_03_mandatory_baseline_prov_and_p1_07_exclusive_verification_accounting` (PASS). | **CLOSED** |
| **`P1-08`** | Mandatory Provenance & Checkpoint Digest | Uniform omission of ANY of `suite`, `seed`, `overrides`, `manifest_sha256`, `study_input_digest`, `oci_tree_sha1`, `checkpoint_config_sha256` raises `ValueError` on BOTH `dev` & `d8_strict`; cross-role manifest & paired `study_input_digest` agreement enforced. | **CLOSED** |
| **`M1b-03`** | Idempotent Multi-Interruption Recovery | `test_astra_m1d_m1b_03_all_9_two_interruption_pairs_and_completion_verification` PASSED (`9/9` ordered two-interruption boundary pairs through completion and both verification modes); code inspection confirms `pending_head_nonce` adoption and synchronous `mirror_needs_repair` preserve exact 1-to-1 `known_run_nonces` bijection without orphan nonces. | **CLOSED** |

### 8.3 Environment Qualifications (Strict Sandbox Transparency)

All audit scripts and pytest invocations ran strictly read-only inside Standard Sandbox Mode (`BypassSandbox: false`, `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`) against Python `3.13.7` + `/tmp/r10_auditor_deps` (which lacks host-mounted `econml` and `torch`):
- `tests/test_r10_sealed_runner.py` + `tests/test_r10_adjudicator.py`: **`74/75 PASSED`** (`81.98s`). Sole failure: `test_repo_wide_cleanliness_catches_root_untracked` calling `capture_r10_sealed_provenance` -> `_build_r10_estimator` -> `oci/swarm_pipeline/unified_v3.py:31` (`ModuleNotFoundError: No module named 'econml'`).
- Isolated `-k "astra_m1d or astra_m1c or aud10_m1"`: **`22/22 PASSED`** (`61.35s`).
- Targeted `tests/test_adversarial_healthcare_r10_dgps.py -k "numeric_notes or reversal or pooled_12draw or manifest or anti_cheating"`: **`23/24 PASSED`** (`262.50s`). Sole failure: step 4 of `test_anti_cheating_blocks_all_r10_law_ids_symbols_metadata_and_preserves_prior_locks` importing `scripts/swarm/run_sealed_eval.py` -> `unified_v3.py:31` (`econml`), AFTER steps 1, 2, 2b (`100%` AST & `117/117` DGP decl coverage), and 3 (`60/60` law IDs + negative snippets) all passed!

### 8.4 Non-Blocking M1d Finding (`0` P0, `0` P1, `1` P2 — Mandatory Closure Before M3 Freeze)

#### `AUD10-M1D-P2-01` (P2 — `@impl-calib-r10`): Producer/Consumer Legacy `v35_base` S2/S3 Mismatch on Collapsed Flat-CATE Draws (`run_r10_dev_sweep.py`)
- **Location:** `scripts/swarm/run_r10_dev_sweep.py:1584-1590` vs `:2480-2484, 2634-2635, 2910-2923, 3912-3916, 3973`
- **Defect (Fail-Closed False-Rejection Risk on Unmodified Frozen `v35_base`):**
  - Unmodified frozen `v35_base` (`UnifiedCausalPipelineV35()` @ `5a8fd576`, `use_feasibility_gates=False` $\implies$ `has_strict_schema=False`) does **not** run Round 9's post-projection flat-CATE collapse (`oci/swarm_pipeline/unified_v3.py:19228` is gated on `if use_feas_gates and alpha_star > 0.0`). Consequently, when `v35_base` selects `selected_alpha > 0.0` (e.g. `0.25`) AND `project_midpoint_preserving_arms` (`unified_v3.py:9917`) hits its flat fallback (`q_ptp == 0.0`) or `[0, 1]` box clamping yields `0 < q_ptp <= 1e-8 * scale`, `v35_base` emits a valid `CausalPrediction` passing full-arg `pred.validate(...)`.
  - `_evaluate_single_prediction` (`run_r10_dev_sweep.py:1585-1589`) classifies this legacy record via `is_opened_legacy = (selected_alpha > 0.0) and (q_ptp > 1e-8 * scale)` $\implies$ **`state = "S2"`** while persisting `decision["selected_alpha"] = 0.25` and `decision["cate_abstained"] = True` (with `metrics["flat_alpha0_ok"] = True`).
  - However, M1d's `_baseline_record_valid` (`:3912-3916`, applied to all `base_all.values()` at `:3973`) invokes `_validate_released_metrics_finite` (`:2480-2484, 2634`) and `_check_released_hard_coherence` (`:2910-2923`), which unconditionally reject `state == "S2"` whenever `selected_alpha != 0.0` or `q_ptp != 0.0`.
- **Live Reproducer (`audit_r10_m1d_out.json`):** Passing a `pred.validate()`-passing `v35_base` prediction (`selected_alpha = 0.25`, `q_ptp = 0.0` or `5e-9 * scale`) through `_evaluate_single_prediction` yields `state = "S2"`, `validate_ok = True`, `flat_alpha0_ok = True`, yet fails `_validate_released_metrics_finite` (`['decision.S2_selected_alpha_not_zero']` / `['decision.S2_selected_alpha_not_zero', 'S2_query_cate_not_exact_flat']`) and `_check_released_hard_coherence` (`False`), flipping `v35_baseline_authenticated = False` and **`00000`** across all 5 gates if even 1 of `120` dev or `240` sealed `v35_base` draws hits this path.
- **Why P2 (Non-Blocking for M1 Dev Unlock) & Required Pre-M3 Fix:**
  - Strictly fail-closed (`0` false passes, `0` security/custody/shortcut weakness, `0` DGP/manifest/`oci/` impact); `run_r10_dev_sweep.py` is already scheduled for an M3 freeze edit to pin `FROZEN_CANDIDATE_FREEZE_COMMIT`.
  - **Clean 1-line fix (recommended before running the M2 archival `v35_base` dev baseline sweep, mandatory before M3 freeze lock):** Align legacy `v35_base` state classification in `_evaluate_single_prediction` (`run_r10_dev_sweep.py:1585-1589`) to `is_opened_legacy = bool(selected_alpha is not None and selected_alpha > 0.0)` (leaving `state == "S2"` strictly for `selected_alpha == 0.0`, where `project_constant_contrast_box_and_moments` guarantees exact `q_ptp == 0.0`, and routing collapsed `selected_alpha > 0` legacy `v35_base` draws to `state = "S3"` with `degenerate_query_cate = True` — zero relaxation of any P0-03 or P1-04 invariant!), plus 1 regression test in `tests/test_r10_adjudicator.py`.

---

## 9. M1e Re-Audit (`r10-freeze @ c144396069f35340ef7883e7d93d0a506a6115e0`, 2026-12-28)

- **Audited M1e Freeze Candidate Commit (`M1E_PINNED_SHA`):** `c144396069f35340ef7883e7d93d0a506a6115e0` (strict descendant of `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = c84f9a33183d758f8b6fd9cb657574a96cf04ffd463217423a8c4d3015b8a84e`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/` Immutability & Sealed Lock:** `git diff 5a8fd576..c1443960 -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse c1443960:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`), `V35_BASE` default intact, `scripts/swarm/run_sealed_eval.py` (`7f0c7e5f...`) unchanged with `10/10` retired sealed suites locked, `.r10_sealed_one_shot_claims/` absent, **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1e Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1d Findings (`astra_audit_01d_m1.md`):** **ALL `9/9` CLOSED** (`2` P0: `P0-01`, `P0-03`; `7` P1: `P1-03..08`, `M1b-03`).
  - **Prior Internal Audit Findings (`AUD10-M1-P1-01..04`, `AUD10-M1-P2-01..04`, `AUD10-M1C-P1-01/02`, `AUD10-M1D-P2-01`):** **ALL `11/11` CLOSED.**
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1e Re-Audit #1e alongside `theorist-r10` (`#1323`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 9.1 Programmatically Verified M1e 64-Hex SHA-256 Registry (`r10-freeze @ c1443960`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `75f38873ddc0689fdea98229f6f9e6d9189dc02f27cea6c63d12b44ca9d604d7` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py:92-94` pin (4-line docstring sync ONLY; runtime math & manifests bit-identical to M1c/M1d) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Matches `dgp_manifest_r10.md` (`31/31` `oci/swarm_pipeline` AST `0` violations) |
| `docs/swarm/round10/protocol_r10.md` | `133e76bd973c71fcf41cc62101397a39b94f549ab93bf52020695cfa7e088100` | Matches `dgp_manifest_r10.md` (`§4.8 #1..#7` exact multi-role $\sigma$-algebra contract) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `d58e67b78c0170f6cc9d07b227717bcf695ef1a2d0ac7f687a191d3bbfc65f96` | All `12/12` pin checks PASS (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `4131435fba274deec119c0db09cdfffd664e0110ceb772e450ee92831ff468ee` | `FROZEN_CANDIDATE_FREEZE_COMMIT = PENDING_M3_FREEZE_COMMIT`; `40/40` M1e red-team probes & `AUD10-M1D-P2-01` PASS |
| `scripts/swarm/run_r10_sealed_eval.py` | `81cd7f96e472af5132e0c96d35520cc8c76c1fe8bd856a7160310b32b9c808ac` | Pins `75f38873...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT`; `18/18` `M1b-03` 2-phase crash recoveries PASS |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `2e25ccc215b58e76b407ec5d297bdc306d391b8aeec1a502245cebf2154530f6` | Targeted `-k "numeric_notes or reversal or pooled_12draw or manifest"`: **`23/23` PASS** (`276.59s`, incl. `F_raw` & multi-role $\tilde\tau_4$/$\tau_2$ sentinels!) |
| `tests/test_r10_adjudicator.py` | `0bc83722821b6dd8d35f1ada73d5982c1f449aef90514b9771632ac7b40ba02c` | `100%` PASS |
| `tests/test_r10_sealed_runner.py` | `4f328d88f5ee3d44d10f46dea6b0a0db27bcf151dca99b707d39905d57cc13a1` | Combined runner + adjudicator: **`80/81` PASS** in sandbox (`227.46s`; sole failure = `test_repo_wide_cleanliness_catches_root_untracked` `econml` env qualification); isolated `-k "astra_m1e"`: **`6/6` PASS** (`89.30s`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c/M1d; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c/M1d; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`c1443960\|clean\|none`) | `c84f9a33183d758f8b6fd9cb657574a96cf04ffd463217423a8c4d3015b8a84e` | Clean spotless freeze worktree verified |

### 9.2 Complete M1e Closure Matrix (`9/9` Astra #1d Findings + `AUD10-M1D-P2-01`)

All Track 2 hostile red-team probes below were independently live-executed on BOTH `dev` (`D=4`) and `d8_strict` (`D=8`) profiles via read-only `audit_r10_m1e.py` (**`40/40` PASS**) against `/data1/ken/pcori_dev/r10-freeze @ c1443960`:

| Finding ID | Independent M1e Verification (`c1443960`) | Status |
|---|---|---|
| **`P0-01` (§4.8 #1..#7)** | Verified `0` `"lossless bijection"` claims across `D`/`P`/`M`; exact multi-role fixed-point invariant $\sigma$-algebras $\mathcal{F}_1..\mathcal{F}_6$, many-to-one recoverability on opposite-unit rows, $Q_1(C)$ base-10 leading-significand truncation, $O_p(1/n)$ vs $O_p(n^{-1/2})$ sampling scale, scalar `digit_blind` constant-`0.0` collapse vs Lock-3 `tf_width_raw`, and `F_raw` classification (`<= 0.20 < R2_SI`) & symmetry/runtime-control annihilations all verified in `23/23` passing DGP tests (`276.59s`). | **CLOSED** |
| **`P0-03`** | Canonical float64 `_baselines_numerically_distinct` blocks JSON `14.0 -> 14` (`00000`) & released `abstention_reason=""` (`00000`); `_git_is_commit_object` & `verify_clean_frozen_provenance` reject raw Git tree SHA `125cdf52...` as `commit_sha`/`git_head` (`00000` / `False`) and reject mismatched `oci_tree_sha1` (`False`); canonical oracle authority rejects baseline `ate_pop` substitution (`00000`); `_ALL_DETERMINISTIC_JOB_KEYS` covers all new provenance fields; genuine `c1443960` passes `11111` on BOTH `dev` & `d8_strict`. | **CLOSED** |
| **`P1-03`** | `oracle.eif_se_n = +inf` and `"Infinity"` fail `00000`; omitted `binary_slope0` on non-degenerate binary release fails `00000`; query dispersion (`q_ptp`, `q_mu0_ptp`, `q_mu1_ptp`) & `query_ate_coherent` reconciled. | **CLOSED** |
| **`P1-04` + `AUD10-M1D-P2-01`** | Strict S2 `cate != ate` (`00000`), S2 `ctx_cate_ptp = 0.05` (Gate 3 FAIL), S3 `ctx_cate_ptp = 0.0` (Gate 3 FAIL), non-empty `validation.state_issues` (Gate 3 FAIL) all blocked. Live repro of `AUD10-M1D-P2-01`: `pred.validate()`-passing legacy `v35_base` (`selected_alpha=0.25`, `q_ptp=0.0`) now emits `state="S3"`, `cate_abstained=False`, `degenerate_query_cate=True`, `bad_fin=[]`, `coh_ok=True`! | **CLOSED** |
| **`P1-05`** | Simultaneous `n_q=2` + shortened masks on wall law fails Gate 4; `manski_ci_eval.present=False` while raw `manski_ate_ci_bound` exists fails Gate 4; all 12 `wall_eval` numerical fields & 4 boolean subflags validated & reconciled. | **CLOSED** |
| **`P1-06`** | Caller-supplied `expected_prefix_study_digests` disagreeing with canonical law raises `ValueError`; tampered `capture_shift_batch_indep.max_pred_diff=1e-9` fails Gate 5; `prefix_study_input_digest` bound into `_compute_checkpoint_config_sha256` across dev & sealed production/loading/rescore. | **CLOSED** |
| **`P1-07`** | Subgroup (`n_factual_*`, `n_ablation_*`) and total counts derived from one exclusive per-job partition with `n_unallocated_execution_errors`; untrusted `run_meta.n_errors`/`n_jobs_expected` excluded from authoritative accounting; non-dict JSON root rejected with `ValueError` (zero `AttributeError`). | **CLOSED** |
| **`P1-08`** | Candidate wrong `oci_tree_sha1` rejected (`00000`/`ValueError`); `jobs_sha256_manifest.json`, complete `jobs` metadata map, and matching `run_meta.jobs_manifest_sha256` strictly required in score-only directories; candidate `estimator_config_sha256` & manifest authority verified. | **CLOSED** |
| **`M1b-03`** | 2-phase crash-safe recovery (Phase 1 durable tail progress reconciliation across `head -> claim -> mirror` at existing nonce history; Phase 2 nonce turnover ONLY after synchronized progress) verified across ALL `18/18` (`16` combined `{progress} x {turnover}` + `2` mid-Phase-1 crash) sequences through completion & both `verify_sealed_run` modes in `-k "astra_m1e"` (`6/6` PASS). | **CLOSED** |

---

## 10. M1f Re-Audit (`r10-freeze @ bc77a5a981535d0556af2f59b59a909ffb65bec1`, 2026-12-28)

- **Audited M1f Freeze Candidate Commit (`M1F_PINNED_SHA`):** `bc77a5a981535d0556af2f59b59a909ffb65bec1` (strict descendant of `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 6da7862de926dd308f2b484425437a5173529451d9e786d3d63468e7b6ee7dbd`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/` Immutability & Sealed Lock:** `git diff 5a8fd576..bc77a5a9 -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse bc77a5a9:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`), `V35_BASE` default intact, `scripts/swarm/run_sealed_eval.py` (`7f0c7e5f...`) unchanged with `10/10` retired sealed suites locked, `.r10_sealed_one_shot_claims/` absent, **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1f Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1e Blockers (`astra_audit_01e_m1.md`):** **ALL `3/3` M1 BLOCKERS CLOSED** (`P0-01` strict-inclusion $\mathcal{G}_m \subsetneq \mathcal{I}(\tau)$ + $A_{\text{same}}$ + $W_1..W_3$ + Class 1..5; `P0-03`/`P1-03` canonical structural-wall EIF availability across all `24/24` real wall draws + 30-law 120-draw real-law no-fit integration; `AUD10-M1E-P1-01` two-phase recoverable staged worker publication across all 10 child-process boundaries + orphan `.npz` refusal).
  - **External Astra Audit #1e Secondary Pre-M3 P2s (`§10.2`):** **ALL `4/4` CLOSED** (`AUD10-M1E-P2-01..04`).
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1f Re-Audit #1f alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 10.1 Programmatically Verified M1f 64-Hex SHA-256 Registry (`r10-freeze @ bc77a5a9`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py:92-94` pin; docstring-stripped executable AST (`cb988dc0...`) bit-identical across `4644f765 == c1443960 == bc77a5a9` |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Matches `dgp_manifest_r10.md` (`31/31` `oci/swarm_pipeline` AST `0` violations) |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Matches `dgp_manifest_r10.md` (`§4.6` exact 5-involution $\mathcal{I}(\tau)$ vs $\mathcal{G}_m \subsetneq \mathcal{I}(\tau)$ + $A_{\text{same}}$) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | All pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `8c06f814eecde6b5b109f98e018eb592b54c1aae01134148d6a024bced6fed47` | Canonical wall EIF availability + `AUD10-M1E-P2-01/03/04` + `PENDING_M3_FREEZE_COMMIT` active |
| `scripts/swarm/run_r10_sealed_eval.py` | `18dfb2c7fb0b603fc6e73addbf5d7543f43f619c59547ddcae81afc69359f3de` | Pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT`; staged worker publication + `AUD10-M1E-P2-02` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `d5020a7247a1c86e110b574ae7f07884619a0cbff7b1c0d6584f22144fdb02c5` | Targeted `-k "numeric_notes or reversal or pooled_12draw or manifest"`: **`23/23` PASS** (`253.62s`, incl. $W_1..W_3$ witnesses, $A_{\text{same}}$, Class 1..5!) |
| `tests/test_r10_adjudicator.py` | `7b0b22caedbc4b143f485b6f1716a750372baa557f059310629234d70d73f8da` | `100%` PASS (incl. 30-law 120-draw real-law no-fit wall EIF integration & `P2-01/03/04`!) |
| `tests/test_r10_sealed_runner.py` | `3728aac37a9d3f25aa2b6ab1538754efed1f3ebf5014d1a38dab5eeb46c94f3f` | Combined runner + adjudicator: **`84/85` PASS** in sandbox (`83/85` in bare uv Python + `1/1` `test_astra_m1f_p1_01` child-process publication test PASS via `/tmp/r10_auditor_venv` in `86.67s`; sole sandbox failure = `test_repo_wide_cleanliness_catches_root_untracked` `econml` env qualification) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c/M1d/M1e; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c/M1d/M1e; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`bc77a5a9\|clean\|none`) | `6da7862de926dd308f2b484425437a5173529451d9e786d3d63468e7b6ee7dbd` | Clean spotless freeze worktree verified |

### 10.2 Complete M1f Closure Matrix (`3/3` Astra #1e Blockers + `4/4` Secondary Pre-M3 P2s)

| Finding ID | Independent M1f Verification (`bc77a5a9`) | Status |
|---|---|---|
| **`P0-01` (§4.6 & `L228`)** | Verified `9/9` wording checks (`0` `"lossless bijection"`, $\mathcal{G}_m \subsetneq \mathcal{I}(\tau)$ strict inclusion, $W_1..W_3$ witnesses, $A_{\text{same}}$ conditional neutral-subspace theorem across `P:45`, `M:64`, `D:2319-2339`); docstring-stripped executable AST bit-identical across `4644f765 == c1443960 == bc77a5a9`; targeted DGP pytest **`23/23` PASS** (`253.62s`). | **CLOSED** |
| **`P0-03` + `P1-03`** | Independently verified `_canonicalize_oracle_eif_se` across ALL **`24/24`** real structural-wall draws (`8/8` `adv_r10_dev` + `16/16` `adv_r10_sealed`, boolean-only for sealed!) -> `(None, False)` and ALL `112/112` structurally identified `adv_r10_dev` draws -> positive finite `(val, True)`; `8/8` hostile EIF inputs (`+inf` on ident, `-inf`/`NaN`/`0.0`/`"Infinity"` on wall, `-0.1`/`True`/`None` on ident) raise `ValueError`; spoofing `structurally_identified=False` + `eif_se_n=None` on F4 fails **`00000`** on BOTH `dev` & `d8_strict`; full 30-law 120-draw real-law no-fit integration test PASSES in `tests/test_r10_adjudicator.py`. | **CLOSED** |
| **`AUD10-M1E-P1-01`** | Executed `test_astra_m1f_p1_01_worker_publication_boundaries_child_process_recovery_and_orphan_refusal` LIVE via `/tmp/r10_auditor_venv` (`86.67s`, **`1/1` PASS**): ALL `10/10` child-process `os._exit(137)` worker-publication boundaries (ordinary + capture-shift prefix) + direct job-without-commitment + fail-closed bare orphan `.npz` refusal + tampered bundle & leftover staging dir rejection verified through full 3-variant archive completion & BOTH verifier modes; all `52/52` `M1b-03` recovery checks retained. | **CLOSED** |
| **`AUD10-M1E-P2-01..04`** | Independently verified: `P2-01` exact `cate == ate` rejects 1-ULP (`math.nextafter`) S2 shift with **`00000`** on BOTH `dev` & `d8_strict`; `P2-02` structural-only `verify_sealed_run(recompute_scorecard=False)` rebuilds & checks prefix `checkpoint_config_sha256` (PASS); `P2-03` missing `run_meta.json` in completed score-only dir raises `ValueError` (PASS); `P2-04` explicit conflicting `manifest_sha256` raises `ValueError` & Gate 6 requires both `estimator_config_sha256` and `oci_tree_sha1` binding for promotion (PASS). | **CLOSED** |

---

## 11. M1g Re-Audit (`r10-freeze @ 414c2ad0b0b8e86dbf5db142445e7a4fccafecef`, 2026-12-28)

- **Audited M1g Freeze Candidate Commit (`M1G_PINNED_SHA`):** `414c2ad0b0b8e86dbf5db142445e7a4fccafecef` (strict descendant of `bc77a5a9` / `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = b3021568b22b5d92e82c4f706ab8548ee559db685389a6ce4a8665e2d0382405`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP & Protocol Immutability, & Sealed Lock:** `git diff 5a8fd576..414c2ad0 -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse 414c2ad0:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs M1f `bc77a5a9` across `D` (`adversarial_healthcare_r10_dgps.py`), `A` (`anti_cheating.py`), `P` (`protocol_r10.md`), `M` (`dgp_manifest_r10.md`), and `L` (`run_sealed_eval.py`, `10/10` retired locks intact); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1g Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1f Findings (`astra_audit_01f_m1.md`):** **ALL `2/2` P1s CLOSED** (`AUD10-M1E-P1-01` deterministic ordered staging cleanup + live-match adoption across all `11` individual cleanup-removal boundaries & foreign remnant refusal; `AUD10-M1F-P1-01` post-commit worker exception isolation across all `6` injection locations + pre-publication error preservation) and **ALL `2/2` P2s CLOSED** (`AUD10-M1F-P2-01` all 7 identical population pairwise expressions registered in finite-draw `ctx`/`q` loop; `AUD10-M1F-P2-02` explicit `"eif_se_n" in oracle` key-presence enforcement on structural walls).
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1g Re-Audit #1g alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 11.1 Programmatically Verified M1g 64-Hex SHA-256 Registry (`r10-freeze @ 414c2ad0`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to M1f `bc77a5a9`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to M1f `bc77a5a9`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to M1f `bc77a5a9` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to M1f `bc77a5a9`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Updated for `AUD10-M1F-P2-02` explicit `"eif_se_n" in ora` key-presence enforcement; `PENDING_M3_FREEZE_COMMIT` active |
| `scripts/swarm/run_r10_sealed_eval.py` | `9e9f9e30eeef156479a172d44be6923657173d57f2a5c2a97b20e5f13b544ade` | Updated for `AUD10-M1E-P1-01` ordered staging cleanup + `AUD10-M1F-P1-01` post-commit exception isolation; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Targeted `-k "numeric_notes"`: **`21/21` PASS** (`243.55s`, closing `AUD10-M1F-P2-01`) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | `100%` PASS (incl. `test_astra_m1g_p2_02_missing_unavailable_eif_key_rejected_memory_disk_and_rescore`) |
| `tests/test_r10_sealed_runner.py` | `5044f29642fff16df56605ebeaa90ea739a676a0f51de2bc43a7457fccc5623d` | Isolated `-k "astra_m1g"`: **`2/2` PASS** (`64.12s`); full runner + adjudicator: **`86/87` PASS** (`342.80s`) via sandbox venv `/tmp/r10_auditor_venv` (sole failure = `test_repo_wide_cleanliness_catches_root_untracked`, `ModuleNotFoundError: No module named 'econml'` sandbox-only env qualification) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c/M1d/M1e/M1f; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c/M1d/M1e/M1f; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`414c2ad0\|clean\|none`) | `b3021568b22b5d92e82c4f706ab8548ee559db685389a6ce4a8665e2d0382405` | Clean spotless freeze worktree verified |

### 11.2 Complete M1g Closure Matrix (`2/2` Astra #1f P1s + `2/2` Astra #1f P2s)

| Finding ID | Independent M1g Verification (`414c2ad0`) | Status |
|---|---|---|
| **`AUD10-M1E-P1-01`** | Line-by-line inspection & live execution (`-k "astra_m1g"` **`2/2` PASS** in `64.12s` + full suite **`86/87` PASS** in `342.80s`): `_install_committed_publication_bundle` authenticates ALL live destinations against bundle SHA-256 before retiring staging via `_ordered_cleanup_committed_stage_dir` (unlinks staged payloads FIRST, `publication_bundle.json` LAST, then `os.rmdir` with directory `fsync`); `_durable_install_file` and `_authenticate_and_complete_staged_bundle` (`_resolve_verified_copy`) resolve cleanly from hash-verified live copies when staged copies were already unlinked during cleanup; `_cleanup_verified_remnant_stage_dir` cleans empty/hash-verified remnants while failing closed on foreign/conflicting entries. Verified across ALL `11` individual cleanup-removal boundaries (ordinary & capture-shift prefix) + foreign remnant refusal through full 3-variant completion & BOTH `verify_sealed_run` modes. | **CLOSED** |
| **`AUD10-M1F-P1-01`** | Line-by-line inspection & live execution (`-k "astra_m1g"` **`2/2` PASS**): `_worker_run_sealed_estimator_job` detects `post_commit_evidence_exists` (`bundle_path` / `job_path` / `commit_path` / live NPZ / live prefix NPZ), preserves live `jobs/<variant>/<job_key>.json` and `job_stage_dir` untouched, writes isolated diagnostics to `operational_errors/<full_key>__<claim_nonce>.error.json` (`error_phase="post_commit_publication"`, `committed_publication_preserved=True`), allowing parent interruption & clean recovery adoption WITHOUT re-fitting through BOTH `verify_sealed_run` modes across ALL `6` post-commit injection locations (ordinary & capture-shift prefix); pre-publication exceptions retain structured `error_phase="pre_publication"` records in `job_path`. | **CLOSED** |
| **`AUD10-M1F-P2-01`** | Line-by-line equivalence check of `tests/test_adversarial_healthcare_r10_dgps.py` (`T:1276-1282` population vs `T:1695-1701` finite-draw `ctx`/`q` loop): all 7 identical population pairwise expressions (`pair_G1_ld_dint`, `pair_G2_raw_dint`, `pair_G3_punct_unit`, `pair_G4_w_raw`, `pair_G4_w_dint`, `pair_G5r_cr_ur`, `pair_G5e_ce_ue`) plus retained displayed-value checks (`pair_G5r_disp_rvr_ur`, `pair_G5e_disp_rve_ue`) executed across all 36 draws (`ctx` & `q`); targeted `-k "numeric_notes"` **`21/21` PASS** (`243.55s`). | **CLOSED** |
| **`AUD10-M1F-P2-02`** | Explicit `"eif_se_n" in ora` key-presence enforcement verified in `scripts/swarm/run_r10_dev_sweep.py` across `_validate_released_metrics_finite`, `_record_matches_canon_authority`, and `_records_oracle_agree`; independent live hostile probe confirms deleting `"eif_se_n"` on a structural-wall record (keeping `structurally_identified=False` and `eif_se_available=False` intact) flips BOTH `dev` and `d8_strict` scorecards from `11111` to **`00000`** (`4/4` PASS), plus `test_astra_m1g_p2_02_missing_unavailable_eif_key_rejected_memory_disk_and_rescore` PASS across standalone, in-memory, disk, and fresh-rescore paths. | **CLOSED** |

---

## 12. M1h Re-Audit (`r10-freeze @ 72543cea8726ac92aa4be7fb0bd68b53b2a65761`, 2026-12-28)

- **Audited M1h Freeze Candidate Commit (`M1H_PINNED_SHA`):** `72543cea8726ac92aa4be7fb0bd68b53b2a65761` (strict descendant of `414c2ad0` / `bc77a5a9` / `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = b437176d4e8a5e5e5cc62346e033813a4fb78aec87ea8e070d350d1eaa04a40b`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP, Protocol, Adjudicator Immutability & Sealed Lock:** `git diff 5a8fd576..72543cea -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse 72543cea:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs M1g `414c2ad0` across ALL `8/8` unchanged core files (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `10/10` retired sealed suites locked (`7f0c7e5f...`); `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1h Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1g Findings (`astra_audit_01g_m1.md`):** **ALL `2/2` P1s CLOSED** (`AUD10-M1G-P1-01` parent-owned shared `.job_publication_staging` lifecycle eliminating concurrent worker `FileNotFoundError` race; `AUD10-M1E-P1-01` zero unverified `shutil.rmtree` across all recovery branches via read-only `_validate_remnant_stage_dir` + `_cleanup_verified_remnant_stage_dir`) and **ALL `2/2` Pre-M3 P2s CLOSED** (`AUD10-M1G-P2-01` completed-archive cleanliness rejecting empty `.job_publication_staging` & abandoned hidden temp files + exception/recovery temp cleanup; `AUD10-M1G-P2-02` explicit `operational_error_persisted` / `operational_error_path=None` / `operational_error_persist_error` accounting) plus `honesty_r10.md:227` historical doc alignment verified.
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1h Re-Audit #1h alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 12.1 Programmatically Verified M1h 64-Hex SHA-256 Registry (`r10-freeze @ 72543cea`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to M1g `414c2ad0`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to M1g `414c2ad0`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to M1g `414c2ad0` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to M1g `414c2ad0`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Bit-identical to M1g `414c2ad0`; `PENDING_M3_FREEZE_COMMIT` active (`0` bytes diff) |
| `scripts/swarm/run_r10_sealed_eval.py` | `a3d9f7afc0b22030d7cef78529ac39ff1c8849bffd8e897f77667d3644bc647c` | Updated for `AUD10-M1G-P1-01`, `AUD10-M1E-P1-01`, `AUD10-M1G-P2-01`, `AUD10-M1G-P2-02`; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Bit-identical to M1g `414c2ad0` (`0` bytes diff) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | Bit-identical to M1g `414c2ad0` (`39/39` PASS) |
| `tests/test_r10_sealed_runner.py` | `f6e80256aabc6488907dd6914a212125b1255570b78fa890171c3a985641188c` | Isolated `-k "astra_m1h"`: **`1/1` PASS** (`39.93s`); full runner + adjudicator: **`87/88` PASS** (`379.21s`) via sandbox venv `/tmp/r10_auditor_venv` (sole failure = `test_repo_wide_cleanliness_catches_root_untracked`, `ModuleNotFoundError: No module named 'econml'` sandbox-only env qualification) |
| `docs/swarm/round10/honesty_r10.md` | `10ec797c64ea0d9d15b92dc2ec2b0760426340134f3c255868f784de17006d85` | Line 227 reconciled verbatim with payload-first, marker-last code (`honesty_guard_log.md:1715`) |
| `docs/swarm/honesty_guard_log.md` | `c91a73abd761618ab070f3052fbffaacb52659a6daa8839b4bb68dca291979b0` | Entry 59 recorded; `0` sealed leaks |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c–M1g; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c–M1g; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`72543cea\|clean\|none`) | `b437176d4e8a5e5e5cc62346e033813a4fb78aec87ea8e070d350d1eaa04a40b` | Clean spotless freeze worktree verified |

### 12.2 Complete M1h Closure Matrix & Exhaustive Deletion Audit (`2/2` Astra #1g P1s + `2/2` Pre-M3 P2s)

Exhaustive grep/AST audit of ALL **`15/15`** filesystem deletion calls (`os.unlink`, `os.rmdir`, `shutil.rmtree`) in `scripts/swarm/run_r10_sealed_eval.py` (`7,330` lines):
- `os.unlink` (`8` sites): `5` exception-path own-temp cleanups (`L335`, `L385`, `L441`, `L1265`, `L7043`), `1` parent-owned quiescent `_cleanup_abandoned_install_temp_files` (`L482`, strictly regular non-symlink files matching `_INSTALL_TMP_FILENAME_RE` outside staging), and `2` ordered per-job staging cleanup steps (`L1421` payloads first, `L1425` `publication_bundle.json` last).
- `os.rmdir` (`3` sites): `1` worker per-job empty `job_stage_dir` (`L1427` — NEVER `job_stage_dir.parent`!), and `2` parent-owned quiescent empty `staging_root` retirements (`L622` inside `_finalize_archive_cleanliness_before_scoring`, `L4114` after synchronous `_adopt_unrecorded_prior_checkpoints`).
- `shutil.rmtree` (`4` sites): strictly restricted to uncommitted Phase-1 pre-publication paths (`L1733`, `L2880`, `L3127`, `L4110`), each guarded by zero `publication_bundle.json` AND zero live artifacts (`job_path`, `commit_path`, `existing_npzs`, `existing_pref_npzs`) — **`0` unverified recovery `shutil.rmtree` calls remain anywhere in `run_r10_sealed_eval.py`**!

| Finding ID | Independent M1h Verification (`72543cea`) | Status |
|---|---|---|
| **`AUD10-M1G-P1-01`** | Removed shared-root `os.rmdir(job_stage_dir.parent)` from `_ordered_cleanup_committed_stage_dir` (`L1427`); parent `run_r10_sealed_evaluation` creates `.job_publication_staging` via `_durable_mkdir` before `ProcessPoolExecutor` (`L6956`) and retires it only after publisher quiescence via `_finalize_archive_cleanliness_before_scoring` (`L7005`, plus idempotent quiescent guards in `_lock_one_shot_claim_for_scoring` `L4745` & `_complete_one_shot_execution_claim` `L4802`, and empty-root check in `_adopt_unrecorded_prior_checkpoints` `L4113`). Verified live via real 2-process concurrent ordinary + prefix scheduling in `-k "astra_m1h"` (**`1/1` PASS**, `39.93s`) and full suite (**`87/88` PASS**, `379.21s`). | **CLOSED** |
| **`AUD10-M1E-P1-01`** | Replaced unverified `shutil.rmtree` in BOTH `_reconstruct_commitment_from_unrecorded_job` (`L2202-2290`) and `_adopt_unrecorded_prior_checkpoints` (`ck in ext_ledger`, `L3826-3955`) + worker ledgered/complete paths (`L2694-2830`) with read-only `_validate_remnant_stage_dir` + `_cleanup_verified_remnant_stage_dir` authenticating claim/job/commitment/provenance identity, every staged payload SHA-256, and every field of any surviving `publication_bundle.json` (`_expected_publication_bundle_fields`) BEFORE creating/deleting any file (preserving conflicting evidence untouched on refusal). Verified all `8/8` negative remnant constructions (4 ordinary + 4 prefix, incl. externally reloaded ledger) + clean matching controls through BOTH `verify_sealed_run` modes. | **CLOSED** |
| **`AUD10-M1G-P2-01`** | Verified all `5/5` atomic/durable writers match `_INSTALL_TMP_FILENAME_RE` (`^\..+\.tmp\.(\d+)\.(\d+)(?:\.npz)?$`) and unlink own temp on `BaseException`; parent-owned quiescent `_cleanup_abandoned_install_temp_files` runs during recovery (`L4129`, `L4683`); `_verify_archive_cleanliness` (`L488-600`, invoked by `_verify_sealed_run_impl` `L5351`) + `predictions/`/`jobs/`/`commitments/`/`batch_indep_predictions/` bijections reject BOTH empty `.job_publication_staging` AND abandoned hidden temp files / symlinks while preserving `operational_errors/*.error.json` cleanly distinct. | **CLOSED** |
| **`AUD10-M1G-P2-02`** | Verified `_worker_run_sealed_estimator_job` (`L3102-3121`) reports explicit `operational_error_persisted: bool`, sets `operational_error_path: str | None` to `None` when persistence fails, and populates `operational_error_persist_error` while retaining the original primary exception & committed publication recovery. Verified live on both ordinary and prefix secondary `OSError` injections in `-k "astra_m1h"`. | **CLOSED** |
| **Doc Alignment** | Verified `docs/swarm/round10/honesty_r10.md:227` explicitly reconciles the historical cleanup-order note with payload-first, marker-last code (`honesty_guard_log.md:1715`). | **CLOSED** |

---

## 13. M1i Re-Audit (`r10-freeze @ cfac77ba07f448c20e0cbccc9dbda497cc525c10`, 2026-12-28)

- **Audited M1i Freeze Candidate Commit (`M1I_PINNED_SHA`):** `cfac77ba07f448c20e0cbccc9dbda497cc525c10` (strict descendant of `72543cea` / `414c2ad0` / `bc77a5a9` / `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 1697b1c27aa07bfea9fa8daa2efb4959f0c56042ee80d8f9709ccd6c013f371b`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP, Protocol, Adjudicator Immutability & Sealed Lock:** `git diff 5a8fd576..cfac77ba -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse cfac77ba:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs M1h `72543cea` across ALL `8/8` unchanged core files (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `10/10` retired sealed suites locked (`7f0c7e5f...`); `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1i Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1h Findings (`astra_audit_01h_m1.md`):** **ALL `2/2` P1s CLOSED** (`AUD10-M1G-P1-01` cross-attempt inode-verified `LOCK_SH`/`LOCK_EX` publisher quiescence + Linux `PR_SET_PDEATHSIG(SIGKILL)` + real `spawn` parent-death ordinary & prefix regressions; `AUD10-M1E-P1-01` `0` `shutil.rmtree` / `import shutil` removed, unified strict `publication_bundle.json` schema/field validation on `_authenticate_and_complete_staged_bundle`, and post-install byte verification immediately prior to every unlink) and **`1/1` Pre-M3 P2 CLOSED** (`AUD10-M1G-P2-01` visible `*.tmp*` & leftover `.publisher_quiescence.lock` rejection, unconditional offline `commitments/` bijection, quiescent abandoned-temp cleanup in pre-scoring finalizer, and receipt docstring alignment to `one_shot_execution_claim.json`).
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1i Re-Audit #1i alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 13.1 Programmatically Verified M1i 64-Hex SHA-256 Registry (`r10-freeze @ cfac77ba`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to M1h `72543cea`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to M1h `72543cea`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to M1h `72543cea` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to M1h `72543cea`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Bit-identical to M1h `72543cea`; `PENDING_M3_FREEZE_COMMIT` active (`0` bytes diff) |
| `scripts/swarm/run_r10_sealed_eval.py` | `a08aa2959a9c4b3227f5de4e03ffe9399f853ab77e169f41f768eeda59e67880` | Updated for `AUD10-M1G-P1-01`, `AUD10-M1E-P1-01`, `AUD10-M1G-P2-01`; **`0` `rmtree`**, **`0` `shutil`**, **`0` stale claim docstrings**; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Bit-identical to M1h `72543cea` (`0` bytes diff) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | Bit-identical to M1h `72543cea` (`39/39` PASS) |
| `tests/test_r10_sealed_runner.py` | `229546bad5fd269cc614d04e492c13fb04e2d78cd6b4a2fa000fc5450e6352b9` | Isolated `-k "astra_m1i"`: **`1/1` PASS** (`141.19s`); full runner + adjudicator: **`88/89` PASS** (`580.88s`) via sandbox venv `/tmp/r10_auditor_venv` (sole failure = `test_repo_wide_cleanliness_catches_root_untracked`, `ModuleNotFoundError: No module named 'econml'` sandbox-only env qualification) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c–M1h; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c–M1h; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`cfac77ba\|clean\|none`) | `1697b1c27aa07bfea9fa8daa2efb4959f0c56042ee80d8f9709ccd6c013f371b` | Clean spotless freeze worktree verified |

### 13.2 Complete M1i Closure Matrix, Exhaustive Deletion Audit & Independent Hostile Probes (`3/3` Astra #1h Findings)

Exhaustive programmatic scan of ALL **`14/14`** filesystem deletion calls in `scripts/swarm/run_r10_sealed_eval.py`:
- **`shutil.rmtree`:** **`0` hits** (`import shutil` completely removed!).
- **`os.unlink` (`10` sites):** `5` own-temp exception cleanups (`L341`, `L391`, `L447`, `L1463`, `L7640`), `1` lock-held `.publisher_quiescence.lock` removal at quiescent exit (`L587`), `1` parent-owned quiescent `_cleanup_abandoned_install_temp_files` (`L634`), `2` post-install byte-verified ordered cleanup steps (`L1718` payloads first, `L1734` `publication_bundle.json` last), and `1` bounded uncommitted staging cleanup (`L1842`, strictly recognized Phase-1 regular files only).
- **`os.rmdir` (`4` sites):** `1` worker per-job empty `job_stage_dir` (`L1736`), `1` bounded uncommitted empty `job_stage_dir` (`L1844`), and `2` parent-owned quiescent empty `staging_root` retirements (`L816`, `L4681`).

Independent live hostile probe suite (`14/14` PASS against `/data1/ken/pcori_dev/r10-freeze @ cfac77ba`) verified:
- Clean archive with `one_shot_execution_claim.json` + `operational_errors/*.error.json` passes; visible `stray.tmp`, `run_meta.json.tmp.1.2`, `.publisher_quiescence.lock`, and `*.tmp*` inside `predictions/`, `commitments/`, `operational_errors/` ALL raise `ValueError` (`7/7` PASS).
- `_cleanup_uncommitted_stage_dir` refuses & preserves foreign file, nested subdirectory, symlink, AND `publication_bundle.json` while keeping sibling files intact, and cleanly removes recognized Phase-1 files (`5/5` PASS).
- Separate child process holding `_publisher_shared_guard` (`LOCK_SH`) causes parent `_publisher_quiescence_exclusive_guard` (`LOCK_EX | LOCK_NB`) to fail closed immediately with `SealedExecutionError`; after child release, parent acquires `LOCK_EX` and cleanly unlinks `.publisher_quiescence.lock` (`2/2` PASS).

| Finding ID | Independent M1i Verification (`cfac77ba`) | Status |
|---|---|---|
| **`AUD10-M1G-P1-01`** | Verified inode-verified `_publisher_shared_guard` (`LOCK_SH | LOCK_NB` on `.publisher_quiescence.lock`) wrapping both `_worker_run_sealed_estimator_job` and `publish_sealed_job_artifacts`, Linux `PR_SET_PDEATHSIG(SIGKILL)` via `ProcessPoolExecutor(initializer=_init_sealed_worker_pdeathsig)` + worker `parent_pid`, and re-entrant `_publisher_quiescence_exclusive_guard` (`LOCK_EX | LOCK_NB` -> `SealedExecutionError`) guarding `_acquire_one_shot_execution_claim(resume=True)`, `_adopt_unrecorded_prior_checkpoints`, `_cleanup_abandoned_install_temp_files`, pre-pool staging creation, and `_finalize_archive_cleanliness_before_scoring` (unlinking `.publisher_quiescence.lock` while holding `LOCK_EX`). Independently live-probed (`2/2` PASS) + real `spawn` parent-death (`os._exit(137)`) ordinary & prefix regressions in `-k "astra_m1i"` (**`1/1` PASS**, `141.19s`). | **CLOSED** |
| **`AUD10-M1E-P1-01`** | Confirmed `0` `rmtree` / `0` `shutil` in `S`: all 4 uncommitted pre-pub cleanup sites route through read-only bounded `_cleanup_uncommitted_stage_dir` (refusing & preserving foreign files/subdirs/symlinks/`publication_bundle.json`; `5/5` independent hostile probes + `8/8` pytest PASS); `_authenticate_and_complete_staged_bundle` unified onto `_validate_remnant_stage_dir` / `_validate_publication_bundle_doc` enforcing exact key set, `manifest_sha256`, `study_id`, `runtime_sec`, provenance, claim, and hashes BEFORE install/cleanup (`16/16 + 4/4` PASS); `_install_committed_publication_bundle` & `_ordered_cleanup_committed_stage_dir` verify payload & marker SHA-256 bytes immediately prior to every unlink (`4/4` post-install mutation refusals PASS). | **CLOSED** |
| **`AUD10-M1G-P2-01`** | Verified `_verify_archive_cleanliness` (`_is_temp_like_filename`) rejects visible & hidden `*.tmp*` and leftover `.publisher_quiescence.lock` across root & all subdirs (`7/7` independent hostile probes PASS); `_verify_sealed_run_impl` enforces exact 1-to-1 `commitments/` directory & file bijection unconditionally across BOTH registry-backed and pinned offline verification (`4/4` PASS); `_finalize_archive_cleanliness_before_scoring` invokes `_cleanup_abandoned_install_temp_files` under verified `LOCK_EX` quiescence; `0` stale `.r10_sealed_one_shot_claim.json` docstrings remain (`one_shot_execution_claim.json` aligned throughout). | **CLOSED** |

---

## 14. M1j Re-Audit (`r10-freeze @ e5eec10f39ea879b7d00692399d3e1c5ae4b2546`, 2026-12-28)

- **Audited M1j Freeze Candidate Commit (`M1J_PINNED_SHA`):** `e5eec10f39ea879b7d00692399d3e1c5ae4b2546` (strict descendant of `cfac77ba` / `72543cea` / `414c2ad0` / `bc77a5a9` / `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 3dd930c53bdf4fd29288c5960830160759f808fa0317c3bbe146ea86d571c9ac`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP, Protocol, Adjudicator Immutability & Sealed Lock:** `git diff 5a8fd576..e5eec10f -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse e5eec10f:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs M1i `cfac77ba` across ALL `8/8` unchanged core files (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `10/10` retired sealed suites locked (`7f0c7e5f...`); **`0` `rmtree` & `0` `shutil`** in `S`; `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1j Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **External Astra Audit #1i Findings (`astra_audit_01i_m1.md`):** SOLE remaining M1 P1 **`AUD10-M1E-P1-01`** (**CLOSED**: permissive wildcard study-name fallback removed from `_cleanup_uncommitted_stage_dir`; strict two-pass study-ID + cryptographic `study_input_digest` + cross-role authentication wired across ALL `4/4` callers!) and SOLE remaining Pre-M3 P2 **`AUD10-M1G-P2-01`** (**CLOSED**: `_is_temp_like_filename` broadened to `".tmp" in name.lower()` catching `.tmp123`/`.tmp~`/`.TMP9`, plus `_strict_json_equal` type-preserving offline commitment comparison + strict boolean `abstained` check!).
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` & External Astra M1j Re-Audit #1j alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 14.1 Programmatically Verified M1j 64-Hex SHA-256 Registry (`r10-freeze @ e5eec10f`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to M1i `cfac77ba`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to M1i `cfac77ba`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to M1i `cfac77ba` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to M1i `cfac77ba`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Bit-identical to M1i `cfac77ba`; `PENDING_M3_FREEZE_COMMIT` active (`0` bytes diff) |
| `scripts/swarm/run_r10_sealed_eval.py` | `c04af4f54df8a037685c12e570567621eb00c34854aeaeed44d52ece5c52b74a` | Updated for `AUD10-M1E-P1-01` & `AUD10-M1G-P2-01`; **`0` `rmtree`**, **`0` `shutil`**; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Bit-identical to M1i `cfac77ba` (`0` bytes diff) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | Bit-identical to M1i `cfac77ba` (`39/39` PASS) |
| `tests/test_r10_sealed_runner.py` | `efc6f5d44f08ff1eee82019f4bd920f98384b9a8bbcb5c484d4655ff5436c0e2` | Full unmodified sandbox pytest (`test_r10_sealed_runner.py` + `test_r10_adjudicator.py`): **`88/90` PASS** (`548.35s`) via `/tmp/r10_auditor_venv` (BOTH failures strictly `ModuleNotFoundError: No module named 'econml'` at `oci/swarm_pipeline/unified_v3.py:31`: `test_repo_wide_cleanliness_catches_root_untracked` + `test_astra_m1j` `L6926` `worker_resume` calling `_compute_estimator_config_sha256(_StubEstM1j(), ...)`); isolated `test_astra_m1j` with read-only sandbox `_StubEstM1j` config shim (`0` edits to `r10-freeze`): **`1/1` PASS** (`60.48s`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c–M1i; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c–M1i; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`e5eec10f\|clean\|none`) | `3dd930c53bdf4fd29288c5960830160759f808fa0317c3bbe146ea86d571c9ac` | Clean spotless freeze worktree verified |

### 14.2 Complete M1j Closure Matrix & Independent Hostile Probes (`2/2` Astra #1i Findings)

| Finding ID | Independent M1j Verification (`e5eec10f`) | Status |
|---|---|---|
| **`AUD10-M1E-P1-01`** | Line-by-line inspection of `_verify_uncommitted_npz_entry`, `_cleanup_uncommitted_stage_dir`, and ALL `4/4` callers (`publish_sealed_job_artifacts`, `_worker_run_sealed_estimator_job_locked` standalone resume, `_worker_run_sealed_estimator_job_locked` pre-pub exception handler, `_adopt_unrecorded_prior_checkpoints` + `_resolve_sealed_study_identity` in `run_r10_sealed_evaluation`): permissive wildcard study-name fallback completely eliminated; exact `study_id`, `prefix_study_id`, `allow_prefix`, `expected_study_digest`, and `expected_prefix_study_digest` propagated at all 4 callers (with cryptographic `study_input_digest` + cross-role invariant enforcement even for direct digest-only callers). Independent hostile probes confirm wrong-study `.npz`, wrong-study `.tmp.*.npz`, and disallowed prefix `.npz` are refused & preserved (`3/3` PASS); full `test_astra_m1j` Part A (genuine `os._exit(137)` Phase-1 crashes + wrong-study alone & alongside legitimate files across all 4 callers, ordinary + prefix, repeat refusal twice + exact byte/inode preservation) PASSES (`60.48s`). | **CLOSED** |
| **`AUD10-M1G-P2-01`** | Verified `_is_temp_like_filename` (`".tmp" in name.lower()`) rejects `.tmp123`, `.tmp~`, `.TMP9` across archive root & subdirs (`7/7` independent probes PASS) and `_strict_json_equal` rejects `0 == False`, `1 == True`, `1 == 1.0` recursively (`4/4` independent probes PASS) alongside unconditional offline `commitments/` bijection & explicit `type(comm.get("abstained")) is bool` in `_verify_sealed_run_impl`; full `test_astra_m1j` Part B (root/subdir `*.tmp*` + offline `abstained: false -> 0` without registry in BOTH verifier modes) PASSES. | **CLOSED** |

---

## 15. M1k Re-Audit (`r10-freeze @ 52a7472cb90bbc43e678b6459d8f6f8b6cbf9526`, 2026-12-28)

- **Audited M1k Freeze Candidate Commit (`M1K_PINNED_SHA`):** `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` (strict descendant of `e5eec10f` / `cfac77ba` / `72543cea` / `414c2ad0` / `bc77a5a9` / `c1443960` / `4644f765` / `f145e5bb` / `9c331f9a`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 12fde7676959da1dbfec130ab8490351d18412c20ae3f51e4e47543754e3542d`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP, Protocol, Adjudicator Immutability & Sealed Lock:** `git diff 5a8fd576..52a7472c -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse 52a7472c:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs M1j `e5eec10f` across ALL `8/8` unchanged core files (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `10/10` retired sealed suites locked (`7f0c7e5f...`); **`0` `rmtree`, `0` `shutil`, `0` `full_digest_re`, `0` `pref_digest_re`** in `S`; `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1k Re-Audit Verdict:** **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2** (with `0/0/0` Pre-M3 already confirmed by Astra #1j!)
  - **SOLE Remaining Finding from External Astra Audit #1j (`astra_audit_01j_m1.md`):** **`AUD10-M1E-P1-01`** (**CLOSED COMPLETELY** — zero wildcard study-name fallbacks, strict JSON & JSON-temp authentication via `_verify_uncommitted_json_entry` rejecting non-finite constants & duplicate keys, strict ZIP-header/stream NPZ-temp verification via `_verify_uncommitted_npz_entry`, and cross-entry cryptographic consistency across ALL `4/4` callers!).
  - **Unlock Scope:** Cleared for **`[APPROVED: R10_M1_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** upon concurrence from `honesty-r10` (`#1376`) & External Astra M1k Re-Audit #1k alongside `theorist-r10` (`#1336`). **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 15.1 Programmatically Verified M1k 64-Hex SHA-256 Registry (`r10-freeze @ 52a7472c`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to M1j `e5eec10f`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to M1j `e5eec10f`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to M1j `e5eec10f` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to M1j `e5eec10f`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Bit-identical to M1j `e5eec10f`; `PENDING_M3_FREEZE_COMMIT` active (`0` bytes diff) |
| `scripts/swarm/run_r10_sealed_eval.py` | `d04c27b3a38bb09cb88b10f729285e1f6b0c9c0681e3bb3eae7c862cd2059faf` | Updated for `AUD10-M1E-P1-01`; **`0` `rmtree`, `0` `shutil`, `0` `full_digest_re`, `0` `pref_digest_re`**; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Bit-identical to M1j `e5eec10f` (`0` bytes diff) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | Bit-identical to M1j `e5eec10f` (`39/39` PASS) |
| `tests/test_r10_sealed_runner.py` | `de563d4b2fc22b0ea7b3b5b62a59fa2f7980e36d408b67506a70127f055c7ba4` | Isolated `-k "astra_m1k"`: **`1/1` PASS** (`235.87s`) unmodified in sandbox; full unmodified sandbox suite (`test_r10_sealed_runner.py` + `test_r10_adjudicator.py`): **`89/91` PASS** (`790.50s`) via `/tmp/r10_auditor_venv` (BOTH failures strictly `ModuleNotFoundError: No module named 'econml'` at `oci/swarm_pipeline/unified_v3.py:31`: `test_repo_wide_cleanliness_catches_root_untracked` + `test_astra_m1j` `L6965`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c–M1j; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c–M1j; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`52a7472c\|clean\|none`) | `12fde7676959da1dbfec130ab8490351d18412c20ae3f51e4e47543754e3542d` | Clean spotless freeze worktree verified |

### 15.2 Closure of Sole Remaining Finding (`AUD10-M1E-P1-01`) & `18/18` Independent Hostile Probes

- **Line-by-Line Source Verification (`S`):**
  1. `full_digest_re` & `pref_digest_re` completely eliminated (`0` hits); `_cleanup_uncommitted_stage_dir` immediately raises `RuntimeError` read-only whenever any of `study_id`, `expected_study_digest`, explicit `bool` `allow_prefix`, or (when `allow_prefix=True`) `prefix_study_id` / `expected_prefix_study_digest` is absent.
  2. `_verify_uncommitted_json_entry` parses every `job.json`, `commitment.json`, `.job.json.tmp.*`, `.commitment.json.tmp.*`, and `.publication_bundle.json.tmp.*` via strict `json.loads(..., parse_constant=_reject_nonfinite_json_constant, object_pairs_hook=_reject_duplicate_json_keys)` authenticating exact `suite`, `variant`, `law_id`, `draw_idx`, `control_kind`, `seed`, `study_id`, `study_input_digest`, `claim_id`, `claim_nonce` (against `valid_run_nonces`), provenance, and role-specific metadata (`prediction_artifact`, `capture_shift_batch_indep`, exact bundle key-set & `staged_utc`). Only genuinely truncated own-production partial writes (`b""` or `{...` raising `JSONDecodeError`/`UnicodeDecodeError` for `.tmp.*` JSON; `b""` or `PK\x03\x04` unfinalized ZIP prefix or truncated ZIP stream for exact-study `.tmp.*.npz`) return `None`.
  3. Cross-entry cryptographic invariants (`full_meta_sigs`, `pref_meta_sigs`, `seen_full_pred_digests`, `seen_claim_pairs`, `seen_json_full_npz_shas`, `seen_json_pref_npz_shas`, `seen_bundle_job_shas`, `seen_bundle_commit_shas`) verified read-only BEFORE any `os.unlink`, with `expected_claim_id`, `valid_run_nonces`, and `expected_provenance` wired across all `4/4` callers.
- **Independent Hostile Probe Suite (`18/18` PASS against `/data1/ken/pcori_dev/r10-freeze @ 52a7472c`):**
  - `5/5` missing independent identity parameters (`study_id`, `expected_study_digest`, `allow_prefix`, `prefix_study_id`, `expected_prefix_study_digest`) -> refused & preserved.
  - `9/9` hostile/wrong-study temporaries (wrong-study `.job`/`.commitment`/`.publication_bundle` JSON temps, non-dict `[1,2,3]`, empty `{}`, duplicate-key JSON, `NaN` JSON, plain text, non-ZIP garbage `.tmp.*.npz`) -> refused & preserved byte-for-byte.
  - `4/4` genuine truncated own-production temporaries (empty JSON tmp, partial `{\n  "suite": ...` JSON tmp, empty NPZ tmp, `PK\x03\x04` ZIP-header NPZ tmp) -> cleanly removed.
- **M1k Pytest Regression:** Isolated `test_astra_m1k_strict_json_temp_auth_and_zero_wildcard_fallback` **`1/1` PASS** (`235.87s`) unmodified in sandbox; full combined suite **`89/91` PASS** (`790.50s`) with both failures strictly the documented sandbox-only `econml` qualification.

### 15.3 Scoped M1 Benchmark & Dev-Harness Lock Concurrence (`M1_DEV_LOCK_SHA = 52a7472c`, `#1379`)

- **Audit Concurrence:** **`[APPROVED: R10_M1_DEV_LOCK]`** & **`[APPROVED: R10_DEV_UNLOCK]`** at `M1_DEV_LOCK_SHA = 52a7472cb90bbc43e678b6459d8f6f8b6cbf9526` (upon `honesty-r10` concurrence), while keeping **`[VETO/HOLD: R10_SEALED_UNSEAL]` (`adv_r10_sealed_runs: 0`)** AND **`[HOLD: R10_SEALED_RUNNER_PRE_M3]`** strictly active until `AUD10-M1E-P1-01` in `scripts/swarm/run_r10_sealed_eval.py` (`S`) is closed to `0/0/0` by External Astra prior to M3 Freeze.
- **Technical Basis Verified Programmatically:**
  1. **Unanimous `0/0/0` M2 Scientific & Harness Certification:** All `9/9` scientific, firewall, protocol, manifest, and M2 development-sweep artifacts (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`, `oci/`) stand at `0` P0, `0` P1, `0` P2 across `theorist-r10` (`#1336`), `auditor-r10` (`#1377`), `honesty-r10` (`#1376`), and `5` consecutive External Astra audits (`#1g..#1k`, `0` bytes diff across `414c2ad0..52a7472c`).
  2. **Zero Runtime Coupling Between `R` and `S`:** Verified programmatically `0` imports or references to `run_r10_sealed_eval.py` (`S`) anywhere in `scripts/swarm/run_r10_dev_sweep.py` (`R`); `_authenticate_baseline_execution_identity` (`R:406-442`) natively authenticates paired `v35_base` and `round9_unified` baselines at `52a7472c` via `52a7472c:oci == 5a8fd576:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`.
  3. **Zero Custody Risk:** `adv_r10_sealed` remains hard-blocked by `PENDING_M3_FREEZE_COMMIT` + `--confirm-sealed-unseal` + `10/10` retired locks (`7f0c7e5f...`) + `.r10_sealed_one_shot_claims/` absent; M1l (`S` + `K` ONLY) proceeds in parallel to close all `5/5` Astra #1k shared-validator parity items (`AUD10-M1E-P1-01`) well before M3 Freeze.
- **Binding M2 Guardrails:** Zero edits to locked `D`/`A`/`P`/`M`/`L`/`R`/`T` during M2; paired baselines MUST execute cleanly at `M1_DEV_LOCK_SHA = 52a7472c`; Gate 2 Mid-Dev Audit (`internal_audit_02_middev.md`) and M1l/Pre-Freeze Tri-Audit of `S` remain mandatory before M3 Freeze Lock.

---

## 16. M1l Re-Audit (`r10-freeze @ 8ff35cec17ce1db5158340f1b987e7f1cbc2dc8a`, 2026-12-28)

- **Audited M1l Freeze Candidate Commit (`M1L_PINNED_SHA`):** `8ff35cec17ce1db5158340f1b987e7f1cbc2dc8a` (strict descendant of `M1_DEV_LOCK_SHA = 52a7472cb90bbc43e678b6459d8f6f8b6cbf9526`, anchored on `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b`)
- **Worktree Provenance (`r10-freeze`):** `git_dirty = False`, `worktree_content_sha256 = 31eb13616b33472c0510144c0c185cc6ea1fd9b44d6250465383bbdcd35b0831`, `git status --porcelain --ignored` = `0` bytes pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`)
- **`oci/`, DGP, Protocol, Adjudicator Immutability & Sealed Lock:** `git diff 5a8fd576..8ff35cec -- oci` = `0` bytes (`git rev-parse 5a8fd576:oci == git rev-parse 8ff35cec:oci == 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`); `0` bytes diff vs `52a7472c` across ALL `8/8` unchanged core files (`D`, `A`, `P`, `M`, `L`, `R`, `T`, `J`); `31/31` `oci/swarm_pipeline/*.py` AST `0` violations; `10/10` retired sealed suites locked (`7f0c7e5f...`); **`0` `rmtree`, `0` `shutil`, `0` `full_digest_re`, `0` `pref_digest_re`, `0` `valid_run_nonces=None`** in `S`; `.r10_sealed_one_shot_claims/` absent; **`adv_r10_sealed_runs: 0`**, **`0` estimator fits**, **`0` sealed disclosures**
- **M1l Re-Audit Verdict:** **`[APPROVED: R10_SEALED_RUNNER_PRE_M3]`** & **`[APPROVED: R10_M1_INTERNAL_AUDIT]`** — **`0` P0, `0` P1, `0` P2**
  - **ALL `5/5` Astra #1k `AUD10-M1E-P1-01` Shared-Validator Parity Gaps CLOSED (`verify_sealed_run` parity):**
    1. Authorized non-empty `valid_run_nonces` enforced across all `4/4` callers (via `_resolve_authorized_nonces_for_direct_publish` in `publish_sealed_job_artifacts`, wired from worker too); `_cleanup_uncommitted_stage_dir` fails closed whenever `expected_claim_id`, `valid_run_nonces`, or `expected_provenance` is absent/empty.
    2. Exact key sets (`_EXACT_COMMITMENT_KEYS`, `_EXACT_PUBLICATION_BUNDLE_KEYS`, `_EXACT_PREDICTION_ARTIFACT_KEYS`), all `6` provenance commitments (`git_head`, `worktree_content_sha256`, `manifest_sha256`, `oci_tree_sha1`, `encoder_weights_sha256`, `encoder_tokenizer_bundle_sha256`, `encoder_tokenizer_json_sha256`), `overrides == {}`, frozen baseline `estimator_config_sha256`, and canonical `dev_adj._verify_record_checkpoint_config_sha256` enforced on staged `job.json`/`.job.json.tmp.*` & commitments.
    3. Recomputed bit-exact `pred_npz.digest` / `extra_sha256` / `bundle_sha256` in `_verify_uncommitted_npz_entry`, `validation.digest_sha256 == pa["prediction_digest"]`, nested prefix `(prediction_digest, extra_sha256, bundle_sha256, n_q/k_prefix)` + `_evaluate_capture_shift_batch_independence` + scalar/array verification against staged NPZ, and `_strict_json_equal` across repeated readable job/commitment/bundle docs.
    4. Exact RFC-8259 streaming truncation classifier (`_scan_json_string_prefix`, `_scan_json_number_prefix`, `_validate_truncated_json_object_prefix`) + `raw_decode` + `_check_partial_top_level_contradictions` rejecting trailing garbage, mid-stream syntax errors, mid-stream invalid UTF-8, and contradicting completed top-level fields even in truncated temps.
    5. Recursive `_assert_all_json_numbers_finite` rejecting `1e500 -> inf` in both complete and truncated JSON temps.
  - **Unlock Scope:** Joins `honesty-r10` (`#1387`) in clearing `[HOLD: R10_SEALED_RUNNER_PRE_M3]` upon External Astra M1l Re-Audit #1l (`0` P0/P1). **`[VETO/HOLD: R10_SEALED_UNSEAL]` (`adv_r10_sealed_runs: 0`) REMAINS STRICTLY ACTIVE** until M3 clean-HEAD freeze and unanimous pre-freeze Tri-Audit sign-off!

### 16.1 Programmatically Verified M1l 64-Hex SHA-256 Registry (`r10-freeze @ 8ff35cec`)

| Artifact / Commitment | Verified 64-Hex SHA-256 | Status |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | Bit-identical to `52a7472c`; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin (`0` bytes diff) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | Bit-identical to `52a7472c`; `31/31` `oci/swarm_pipeline` AST `0` violations |
| `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | Bit-identical to `52a7472c` (`0` bytes diff) |
| `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | Bit-identical to `52a7472c`; all pins synced (`0` sealed leaks) |
| `scripts/swarm/run_r10_dev_sweep.py` | `58f234c713d668a997708959c330b60fd76f31db5f085a23508ab59f5eac224c` | Bit-identical to `52a7472c`; `PENDING_M3_FREEZE_COMMIT` active (`0` bytes diff) |
| `scripts/swarm/run_r10_sealed_eval.py` | `e2fa44fdde9731fb75d25b264ff30ea88019cb06d399b7c781e2e3edf57b1642` | Updated for `5/5` Astra #1k `AUD10-M1E-P1-01` parity closures; **`0` `rmtree`/`shutil`/`full_digest_re`/`pref_digest_re`**; pins `5f430c3e...`, `8d3e77eb...`, `125cdf52...`, `PENDING_M3_FREEZE_COMMIT` |
| `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | Bit-exact unchanged vs `5a8fd576` (`10/10` retired locks intact) |
| `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | Bit-identical to `52a7472c` (`0` bytes diff) |
| `tests/test_r10_adjudicator.py` | `df3b7109d2f6456554437c2be30f536c2b26fb299c7536499e495fe55454c3b9` | Bit-identical to `52a7472c` (`39/39` PASS) |
| `tests/test_r10_sealed_runner.py` | `7a85ba49692da7b871bd5f7af3d3f23d31e4d230456dee14af171f0e0e8c7f48` | Isolated `-k "astra_m1l"`: **`1/1` PASS** (`234.57s`) unmodified in sandbox; full unmodified sandbox suite (`test_r10_sealed_runner.py` + `test_r10_adjudicator.py`): **`90/92` PASS** (`964.30s`) via `/tmp/r10_auditor_venv` (BOTH failures strictly sandbox-only `ModuleNotFoundError: No module named 'econml'` at `oci/swarm_pipeline/unified_v3.py:31`: `test_repo_wide_cleanliness_catches_root_untracked` + `test_astra_m1j` `L6965`) |
| Live `compute_r10_dev_manifest()["manifest_sha256"]` | `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` | Bit-identical to M1c–M1k; matches `dgp_manifest_r10.md` |
| Live `compute_r10_sealed_eval_manifest()["manifest_sha256"]` | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` | Bit-identical to M1c–M1k; matches `dgp_manifest_r10.md` & `run_r10_sealed_eval.py` pin |
| Live `worktree_content_sha256` (`8ff35cec\|clean\|none`) | `31eb13616b33472c0510144c0c185cc6ea1fd9b44d6250465383bbdcd35b0831` | Clean spotless freeze worktree verified |

### 16.2 Independent M1l Hostile Probe Verification (`15/15` PASS against `r10-freeze @ 8ff35cec`)

- `4/4` missing/empty ownership prerequisites (`expected_claim_id=None`, `valid_run_nonces=None`, `valid_run_nonces=set()`, `expected_provenance=None`) -> refused & preserved.
- `8/8` hostile JSON temp payloads (complete wrong-study JSON + trailing garbage, mid-stream syntax error `{bad_key: 1}`, `1e500` overflow in complete AND truncated JSON, truncated wrong-study / wrong-claim / wrong-nonce JSON prefixes, mid-stream invalid UTF-8) -> refused & preserved byte-for-byte.
- `3/3` genuine truncated own-production JSON prefixes (empty `b""`, open-brace partial claim prefix, matching-field partial prefix) -> cleanly removed.










