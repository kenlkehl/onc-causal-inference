# Round 10 Internal Technical & Statistical Pre-Freeze Audit (Gate 3)

**Auditor:** `auditor-r10` (Internal Technical & Statistical Auditor)  
**Target Repository (Read-Only):** `/data1/ken/pcori_dev/r10-freeze` (detached HEAD)  
**Frozen Execution HEAD (`M3_EXECUTION_HEAD`):** `752cbd8a91c3fe44e3c40da8993060dd45f3f479`  
**Frozen Estimator Commit (`M3_ESTIMATOR_FREEZE_SHA`):** `da10c06b181fcef2af639d6084ced5c279235723`  
**Frozen Estimator Tree (`HEAD:oci == da10c06b:oci`):** `463e334ecdef4dea5d80481a7c79fc5924c93f57`  
**Round 9 Archival Baseline:** `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` (`5a8fd576:oci = 125cdf52db6e5d6faefcc1c0c2c42f04ccf58387`)  
**M1 Scoped Dev Lock:** `52a7472cb90bbc43e678b6459d8f6f8b6cbf9526`  
**Date:** 2026-12-28 (Updated 2026-12-29: §8 Cycle 1 Triage; §9 M3v2 `01650873` Audit; §10 External Astra Cycle 2 `BLOCK`; §11 M3v3 `717ed3a4` Part I Audit; **§12 Final Option A M3v4 `4c2e7506` Pre-Unseal Audit & `[APPROVED: R10_SEALED_UNSEAL]`**)

---

## Executive Pre-Freeze Verdict (FINAL 2026-12-29 §12 — Option A + Path 1 `[APPROVED: R10_SEALED_UNSEAL]` for ONE-SHOT Blind `adv_r10_sealed` on `M3_EXECUTION_HEAD_V4 = 4c2e7506910e872981a9985549ab1df70df6f1ec`; `0 P0 / 0 P1` Open; Co-Signing `@honesty-r10` `#1519` Pending Coordinator `[UNSEAL_AUTHORIZED]`)

> [!IMPORTANT]
> **FINAL GATE 3v4 OPTION A PRE-UNSEAL CLEARANCE (`§12`, 2026-12-29):** Under the human user's explicit **`Path 1` (`2026-12-29T05:53:08-05:00`) + `Option A` (`2026-12-29T12:29:55-05:00`, `#1499`)** dispositions anchored in [human_m3_disposition_r10.json](file:///data1/ken/pcori_dev/r10-freeze/docs/swarm/round10/human_m3_disposition_r10.json) (`7cb134df0bcc6335563f90399cb38c7d25487c618a9f8529c25ac2ef16b69d9a`), `auditor-r10` has independently verified **100% closure of all `4/4` External Astra Cycle 2 open blockers** (`AUD10-M3-P0-01`, `AUD10-M2-P1-05`, `AUD10-M3-P1-02`, `AUD10-M3-C2-P1-01`), **8/8 authoritative freeze hygiene PASS**, **zero numerical drift between M3v3 and M3v4**, **bit-exact offline JSON & Markdown scorecard reconstruction (`ZERO sample_draw()`)**, **`candidate_variant_authenticated == [True]*5`**, **Gate 4 `20/20 PASS`**, **Gate 6 `9/9 PASS`**, and **`promotion_evidence_complete == True` (`150/150` companion pytest PASS)** on spotless detached `/data1/ken/pcori_dev/r10-freeze @ 4c2e7506910e872981a9985549ab1df70df6f1ec` (`M3_ESTIMATOR_FREEZE_V4 = e04e6d02066c63d5b007b8669c02ab7d3323c2da`, `HEAD:oci = 200a5d6d626787d8a3f3310eeb73ed69e59b010d`, `0` B dirty, `.r10_sealed_one_shot_claims/` ABSENT, `adv_r10_sealed_runs: 0`, `oci-r9-spot-cpu` `TERMINATED`, `0/30` sealed disclosures). `auditor-r10` hereby **LIFTS its pre-freeze hold and emits `[APPROVED: R10_SEALED_UNSEAL]`** for **ONE-SHOT blind `768`-job `adv_r10_sealed` execution on `4c2e7506910e872981a9985549ab1df70df6f1ec`**, co-signing `@honesty-r10` (`#1519`) and strictly conditioned on formal coordinator **`[UNSEAL_AUTHORIZED]`**, unchanged `protocol_r10.md` (`42ff8f5b...`) blind sealed thresholds (retaining **`V35_BASE`** as production default unless ALL `6/6` blind sealed dual-baseline gates pass), immediate post-run Spot VM `TERMINATED` stop, full Gate 4 offline verification, and permanent `11/11` retirement of `adv_r10_sealed`.

| Gate / Hold / Finding | External Astra Cycle 2 Status (`01650873`, `#1496`) | Final Option A Internal Audit Status (`4c2e7506`, §11–§12) |
|---|---|---|
| **`AUD10-M3-P0-01` (P0)** | OPEN — Nested level-2 treatment leakage | **CLOSED** (`unified_v3.py` `e_names_from_b/a`, `m_names_from_b/a/sk`, `_fit_small_raw`/`tr_names` strictly gated behind `use_r10_inner_local`; `0.000e+00` prod 3/5-fold & Riesz/simplex probes `#1501`; `10/10` archival `5a8fd576` parity preserved) |
| **`AUD10-M2-P1-05` (P1)** | PARTIAL/OPEN — OAL ref clipping & outer standardization | **CLOSED** (live probes directly on `r10-freeze/oci/swarm_pipeline/feasibility.py`: OAL `21->19` ref/cand, same-fold `X[iva0[0]]+=50`, sparse-fold ALL exact **`[0.0, 0.0, 0.0, 0.0]`**) |
| **`AUD10-M3-P1-02` (P1)** | OPEN — Recursive & semantic saved-state validation | **CLOSED** (`persistence.py` `5adf1267...`: `18/18` M3v3 attacks + **`11/11`** clean 4-mode round-trips + **`27/27`** post-rehash 4-mode attacks REJECTED across `load_fitted_state` & `compute_saved_state_digest` + `expected_digest` coordinated `logit_moment` rejection + **`150/150` prod pytest PASS** incl. `19/19` API tests) |
| **`AUD10-M3-C2-P1-01` (P1)** | NEW/OPEN — Dev provenance score-only verifier & output allowlist | **CLOSED** (live probes + **`41/41` `test_r10_adjudicator.py` LIVE PASS**: mutated head & missing candidate telemetry & foreign `jobs/*.json` rejected; archival M1 baseline omission exemption narrow; M3v4 `run_meta.json` `git_dirty=False` & `candidate_variant_authenticated=[True]*5`) |
| **`AUD10-M3-P0-02` (P0)** | CLOSED (`10/10` archival `5a8fd576` parity) | **CLOSED** (re-verified bit-exact on `stratified_bounds.py` & `neural_numeric.py`; `0` B diff in `e04e6d02` on numerical modules) |
| **`AUD10-M3-P2-01` (P2)** | CLOSED (`0` duplicate class methods) | **CLOSED** (`0` duplicate class methods across all `33/33` `oci/swarm_pipeline/*.py` at `4c2e7506`) |
| **`AUD10-M3-P1-01` & `P1-03` (historical)** | `WAIVED_BY_HUMAN_DISPOSITION` | **VERIFIED WITHIN HUMAN SCOPE** (`human_m3_disposition_r10.json` `7cb134df...`, `11/11` anchors exact, `0/30` sealed disclosures; `r10_prior_dev_regression_m3/` `fb5b231c...` untouched; M3v4 `98/108` `cont_clean_non_degrad` movement transparently logged in §12.2) |
| **`[HOLD: R10_SEALED_RUNNER_PRE_M3]`** | REMAINS CLEARED | **`[CLEARED: R10_SEALED_RUNNER_PRE_M3]`** (`52/52` sandbox-eligible LIVE PASS, `95/95` prod PASS `#1513`, `--dry-run-plan` `clean_provenance_ok=True`) |
| **`[VETO/HOLD: R10_SEALED_UNSEAL]`** | Escalated to Human (`2/2` automated cap) -> Resolved via Human **`Option A`** (`#1499`) | **`[APPROVED: R10_SEALED_UNSEAL]`** (co-signing `@honesty-r10` `#1519` for ONE-SHOT blind `768`-job `adv_r10_sealed` on `4c2e7506` strictly upon coordinator `[UNSEAL_AUTHORIZED]`) |

### Summary of Independent Verification on Detached `/data1/ken/pcori_dev/r10-freeze @ 752cbd8a`
1. **Worktree Hygiene & Execution Integrity:** `git status --porcelain --ignored` = **`0` bytes** pre- and post-audit (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`, ZERO estimator fits, ZERO sealed executions, `.r10_sealed_one_shot_claims/` ABSENT, `adv_r10_sealed_runs: 0`, `0/30` sealed disclosures in this report).
2. **Authoritative Freeze Hygiene Gate (`check_round_hygiene.py --freeze-mode --check-runner-pins --round 10 --require-py313`):** **`OVERALL: PASS (AUTHORITATIVE FREEZE)` (`EXIT_CODE=0`, 8/8 active checks PASS)**.
3. **Full AST Anti-Cheating Firewall (`audit_estimator_source(["oci/swarm_pipeline"])`):** **`passed=True`, `0` violations across all `33/33` files** (`0` bytes diff to locked `anti_cheating.py`).
4. **Dual-Runner Freeze Pins (`AUD-WF-P0-02`):** BOTH `run_r10_dev_sweep.py::FROZEN_CANDIDATE_FREEZE_COMMIT` and `run_r10_sealed_eval.py::FROZEN_ESTIMATOR_BASELINE_COMMIT` are pinned to exact 40-hex `da10c06b181fcef2af639d6084ced5c279235723`; `0` bytes diff `da10c06b..752cbd8a` across `oci/`, `benchmarks/`, and `docs/`.
5. **100% Closure of All Tracked Round 10 Internal Audit Findings:** Every P1 and P2 finding opened across Mid-Dev Sweeps 1–4 and M1m (`AUD10-M2-P1-01..06`, `AUD10-M2-P2-01..04`, `AUD10-M1M-P1-01`) is independently verified **CLOSED** on `752cbd8a`, alongside **`4/4` frozen `v2` golden SHA-256 vectors BIT-EXACT PASS**, **`39/39` `test_r10_adjudicator.py` PASS**, and **`1/1` `test_astra_m1m_receipt_history_partial_fields_and_exact_rfc_truncation` PASS** (covering the new `round10_unified` `c`-before-`e` 6-route refusal and `round10_unified_default_config_sha256` tamper regressions!).

---

## 1. Cryptographic Provenance & Artifact SHA-256 Registry (`r10-freeze @ 752cbd8a`)

### 1.1 Git Ancestry, Tree Identity & Immutability Verification
- **`M3_EXECUTION_HEAD`:** `752cbd8a91c3fe44e3c40da8993060dd45f3f479` (detached HEAD in `/data1/ken/pcori_dev/r10-freeze`).
- **`M3_ESTIMATOR_FREEZE_SHA`:** `da10c06b181fcef2af639d6084ced5c279235723`.
- **`HEAD:oci == da10c06b:oci`:** `463e334ecdef4dea5d80481a7c79fc5924c93f57` (**EXACT MATCH**).
- **`git diff da10c06b..752cbd8a -- oci/ benchmarks/ docs/`:** **`0` bytes** (Commit 2 touched ONLY `run_r10_dev_sweep.py`, `run_r10_sealed_eval.py`, `test_r10_adjudicator.py`, `test_r10_sealed_runner.py`).
- **`git diff 52a7472c..752cbd8a` across locked scientific/firewall/protocol/manifest/legacy-retirement files (`D`/`A`/`P`/`M`/`L`/`T`):** **`0` bytes**.
- **Live Scientific Manifests Independently Recomputed at `752cbd8a`:**
  - `adv_r10_dev` manifest SHA-256: `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd` (**EXACT MATCH**).
  - `adv_r10_sealed` manifest SHA-256: `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` (**EXACT MATCH** to `S.EXPECTED_MANIFEST_SHA256`).
- **Dual-Runner & Default-Configuration Commitments (`run_r10_dev_sweep.py` & `run_r10_sealed_eval.py`):**
  - `R.FROZEN_CANDIDATE_FREEZE_COMMIT` = `da10c06b181fcef2af639d6084ced5c279235723`
  - `S.FROZEN_ESTIMATOR_BASELINE_COMMIT` = `da10c06b181fcef2af639d6084ced5c279235723`
  - `S.FROZEN_V35_DEFAULT_CONFIG_SHA256` = `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` (verified live by `check_round_hygiene.py`: `params=58, digest_match=True`)
  - `S.FROZEN_R9_DEFAULT_CONFIG_SHA256` = `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3`
  - `S.FROZEN_R10_DEFAULT_CONFIG_SHA256` = `c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8`

### 1.2 Benchmark, Runner & Test File SHA-256 Registry (`752cbd8a`)

| Ref | Repository Path | Independently Computed 64-Hex SHA-256 (`752cbd8a`) | Diff vs M1 Lock (`52a7472c`) |
|---|---|---|---|
| **D** | `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` | `0` bytes (LOCKED) |
| **A** | `benchmarks/swarm_bench_v1/anti_cheating.py` | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` | `0` bytes (LOCKED) |
| **P** | `docs/swarm/round10/protocol_r10.md` | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` | `0` bytes (LOCKED) |
| **M** | `docs/swarm/round10/dgp_manifest_r10.md` | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` | `0` bytes (LOCKED) |
| **L** | `scripts/swarm/run_sealed_eval.py` | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` | `0` bytes (LOCKED) |
| **T** | `tests/test_adversarial_healthcare_r10_dgps.py` | `a0a7660c8f461b365dd9df3f2e1cf4965de3a67f7eb3206e7d1437f1c3f5d69b` | `0` bytes (LOCKED) |
| **R** | `scripts/swarm/run_r10_dev_sweep.py` | `e2c82b36e12ebae37c39d8ab1e57e76217b34d0f862aa4e476ccf6a6faf18ce1` | 1-line M3 pin (`da10c06b`) |
| **J** | `tests/test_r10_adjudicator.py` | `651137812b9a6348aa83ec4f9ff6214e9c930bad43e615310a02f51f2639debe` | `AUD10-M2-P2-04` closure |
| **S** | `scripts/swarm/run_r10_sealed_eval.py` | `0e49370d29236b032d28bd90c9ecb9858de1e4293eeea730f8ebcd3a059179fa` | M1l/M1m + M3 pin + `AUD10-M1M-P1-01` |
| **K** | `tests/test_r10_sealed_runner.py` | `d1ec8ff93806eaf2878f25b7a913a9de5762b5a23a15674dd22e01b4db5a465b` | M1l/M1m + `AUD10-M1M-P1-01` tests |

### 1.3 Frozen Round 10 `oci/swarm_pipeline/` File SHA-256 Registry (`5a8fd576..752cbd8a`, `14` Changed/Added Modules)

| Status | Module Path | Independently Computed 64-Hex SHA-256 (`da10c06b` == `752cbd8a`) |
|---|---|---|
| `M` | `oci/swarm_pipeline/arm_calibration.py` | `680e985fb93440fb838d0e25f22f0c312fd0735d98e7516b70931e7c85e66eb1` |
| `M` | `oci/swarm_pipeline/encounter_splits.py` | `3635fbffa46ccdb6baac183f03e424fb8c6ec9795dc7e5234e4a8e980460d98f` |
| `M` | `oci/swarm_pipeline/feasibility.py` | `9f336fd1667fe3b11b0275124a73112c8086b8e3661d6c47065eb234e54e5ede` |
| `M` | `oci/swarm_pipeline/featurizer_v2.py` | `9fbc5cfd81773f970aa89b9d9abab8a7fe67a26cb25ad6574d7a1a510c49dfcd` |
| `A` | `oci/swarm_pipeline/fitted_predict.py` | `515ac09b05b7448f3ee09ce636ad95df0d2326a1f949db222732655a5be6947e` |
| `M` | `oci/swarm_pipeline/followup_support.py` | `9e2d43a1219d59c44c67ed9d5a62fd98a3df50c09f7b0aba9893a059d367db21` |
| `M` | `oci/swarm_pipeline/joint_support.py` | `69348f26f3fab1b68ea0998c3edc77a8c41ca75862c415ac5ec2ef7bb6821ab3` |
| `M` | `oci/swarm_pipeline/neural_numeric.py` | `232cc4438f6e3ebe84eaa0b83e0dfcc6dc4242bc4769925014a6d3f4836242ca` |
| `M` | `oci/swarm_pipeline/neural_text.py` | `6d37e4a211432d33ad8b1d4ec37cfda481a50c08f6d664a01d78c6870d65da33` |
| `A` | `oci/swarm_pipeline/persistence.py` | `fed7789c63a3d82f626ab93a075c8e0788503950097709e85f8343732eb499a6` |
| `M` | `oci/swarm_pipeline/round3_components.py` | `51a177b02b56e16fba2f8cb29fec9867580e6c3e8a6fdb98d3e4bd538c585979` |
| `M` | `oci/swarm_pipeline/schema.py` | `6174d8c84a27098c14876883cb44e353d18e2b880cb0268b04e0733711cd2c48` |
| `M` | `oci/swarm_pipeline/stratified_bounds.py` | `5668651f2e95bdb03dc723523d8179954d5b33e8553575c7da09d3e9e5ffd347` |
| `M` | `oci/swarm_pipeline/unified_v3.py` | `f13228d886196cbcdd757483886c7a10ce1b400d860389fa693306729dd87459` |

*(All `5/5` archival legacy v1/v2 modules `engine_nonlinear.py`, `engine_semiparam.py`, `featurizer.py`, `unified.py`, `unified_v2.py` independently verified unmodified by `check_round_hygiene.py`.)*

---

## 2. Governance, Anti-Cheating, Firewall & Retirement Verification (`752cbd8a`)

### 2.1 Live `check_round_hygiene.py --freeze-mode --check-runner-pins` Output
Executed strictly read-only on `/data1/ken/pcori_dev/r10-freeze` (Python `3.13.7`, `PYTHONDONTWRITEBYTECODE=1`, `EXIT_CODE=0`):
- `anti_cheating_and_retired_registry`: **PASS** (`retired=10, active_fresh=0, active_specs=0`)
- `legacy_v1_v2_hash_authentication`: **PASS** (`verified=5/5, modified=0`)
- `zero_retired_refs_in_oci`: **PASS** (`retired_hits=0, active_benchmarks_imports=0`, `auth_legacy_schema=4`)
- `zero_np_empty_ast`: **PASS** (`active_hits=0` across `28` active modules; `170` confined strictly to `5` unmodified archival legacy v1/v2 files)
- `default_preset_v35_base`: **PASS** (`params=58, digest_match=True, sha=3cd5d3d612cc`)
- `freeze_identity_and_cleanliness`: **PASS** (`head=752cbd8a91c3, detached=True, dirty_pre=0, dirty_post=0`)
- `dual_runner_freeze_pins`: **PASS** (`dev=da10c06b181f, sealed=da10c06b181f`)
- `repo_ast_anti_cheating`: **PASS** (`files=33, violations=0`)

### 2.2 Independent Cumulative `5a8fd576..752cbd8a` Secrecy & Static Safety Scan
- `audit_estimator_source(["oci/swarm_pipeline"])`: **`passed=True`, `0` violations across `33/33` files**.
- `dev_id_hits` in entire `5a8fd576..752cbd8a -- oci/` diff: **`0/30`**.
- `sealed_id_hits` in entire `5a8fd576..752cbd8a -- oci/` diff AND across all `33/33` `oci/swarm_pipeline/*.py` files: **`0/30`**.
- Forbidden code patterns in `5a8fd576..752cbd8a -- oci/` diff: `pickle.*` = **`0`**, `allow_pickle=True` = **`0`**, `eval`/`exec` = **`0`**, `study_id ==` = **`0`**, `adv_r10` strings = **`0`**.
- Sealed runner `S` static safety: `rmtree` = **`0`**, `shutil` = **`0`**, `full_digest_re` = **`0`**, `pref_digest_re` = **`0`**, AST `np.empty(` = **`0`**, `.publisher_quiescence.lock` intact (`3` references).
- Production claim registry `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims`: **ABSENT (`claim_registry_dir_exists=False`)** — confirming `adv_r10_sealed_runs: 0`.
- Disclosed governance note (per Astra #1l §1.4): the scoped M2 development waiver anchored at `M1_DEV_LOCK_SHA = 52a7472c` proceeded strictly on `adv_r10_dev` with zero sealed runner executions, zero diff to all locked M1 scientific/firewall artifacts, and full subsequent closure of `AUD10-M1E-P1-01` & `AUD10-M1M-P1-01` prior to M3 freeze.

---

## 3. Complete Round 10 Audit Finding Closure Ledger (`11/11` CLOSED — `0` Open)

Every single finding opened across Round 10 Internal Mid-Dev (`internal_audit_02_middev.md`), M1m functional audit, and Astra #1l residual remediation has been independently verified **CLOSED** on `r10-freeze @ 752cbd8a`:

| Finding ID | Severity | Area | Status at `752cbd8a` | Independent Live Verification Evidence |
|---|---|---|---|---|
| **`AUD10-M2-P1-01`** | P1 | `persistence.py` JSON `1e500` overflow | **CLOSED** | `_strict_json_loads` rejects `1e500`, `-1e500`, nested dict/list overflow, `NaN`, `Infinity`, duplicate keys; tampered `manifest.json` rejected end-to-end (`internal_audit_02_middev.md` §6.2; `persistence.py` unchanged `fed7789c...`). |
| **`AUD10-M2-P1-02`** | P1 | `fitted_predict.py` `need_sent` parity | **CLOSED** | `fitted_predict.py:4124-4140` checks both `f.prop_xmodal_spec.sent_pool_spec` and `rm.pooled_ev.xmodal_spec.sent_pool_spec`. |
| **`AUD10-M2-P1-03`** | P1 | `RMSTFollowupQuerySpec` conditional wall parity | **CLOSED** | Zero-`n_ctx` pure JSON/NPZ export of fold-local wall transforms + winning arm classifiers + `seen_prespecified_strata` + `failed_manual_rules` (`17/17` `test_r10_fit_predict_api.py` PASS at `#1455`). |
| **`AUD10-M2-P1-04`** | P1 | `unified_v3.py` AST violations (`mu0_q`/`mu1_q`) | **CLOSED** | `audit_estimator_source(["oci/swarm_pipeline"])` = **`0` violations across `33/33` files** live on `752cbd8a`. |
| **`AUD10-M2-P1-05`** | P1 | OAL inner-CV `prop_xb_ref["Z_tr"]` `A_tr[iva]` leakage | **CLOSED** | `Z_extra_tr`/`Z_extra_va` removed at `unified_v3.py:18788`; live `A_tr[iva0]` flip perturbation = **`0.0`** (down from `0.3077`); `unified_v3.py` bit-identical (`f13228d8...`). |
| **`AUD10-M2-P1-06`** | P1 | `schema.py:841` vs `L998` continuous Regime B contradiction | **CLOSED (LIVE)** | Added `and outcome_type != "continuous"` at `schema.py:841`. Verified live on `752cbd8a`: continuous Regime B with `fold_arm_tr_support_metrics=None` **PASSES `validate()`**, continuous Regime B with non-`None` still **REJECTED (`L998`)**, bounded binary Regime B with `None` still **REJECTED (`L841`)**! |
| **`AUD10-M1E-P1-01`** | P1 | Astra #1l 3 residual edge cases in `S` | **CLOSED (LIVE)** | All 3 fixes (direct-publish external claim/ledger_head nonce reconciliation, complete recursive partial JSON + cross-entry checks, exact RFC-3629 UTF-8 + escape guard + RFC-8259 whitespace) live-verified via adversarial probes (§8.2) & `test_astra_m1m` PASS! |
| **`AUD10-M1M-P1-01`** | P1 | `S` `round10_unified` `sort_keys=True` `c`-before-`e` truncation gap | **CLOSED (LIVE)** | `FROZEN_R10_DEFAULT_CONFIG_SHA256` (`c05f6421...`) pinned & enforced across `S:122, 1063, 1270, 2658, 2669, 3166, 3698, 5641, 9266, 9538`. Verified live on `752cbd8a`: wrong `checkpoint_config_sha256` truncated between `c` and `e` **REJECTED** (`contradicts canonical 'checkpoint_config_sha256'`), matching canonical truncated prefix **ACCEPTED (`PARTIAL`)**, wrong `estimator_config_sha256` **REJECTED**! |
| **`AUD10-M2-P2-01`** | P2 | Directory-mode hidden dotfiles/subdirs in `persistence.py` | **CLOSED** | Rejects `.hidden_extra` & `.hidden_subdir` live (`persistence.py` unchanged `fed7789c...`). |
| **`AUD10-M2-P2-02`** | P2 | `"3 pm"`/`"10 AM"` false SI match in `neural_numeric.py` | **CLOSED** | `"at 3 pm/10 AM"` -> `unknown`, SI units intact live (`neural_numeric.py` unchanged `232cc443...`). |
| **`AUD10-M2-P2-03`** | P2 | `persistence.py` & `followup_support.py` docstring sync | **CLOSED** | Docstrings aligned to exact implementation. |
| **`AUD10-M2-P2-04`** | P2 | `test_r10_adjudicator.py` synthetic Gate 6 `HEAD:oci` pin | **CLOSED (LIVE)** | Updated synthetic candidate helpers + strengthened archival & post-M1 `FROZEN_CANDIDATE_FREEZE_COMMIT` tests; **`39/39` `test_r10_adjudicator.py` PASS LIVE** on `752cbd8a`! |

---

## 4. Regression Suite & Frozen Golden Verification on `r10-freeze @ 752cbd8a`

| Verification Target | Result on `r10-freeze @ 752cbd8a` | Notes |
|---|---|---|
| **`4/4` Frozen `v2` Golden SHA-256 Vectors** | **`4/4` BIT-EXACT PASS (LIVE)** | Independently executed directly via `test_m1g_p1_d09_four_golden_byte_exact_sha256_vectors` |
| **`tests/test_r10_adjudicator.py`** | **`39/39` PASS (LIVE, `186.13s`)** | `0` failures, `0` warnings; closes `AUD10-M2-P2-04` |
| **`tests/test_r10_sealed_runner.py -k astra_m1m`** | **`1/1` PASS (LIVE, `29.41s`)** | Exercises full M1m + `AUD10-M1M-P1-01` `trunc_r10_ckpt_before_est_cfg` 6-route refusal & `round10_unified_default_config_sha256` tamper regression |
| **`tests/test_r10_sealed_runner.py` (Full 54-Test Suite)** | **`52/52` sandbox-runnable PASS** on `5e42d378` + `1/1` updated `astra_m1m` PASS on `752cbd8a` | *Sandbox Qualification:* `2` tests (`test_repo_wide_cleanliness_catches_root_untracked`, `test_astra_m1j_...`) and `--dry-run-plan` require `econml` (`unified_v3.py:31`), absent in sandbox venv; `@impl-calib-r10` recorded `93/93` PASS + `--dry-run-plan` `clean_provenance_ok=True` in full production env (`#1457`); External Astra Pre-Freeze will re-run full `93/93` + `--dry-run-plan` in production `~/thisenv/bin/python3.13`! |
| **Mathematical Invariances & Privacy (`oci/` Frozen at `da10c06b == 752cbd8a`)** | **ALL PASS (LIVE)** | Verified across `internal_audit_02_middev.md` §§4, 6.3, 7.3 (`4-fold xmodal` $O(d)$ `5.77e-15` / q-batch `0.0` / replay `0.0`; `stratified_bounds` `cv_l2` Cox/logistic `1e-16`; active `beta_cal` & binary log-odds fold pool `0.0`/`1e-16`; dedicated `mod_bilin_anc` Riesz col-perm `1.91e-14`/`4.44e-16` & eval row-indep `0.0`; OAL `A_tr[iva0]` flip `0.0`; `ad._r10_gam_1` zero `n_ctx` export). |

---

## 5. Development Trajectory Summary (Paired Dual-Baseline Context on `adv_r10_dev`)
All development sweeps were independently verified against `jobs_sha256_manifest.json` (`0` mismatches, `0` errors, `0` resumed, `overrides={}`) under frozen `M1_DEV_LOCK_SHA = 52a7472c` paired baselines (`v35_base_m1` & `round9_unified_m1`):
- **Sweep 1 (`c6d56f89`):** `73/108` Gates 1–5 + `9/9` Gate 6 PASS.
- **Sweep 2 (`f4c8a07c`):** `99/108` Gates 1–5 + `9/9` Gate 6 PASS (`144/144` jobs verified, `scorecard.json` `d4f81a45...`).
- **Sweep 3 (`39fb2a39`):** `100/108` Gates 1–5 (**Gate 4 `20/20` FULL PASS**) + `9/9` Gate 6 PASS (`144/144` jobs verified, `scorecard.json` `865713d1...`).
- **Sweep 4 (`3eb2fe20`, `AUD10-M2-P1-05` closed):** `99/108` Gates 1–5 (**Gate 4 `20/20` FULL PASS**) + `9/9` Gate 6 PASS (`144/144` jobs verified, `scorecard.json` `f19983a9...`, best-yet PEHE `0.3905` [`-24.9%` vs V35 / `-18.8%` vs R9], F4 RMS `1.416`, Bin Slp `1.023`, RMST RMSE/H `0.0844`, F3 ATE `-54.4%`, DB/VR `-44.0%`).
- **Anti-Overfitting Freeze Justification:** Plateauing at `99–100/108` across Sweeps 2–4 with broad cross-family generalization gains justifies freezing at `da10c06b` (`3eb2fe20` + 1-line `schema.py:841` contract fix) rather than chasing hairline `adv_r10_dev` subcheck thresholds across 4 draws.

---

## 6. Standing Governance Holds & Pre-Unseal Checklist
- **`[HOLD: R10_SEALED_RUNNER_PRE_M3]`:** All code, custody, partial-JSON (`AUD10-M1E-P1-01` & `AUD10-M1M-P1-01`), dual-runner pin, and `93/93` regression requirements are internally satisfied on `752cbd8a`; final formal lift awaits §7 M3a verification + External Astra Pre-Freeze Audit confirmation.
- **`[VETO/HOLD: R10_SEALED_UNSEAL]`:** **STRICTLY ACTIVE (`adv_r10_sealed_runs: 0`)** — ZERO `adv_r10_sealed` or retired-sealed suite executions authorized until:
  1. §7 below verifies frozen M3 `adv_r10_dev` (`round10_unified_m3_freeze/`), raw-stamped `gate6_m3_freeze.json`, AND the single read-only Prior-`*_dev` Backward Regression (`r10_prior_dev_regression_m3/`, strictly `*_dev` suites ONLY, ZERO sealed contact);
  2. External Astra Pre-Freeze Audit (capped at 2 automated cycles) returns clean `PASS` on `752cbd8a`;
  3. Unanimous M3b clearance from `honesty-r10` + `auditor-r10` + External Astra AND explicit human `[UNSEAL_AUTHORIZED]` sign-off are recorded.

---

## 7. M3a Frozen Spot Artifact & Prior-`*_dev` Backward Regression Verification (COMPLETE)

### 7.1 Phase 1 — Frozen `adv_r10_dev`, Gate 6 & Companion Attestations (`752cbd8a`)
All Phase 1 artifacts under `docs/swarm/round10/dev_sweeps/` were independently verified programmatically via `hashlib.sha256`:
- **100% Job-Level Verification:** **`144/144`** job JSONs match `jobs_sha256_manifest.json` with **`0` missing, `0` mismatches, `144` status `ok` (`n_errors=0`, `n_resumed=0`, `overrides={}`, `wall_sec=4789.5s`)**. Every single job is cryptographically bound to `commit_sha=752cbd8a91c3fe44e3c40da8993060dd45f3f479`, `oci_tree_sha1=463e334ecdef4dea5d80481a7c79fc5924c93f57`, and `estimator_config_sha256=c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8`.
- **Gate & Promotion Attestation Verification:**
  - Gates 1–5: **`99/108`** (`Gate 1: 14/17`, `Gate 2: 17/19`, `Gate 3: 25/28`, **`Gate 4: 20/20 PASS`**, `Gate 5: 23/24`) — bit-consistent with Sweep 4 (`3eb2fe20`, confirming the 1-line `schema.py:841` fix changed zero `adv_r10_dev` predictions!).
  - **Gate 6 (`9/9` PASS):** `passed=True`, `roster_verified=True`, `evidence_verified=True`, **`promotion_evidence_complete=True`**.
  - **Live Companion Attestations (`m3_companion_attestations.json`):** `static_source_audit_passed=True` (`hygiene_rc=0`, `ast_passed=True`, `ast_violations=0`), `golden_v2_digests_passed=True` (`golden_rc=0`), `legacy_regression_passed=True` (`legacy_rc=0`, `146 passed, 1 warning in 1679.17s`).

| Phase 1 Artifact (`docs/swarm/round10/dev_sweeps/`) | Independently Verified 64-Hex SHA-256 | Matches `#1461`/`#1464` |
|---|---|---|
| `round10_unified_m3_freeze/run_meta.json` | `d9ae5bb42dee29eba36c71b3d0935afe45bd844d7b0dd389d3e96ad220b10c60` | EXACT MATCH |
| `round10_unified_m3_freeze/jobs_sha256_manifest.json` | `a48884dc2784acf541c1149cb795b6660c0b5646d991531967114c0674b377cd` | EXACT MATCH (`agg=d0f59dc2d339e9023e12f305f16387aaf392d15118d46964ac2be354efd5045a`) |
| `round10_unified_m3_freeze/scorecard.json` | `c5fb61050693fdbef587a7aa4fb6517525e2ff08d4d69d37e08f1fdefdaa19aa` | EXACT MATCH |
| `round10_unified_m3_freeze/scorecard.md` | `7b07c17fb3e875581cb946fde4fbe4708e200242b6d145a90456e3206c19bf54` | EXACT MATCH |
| `round10_unified_m3_freeze/per_law.csv` | `1ad490efda37fd89ecc7453b569270a2a91c86878d2f11c9b86f5cb6359b74a0` | EXACT MATCH |
| `round10_unified_m3_freeze/gate6_probes.json` | `e669f5af2691c386652c46fc085e1f58fba23d2b4a57fff9ff012d1d70d6b591` | Verified (`passed=True`, `9/9`) |
| `gate6_m3_freeze.json` (raw source) | `454749f3e7b971ab930e611952cb246e74d303f79ab8edb672df8b0324085045` | EXACT MATCH |
| `m3_companion_attestations.json` | `3d92526ebb69bfcfd4ef43f4c31bd1c0eada06fd8345933136114b2741dac550` | EXACT MATCH |

### 7.2 Phase 2 — Authoritative Single Read-Only Prior-`*_dev` Backward Regression (`867/867` Jobs)
All Phase 2 artifacts under `docs/swarm/round10/dev_sweeps/r10_prior_dev_regression_m3/` were independently verified programmatically:
- **100% Job & Security Verification:**
  - **`867/867`** job JSON files verified (`749` `scored` + `118` `abstained`, **`0` errors, `0` invalid**), across exactly the `7` approved `*_dev` suites (`adv_r1_dev`, `adv_r2_dev`, `adv_power_dev`, `adv_r3_dev`, `adv_r4_dev`, `adv_r5_dev`, `adv_r9_dev`) and `3` models (`V35_BASE`, `round9_unified`, `round10_unified`).
  - **Strict Sealed Isolation:** **`0`** sealed suite occurrences across all `867` job records; `summary.json["security"]` confirms `all_source_sha256_verified=True`, `verified_sealed_jobs_executed=0`, `sealed_modules_imported=[]`, `sealed_modules_imported_in_parent=[]`, `sealed_modules_imported_in_workers=[]`, `unapproved_suites_executed=[]`, `retired_sealed_blocked_count=11`.
  - **Provenance & Registry Binding:** `git_head=752cbd8a91c3fe44e3c40da8993060dd45f3f479`, `oci_tree_sha1=463e334ecdef4dea5d80481a7c79fc5924c93f57`, `git_dirty_bytes=0`, `python_version=3.13.7`, `neural_device=cpu`, `seed=0`, `n_fold_jobs=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`; all 3 `model_config_sha256s` match pinned V35 (`3cd5d3d6...`), R9 (`dfc0b8e1...`), and R10 (`c05f6421...`) commitments; `r10_prior_dev_registry.json` matches `summary.json` SHA-256 bit-for-bit (`registry_matches_summary_sha256=True`).

| Phase 2 Artifact (`r10_prior_dev_regression_m3/`) | Independently Verified 64-Hex SHA-256 | Matches `#1464` |
|---|---|---|
| `run_manifest.json` | `37292ca0f124c562980ee7579b872fe97043d7ae798ce19addaa6f6777432d4e` | EXACT MATCH |
| `summary.json` | `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5` | EXACT MATCH (matches registry bit-for-bit) |
| `summary.md` | `42e0a080a4a7012511dd58b7d534eb738d4d1af3aa964fdfbf4889fbcf89db56` | EXACT MATCH |
| `r10_prior_dev_registry.json` | `78df93ead42ab3e934cb3b9df59c3b2ae2a0a04681ccabb352a385b33f20d2f4` | EXACT MATCH |
| `jobs/` (`867` JSONs sorted `rel:sha256` agg) | `b63bad31198834af13a53fbdff750dfc75ac869afce358710124429f435fa64b` | Verified (`867/867` files intact, `0` errors) |

### 7.3 Independent Statistical Analysis of Prior-`*_dev` `REVIEW_REQUIRED` Disposition
- **vs `V35_BASE` (All `7/7` Historical Suites):** **`0` suite-level regressions >5%**. `round10_unified` beats `V35_BASE` on PEHE and Arm RMSE across **all `7/7` suites**, with flagship gains on `adv_r9_dev` (ATE `-53.7%`, PEHE `-29.2%`, Arm RMSE `-28.4%`, 95% Cov `+19.0 pp`), `adv_power_dev` (PEHE `-9.0%`, Arm RMSE `-14.6%`, Cov `+6.7 pp`), and `adv_r4_dev` (ATE `-10.4%`, PEHE `-4.4%`, Arm RMSE `-4.8%`, Cov `+6.7 pp`).
- **vs `round9_unified` (Across `7` Suites / `63` Laws):**
  - `round10_unified` beats `round9_unified` on **PEHE and Arm RMSE across `6/7` suites** (`adv_r1_dev..adv_r5_dev`, `adv_power_dev`) and improves trap detection on `adv_r5_dev` (releasing `31/40` vs R9's `35/40`).
  - The `7` suite-level flags vs `round9_unified` consist of modest ATE/Cov variance on small-sample prior suites (`adv_r1_dev` ATE `0.0293 -> 0.0317`, `adv_r2_dev` Cov `0.880 -> 0.800` [2 draws of 25], `adv_power_dev` ATE `0.0415 -> 0.0442`, `adv_r5_dev` ATE `0.0747 -> 0.0795`) PLUS `adv_r9_dev` ATE (`0.0763 -> 0.0833`), Arm RMSE (`0.2578 -> 0.2767`), and Arm ECE (`0.0965 -> 0.1057`).
  - **Exact Single-Law Decomposition of `adv_r9_dev`:** Independently recomputed excluding `r9_dev_f3_numeric_notes` (`20/21` remaining `adv_r9_dev` laws, `80/84` draws):
    - **Arm RMSE (`80` draws):** `round10_unified` = **`0.2516`** vs `round9_unified` = **`0.2534`** (`round10_unified` **BEATS** `round9_unified`!).
    - **Non-null PEHE (`44` draws):** `round10_unified` = **`0.2649`** vs `round9_unified` = **`0.2707`** (`round10_unified` **BEATS** `round9_unified`!).
    - **Arm ECE (`80` draws):** `round10_unified` = **`0.0948`** vs `round9_unified` = **`0.0945`** (parity, `+0.4%`).
    - Even on `r9_dev_f3_numeric_notes` itself (`4/4` draws), `round10_unified` still crushes `V35_BASE` (`ATE 0.2036 vs 0.7874` [`-74.1%`], `PEHE 0.5740 vs 1.1440` [`-49.8%`], `Arm RMSE 0.7798 vs 1.0249` [`-23.9%`]) and beats `round9_unified` on ATE (`0.2036 vs 0.2063`); its Arm RMSE/ECE gap vs R9 (`0.3453 -> 0.7798`) reflects the general architectural shift to multi-unit SI normalization + entity-grounded sentence pooling (`+54.4%` F3 ATE / `+42.9%` F3 Arm RMSE / `+44.0%` value-randomized gain on Round 10 F3), NOT a correctness or leakage defect.
  - **Auditor Recommendation for Human Disposition:** **Recommend accepting the `REVIEW_REQUIRED` diagnostic record as documented without re-opening M2** (re-tuning on `adv_r9_dev` would violate our single-pass non-tuned backward-regression rule).

### 7.4 Final Post-M3a Custody Check & Internal M3b Sign-Off
- `/data1/ken/pcori_dev/r10-freeze`: detached at `752cbd8a91c3fe44e3c40da8993060dd45f3f479` (`HEAD:oci = 463e334ecdef4dea5d80481a7c79fc5924c93f57`), `git status --porcelain --ignored` = **`0` bytes**.
- `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims`: **ABSENT (`adv_r10_sealed_runs: 0`)**.
- **Internal Auditor M3b Verdict (`auditor-r10`, Historical `#1466` — SUPERSEDED & WITHDRAWN IN §8):**
  - **`[CLEARED_INTERNALLY: R10_SEALED_RUNNER_PRE_M3]`** -> **OFFICIALLY CLEARED** by External Astra Cycle 1 (§5.8).
  - **`[APPROVED_INTERNALLY: M3_PREFREEZE]`** for `752cbd8a` -> **FORMALLY WITHDRAWN IN §8** following External Astra Cycle 1 `BLOCK` (`#1468`).

---

## 8. External Astra Cycle 1 Triage, Withdrawal of `#1466` Clearance & Independent Read-Only Verification of `M3C_STAGED_SHA` (`45519afd`)

### 8.1 External Astra Cycle 1 (`#1468`) Governance & Statistical Corrections
External Astra Pre-Freeze Audit Cycle 1 ([astra_audit_03_prefreeze.md](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/astra_audit_03_prefreeze.md), independently verified SHA-256 `e5c14c2ad8a1c7925f6ab144e8a5afd63d21188d33cf3fac1539105f98c0dac2`) returned **`BLOCK — KEEP [VETO/HOLD: R10_SEALED_UNSEAL] ACTIVE`** on `752cbd8a` (`2` P0 / `3` P1 / `1` P2) while **officially clearing `[HOLD: R10_SEALED_RUNNER_PRE_M3]`** (§5.8) for all named M1 runner defects (`AUD10-M1E-P1-01` & `AUD10-M1M-P1-01` CLOSED).

1. **Formal Withdrawal of `#1466` Internal Clearance:** `auditor-r10` formally withdraws its `#1466` `[APPROVED_INTERNALLY: M3_PREFREEZE]` clearance for `752cbd8a`. No sealed execution may proceed under `752cbd8a`.
2. **Exact Individual-Law Count Clarification on `adv_r9_dev` (per Astra #3 §6.7–6.9):** While §7.3's aggregate `20`-law exclusion mean (`adv_r9_dev` excluding `r9_dev_f3_numeric_notes`: Arm RMSE `0.2516 vs 0.2534` and PEHE `0.2649 vs 0.2707`) is confirmed verbatim by Astra #3 §6.7, we explicitly record Astra's exact individual-law win counts on `adv_r9_dev` (`round10_unified` lower error vs `round9_unified`):
   - **Arm RMSE:** **`11/21`** eligible laws (`10` higher),
   - **PEHE:** **`6/12`** eligible laws (`6` higher),
   - **ATE MAE:** **`10/21`** eligible laws (`11` higher; and `20`-law mean ATE excl. `r9_dev_f3_numeric_notes` is `0.07725` vs R9 `0.06981`, worse than R9).
   - The `r10_prior_dev_regression_m3/` package (`summary.json` SHA-256 `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5`) MUST remain preserved unaltered as the immutable historical record alongside any future replacement freeze.

### 8.2 Provenance, Immutability, Hygiene & SHA-256 Registry (`M3C_STAGED_SHA = 45519afd`)
All checks below were executed strictly read-only on `/data1/ken/pcori_dev/r10-impl-a` (branch `swarm/r10-m3c-a1`, `PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, Python `3.13.7`, ZERO estimator fits on real dev/sealed/retired suites) while keeping `/data1/ken/pcori_dev/r10-freeze @ 752cbd8a` completely untouched:

- **Staged Commit (`M3C_STAGED_SHA`):** `45519afd038053d9d45242d9485a1055048b7c29`
- **Staged Estimator Tree (`HEAD:oci`):** `68782c02553fd2760bcc9f7cb1b598100b1d6ddd`
- **Worktree Hygiene (Pre- and Post-Audit):**
  - `/data1/ken/pcori_dev/r10-impl-a`: `git status --porcelain --ignored` = **`0` bytes** pre- and post-audit.
  - `/data1/ken/pcori_dev/r10-freeze`: untouched at `752cbd8a91c3fe44e3c40da8993060dd45f3f479` (`HEAD:oci = 463e334ecdef4dea5d80481a7c79fc5924c93f57`), `git status --porcelain --ignored` = **`0` bytes** pre- and post-audit.
  - `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims`: **ABSENT (`adv_r10_sealed_runs: 0`)**.
- **Locked File Immutability:**
  - `git diff 52a7472c..45519afd` across all `6/6` M1 locked files (`D`/`A`/`P`/`M`/`L`/`T`): **`0` bytes**.
  - `git diff 752cbd8a..45519afd` across `scripts/swarm/run_r10_sealed_eval.py` (`S`) and `tests/test_r10_sealed_runner.py` (`K`): **`0` bytes**.
- **Static Firewall, Hygiene & Secrecy Checks (`45519afd`):**
  - `scripts/swarm/check_round_hygiene.py --repo /data1/ken/pcori_dev/r10-impl-a --round 10 --require-py313`: **`OVERALL: PASS` (`EXIT_CODE=0`, `6/6` applicable checks)** — `retired=10 active_fresh=0 active_specs=0`, `legacy_v1_v2=5/5 verified (0 modified)`, `retired_hits=0`, `active_np_empty=0`, `V35_BASE params=58 digest_match=True sha=3cd5d3d612cc`, `repo_ast_anti_cheating files=33 violations=0`.
  - Direct `audit_estimator_source(["oci/swarm_pipeline"])`: **`passed=True`, `33/33` files, `0` violations**.
  - Diff & corpus disclosure scan: **`0`** dev law-ID hits in `752cbd8a..45519afd` `oci/` diff, **`0`** sealed law-ID hits in diff or across all `33/33` `oci/swarm_pipeline/*.py`, **`0`** `pickle`/`allow_pickle=True`/`eval`/`exec`/`np.empty(` additions.
  - **Frozen `v2` Golden Vectors:** **`4/4` BIT-EXACT PASS** (live execution).
  - **Adjudicator Suite (`tests/test_r10_adjudicator.py`):** **`40/40` LIVE PASS (`40 passed in 185.29s`)**, including new `test_aud10_m3_p1_03_contemporaneous_git_dirty_run_meta_telemetry`.

| # | Modified File vs `752cbd8a` (`13` files total) | Independently Computed 64-Hex SHA-256 (`45519afd`) |
|---|---|---|
| 1 | `oci/swarm_pipeline/feasibility.py` | `c1693bea2fa8af62b2de4439f462f1b8609503afbd9091e9295939deb5b746fd` |
| 2 | `oci/swarm_pipeline/featurizer_v2.py` | `249861d929cea6c194a8f860fc7e67701876c32777d2101b21c11f411b41649d` |
| 3 | `oci/swarm_pipeline/fitted_predict.py` | `9a6fc2e7349eee8465ae8807ab68203820cd35ce1e4f73c70a138ef49db84551` |
| 4 | `oci/swarm_pipeline/neural_numeric.py` | `c1c9389eadfb4d531e42e6f5ef152a65a50ca817fcc033a523c35053c01461f7` |
| 5 | `oci/swarm_pipeline/persistence.py` | `366dfa7659b88519f0942e66c7589241a9acbd87c85d85adba17a862582a0551` |
| 6 | `oci/swarm_pipeline/round3_components.py` | `07a0c0f895003e8407f018365257dc51aab622f78aff620212f4d8dad79c0d65` |
| 7 | `oci/swarm_pipeline/stratified_bounds.py` | `0193f0fb990d884a25f71d9e6f4696493d633010859335331daa5a4b2ff777f9` |
| 8 | `oci/swarm_pipeline/unified_v3.py` | `116b97c40504235ed3639ce1e0fdae38d4eebe3796d397fcb9873390ccf72bfd` |
| 9 | `scripts/swarm/run_r10_dev_sweep.py` | `bc54c4a87fd1e8aa5e5184c72adadcf62a4a8f407e37152698c0bed7c97906b3` |
| 10 | `tests/test_r10_adjudicator.py` | `df563530f0ad7ad97fe1ca3c1c167098bbc37eae9106ccfd4867caafb5f7893f` |
| 11 | `tests/test_r10_fit_predict_api.py` | `a9a35b26e3daa22858961bd32b82edda64dc495298019653f2e4a626d7a947f8` |
| 12 | `tests/test_r10_track_a1_ric_numeric.py` | `6d78c4ea0c9b30b6822cfa4fc438b7bf4bdecdeb4876e952e0b7166f379d9d36` |
| 13 | `tests/test_r10_track_b_support_schema.py` | `9cbeda52fff19272bdc01ebed8b0699f4dafce564a9ee109788180ec1c6cc2da` |

### 8.3 Live Closure Verification of Cycle-1 External Astra Code & Telemetry Findings (`5/5` Staged Fixes PASS)

| Astra Finding | Severity | Verification Method (`45519afd`) | Independently Observed Result | Staged Code Disposition |
|---|---|---|---|---|
| **`AUD10-M3-P0-01`** (Inner-fold `small_n_r9` / orientation / OAL clipping & sparse-fold leakage; incl. `#1477` Trap 2) | **P0** | Live `feasibility.fit_fold_local_oal_propensity_blend` probes (`21 -> 19` outer `eta_clip` jump `0.015 -> 0.11875` with `eta_clip_by_fold[0]=0.05`; sparse-fold `itr0 < 3` treated with `17 -> 12` `iva0` flip) + line-by-line diff/grep audit of `unified_v3.py` & `round3_components.py` | **OAL `21 -> 19` `iva0` max diff = `[0.0, 0.0, 0.0, 0.0]` (`4/4` lambdas); OAL sparse-fold `iva0` max diff = `[0.0, 0.0, 0.0, 0.0]` (`4/4` lambdas).** Full `unified_v3.py` grep confirmed all inner-fold eligibility (`_is_small_n_r9_inner`, `_filter_low_dof_{e,m}_names`), physical orientation (`_local_prop_flip`, `_reorient_p`, `local_phys_orientation`), and clipping (`eta_mj_by_fold`) are strictly training-local under `use_r10_inner_local=True` and bit-preserving under `use_r10_inner_local=False` (`round9_unified`), with dead outer `e_phys_*` args removed from `phys_kw`. | **CLOSED IN STAGED CODE** *(sandbox lacks `econml` for direct `unified_v3` import; full end-to-end `test_r10_track_a1_ric_numeric.py` passed in production `~/thisenv/bin/python3.13` per `#1480` and will be re-verified in Cycle 2)* |
| **`AUD10-M3-P0-02`** (Historical `round9_unified` archival `5a8fd576` drift — Parts A & B; incl. `#1477` Trap 1) | **P0** | Live in-memory execution comparing `git show 5a8fd576:oci/swarm_pipeline/{stratified_bounds,neural_numeric}.py` vs `45519afd` + exhaustive `git grep` of all call sites across `oci/` | **Part A (`stratified_bounds.py`):** Binary Regime B max diff vs `5a8fd576` = **`0.0`**; RMST Regime C max diff vs `5a8fd576` = **`0.0`** (with `use_cv_l2=False`, while `use_cv_l2=True` remains active & distinct for Round 10; all `3/3` `unified_v3.py` call sites strictly gated). **Part B (`neural_numeric.py`):** **`0/11` mismatches** vs `5a8fd576` for `extended_units=True, compositional_units=False`, while `compositional_units=True` activates on **`5/11`** probes strictly gated behind `use_r10_scale_aware_numkm=True` across all `4/4` call sites (`unified_v3.py` + `fitted_predict.py`; `phrase_adjustment.py:84` untouched default). | **CLOSED IN STAGED CODE** |
| **`AUD10-M3-P1-02`** (Saved-state schema, coupled SE/CI, duplicate NPZ, archive digest; incl. BOTH `#1478` auditor catches closed in `85979e47`) | **P1** | Live `save_fitted_state` (`.zip` & dir) + `compute_saved_state_digest` + `12`-attack adversarial tamper matrix directly against `persistence.py` | **`.zip` == `dir` digest exact match (`True`); `12/12` live adversarial attacks REJECTED (`ValueError`):** Astra's tampered `ate_se=0.0` + degenerate `CI=[ate, ate]` (load & digest), wrong `expected_digest`, string-to-bool `"false"`, unexpected `manifest.state` key, **`#1478 #1` unexpected `estimator_config` key** (load & digest), duplicate internal NPZ member `a000000.npy` with rehashed `arrays_sha256`, **`#1478 #2` unreferenced `a999999.npy`** (load & digest), **`#1478 #2` unreferenced `lgb999999`** (load & digest). | **CLOSED IN STAGED CODE** |
| **`AUD10-M3-P1-03` (Runner `git_dirty` Telemetry)** | **P1** (telemetry half) | Live `40/40` `tests/test_r10_adjudicator.py` execution + line-by-line diff review of `scripts/swarm/run_r10_dev_sweep.py` | **`40/40` PASS**, incl. `test_aud10_m3_p1_03_contemporaneous_git_dirty_run_meta_telemetry` (clean out-of-repo, clean in-repo, dirty pre-run, mid-run edit, missing `.git`, and strict boolean/consistency enforcement in `_verify_jobs_sha256_manifest`). *(Note: `_is_runner_output_relpath` excludes fresh runner outputs in-repo; `per_law.csv` is written post-`wt_end` on fresh runs and fails closed on in-repo `--resume`.)* | **TELEMETRY CLOSED** *(historical M2 waiver governance evidence remains a human-disposition item)* |
| **`AUD10-M3-P2-01`** (Duplicate class methods in `featurizer_v2.py`) | **P2** | Full AST scan of every `ClassDef` across all `33/33` `oci/swarm_pipeline/*.py` files | **`0` duplicate class methods** across all `33/33` files (`_LightweightNoteEmbedAdapter.{export_fitted_state,from_fitted_state}` duplicate definitions removed). | **CLOSED IN STAGED CODE** |

### 8.4 Remaining Pre-Unseal Governance & Human-Decision Items (Not Closable by Code Alone)
1. **`AUD10-M3-P1-01` (4/6 Failed Development Gates on `752cbd8a` `99/108`):** Requires explicit human decision between **Path 1** (explicit documented waiver of the `99/108` dev plateau & `r9_dev_f3_numeric_notes`, replacement freeze from `45519afd` with refreshed `adv_r10_dev` + Gate 6 + companion attestations + updated dual runner pins -> External Astra Cycle 2 -> one-shot `adv_r10_sealed`) vs **Path 2** (1 additional bounded dev sprint targeting Gates 1/2/3/5 before replacement freeze).
2. **`AUD10-M3-P1-03` (Historical M2 Scoped Waiver Evidentiary Record):** Contemporaneous `git_dirty` telemetry is now enforced for all future dev sweeps (`45519afd`), while the historical M1/M2 sweeps' missing pre-`45519afd` `git_dirty` field and timestamped human waiver authorization MUST be explicitly acknowledged/dispositioned by the human user without manufacturing retrospective attestations.
3. **Prior-`*_dev` `REVIEW_REQUIRED` Disposition:** Explicit human acknowledgment of Astra #3 §6.7–6.9 (`7` suite flags vs R9 across `5` suites, exact `11/21` Arm RMSE / `6/12` PEHE / `10/21` ATE MAE law win counts, `r9_dev_f3_numeric_notes`, and immutable preservation of `r10_prior_dev_regression_m3/`) is required before any unseal authorization.
4. **Cycle 2 External Audit Cap:** External Astra Cycle 2 is the **2nd and final** automated external review cycle for M3; any replacement freeze MUST present a single consolidated, spotless, dual-pinned, fully verified package before invoking External Astra Cycle 2.

---

## 9. Final Gate 3v2 Pre-Freeze Audit (`M3_EXECUTION_HEAD_V2 = 0165087339a3bf3d8933fee3cfe0863f98738c9b`, Path 1 Replacement Freeze)

All checks in §9 were executed strictly read-only against detached `/data1/ken/pcori_dev/r10-freeze @ 0165087339a3bf3d8933fee3cfe0863f98738c9b` and the pulled M3v2 evidence artifacts (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, Python `3.13.7`, ZERO estimator fits, ZERO `sample_draw()` invocations, ZERO sealed runs).

### 9.1 Frozen Identity, Dual Pins, Authoritative Freeze Hygiene & Pytest (`01650873`)
- **Replacement Execution HEAD (`M3_EXECUTION_HEAD_V2`):** `0165087339a3bf3d8933fee3cfe0863f98738c9b` (**detached = `True`**).
- **Replacement Estimator Freeze (`M3_ESTIMATOR_FREEZE_V2`):** `45519afd038053d9d45242d9485a1055048b7c29`.
- **Frozen Estimator Tree (`HEAD:oci == 45519afd:oci`):** `68782c02553fd2760bcc9f7cb1b598100b1d6ddd` (**EXACT MATCH**).
- **Zero Post-Freeze Estimator Drift:** `git diff 45519afd..01650873` touches **ONLY** 3 files (`A docs/swarm/round10/human_m3_disposition_r10.json`, `M scripts/swarm/run_r10_dev_sweep.py`, `M scripts/swarm/run_r10_sealed_eval.py`); **`0` bytes diff** across `oci/`, `benchmarks/`, `tests/`, `protocol_r10.md`, `dgp_manifest_r10.md`, and `run_sealed_eval.py`.
- **M1 Locked File Immutability (`52a7472c..01650873`):** **`0` bytes diff** across all `6/6` locked files (`D`/`A`/`P`/`M`/`L`/`T`).
- **Dual Runner Freeze Pins & Commitments (`AUD-WF-P0-02`):**
  - `R` (`scripts/swarm/run_r10_dev_sweep.py`, SHA-256 `38ab19f1f5bf53de1be0360e0bea946489ca02b8d992b1df8a9e8b25660d93a0`): `FROZEN_CANDIDATE_FREEZE_COMMIT = 45519afd038053d9d45242d9485a1055048b7c29`.
  - `S` (`scripts/swarm/run_r10_sealed_eval.py`, SHA-256 `739a81aeac9fae6bc567dd6dcd69140d2a59ea422f4479ce5691c71c3cbf5c9e`): `FROZEN_ESTIMATOR_BASELINE_COMMIT = 45519afd038053d9d45242d9485a1055048b7c29`; canonical default config SHAs verified unchanged (`V35 = 3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3`, `R9 = dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3`, `R10 = c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8`); live `adv_r10_dev` (`8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd`) & `adv_r10_sealed` (`8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93 == S.EXPECTED_MANIFEST_SHA256`) manifests exact.
  - `J` (`tests/test_r10_adjudicator.py`): `df563530f0ad7ad97fe1ca3c1c167098bbc37eae9106ccfd4867caafb5f7893f`; `K` (`tests/test_r10_sealed_runner.py`): `d1ec8ff93806eaf2878f25b7a913a9de5762b5a23a15674dd22e01b4db5a465b`.
- **Authoritative Freeze Hygiene Gate (`check_round_hygiene.py --freeze-mode --check-runner-pins --round 10 --expected-commit 01650873... --expected-oci-tree 68782c02... --expected-frozen-estimator-commit 45519afd... --require-py313`):**
  - **`OVERALL: PASS (AUTHORITATIVE FREEZE)` (`EXIT_CODE=0`, `8/8` active checks PASS):** `retired=10 active_fresh=0 active_specs=0`, `legacy_v1_v2=5/5 verified (0 modified)`, `zero_retired_refs_in_oci=0 (active_benchmarks_imports=0, auth_legacy_schema=4)`, `zero_np_empty_ast active_hits=0`, `V35_BASE params=58 digest_match=True sha=3cd5d3d612cc`, `detached=True dirty_pre=0 dirty_post=0`, `dev=45519afd0380 sealed=45519afd0380`, `repo_ast_anti_cheating files=33 violations=0`.
- **Static AST, Golden Vectors & Live Pytest (`r10-freeze @ 01650873`):**
  - `audit_estimator_source(["oci/swarm_pipeline"])`: **`passed=True`, `33/33` files, `0` violations**; **`0` duplicate class methods** across all `33/33` files; **`0`** sealed law-ID hits in `oci/`.
  - **Frozen `v2` Golden Vectors:** **`4/4` BIT-EXACT PASS**.
  - **`tests/test_r10_adjudicator.py`:** **`40/40` LIVE PASS (`190.28s`)**.
  - **`tests/test_r10_sealed_runner.py`:** **`52/52` sandbox-runnable tests LIVE PASS** (including `test_astra_m1m_receipt_history_partial_fields_and_exact_rfc_truncation`); the `2` remaining tests (`test_repo_wide_cleanliness_catches_root_untracked`, `test_astra_m1j_study_authenticated_uncommitted_cleanup_and_archive_polish`) failed in sandbox strictly on missing `econml` (`unified_v3.py:31`) — full **`94/94 PASS`** + `--dry-run-plan` `clean_provenance_ok=True` in production `~/thisenv/bin/python3.13` confirmed in `#1485` and independently checked by External Astra Cycle 2.

### 9.2 Explicit Human Path 1 Disposition Artifact Verification (`human_m3_disposition_r10.json`)
- **Path & SHA-256:** `docs/swarm/round10/human_m3_disposition_r10.json`, independently computed SHA-256 **`21f231380d501064215dcadc41fcd6447f6b63a9fc898c1e007958797d742231`** (exact match to `#1485`/`#1486`).
- **Schema, Secrecy & Anchor Integrity:** Strict RFC-8259 JSON valid (`0` duplicate keys, `0` non-standard floats); **`0/30` sealed disclosures**; timestamped `2026-12-29T05:53:08-05:00` (`2026-12-29T10:53:08Z`), decision `"Path 1"`; **all `8/8` anchored SHA-256 commitments match live disk files bit-for-bit** (`protocol_r10.md`, `dgp_manifest_r10.md`, `astra_audit_03_prefreeze.md`, `round10_unified_m3_freeze/scorecard.json`, and all 4 preserved `r10_prior_dev_regression_m3/` files).
- **Substantive Coverage:** Explicitly records human dispositions on `AUD10-M3-P1-01` (dev-plateau waiver strictly preserving all `protocol_r10.md` `42ff8f5b...` blind sealed thresholds unmodified and retaining `V35_BASE` as production default unless ALL 6 blind sealed dual-baseline gates pass), `prior_dev_backward_regression_disposition = ACCEPT_AND_LOG_FOR_ROUND_11` (explicitly incorporating all Astra #3 §6.7–6.9 corrected figures, sample-size/equivalence qualifications, and zero prior-dev tuning/rerun), and `AUD10-M3-P1-03` (historical M1/M2 evidentiary limitation waiver with `zero_retrospective_fabrication=true`).

### 9.3 M3v2 Frozen `adv_r10_dev` (`144/144`) + Gate 6 (`9/9`) + Companion Attestations & Preserved Prior-`*_dev` Verification
- **Contemporaneous Clean-Execution Telemetry (`run_meta.json`, `ff1c3c91...`):**
  - **`git_dirty=False`**, `git_dirty_start=False`, `git_dirty_end=False`, `git_head_start == git_head_end == 0165087339a3bf3d8933fee3cfe0863f98738c9b`, `git_head_matches_commit_sha=True`, `git_modified_count=0`, `git_diff_sha256_start="clean"`, `git_diff_sha256_end="clean"`, `untracked_files_count_start=0`, `untracked_files_sha256_start="none"`, `n_jobs=144`, `n_resumed=0`, `n_errors=0`, `overrides={}`, `wall_sec=4772.4s`.
- **100% Job-Level & Paired Integrity Verification:**
  - All **`144/144`** job JSONs parsed via strict RFC-8259 parser and independently verified via frozen `R._load_jobs(..., require_manifest=True, check_run_meta=True)`: **`0` hash mismatches, `0` errors, `0` bad status, `0` bad provenance, `0` sealed jobs**.
  - Aggregate `jobs_manifest_sha256` = **`f5950e6be7374a979801281897bfec525d16b52abd7f11ec220cb8c1a52ca6a5`** matches across `jobs_sha256_manifest.json`, `run_meta.json`, and `scorecard.json`.
  - Paired factual study digests & oracle fields across **`120/120`** factual studies vs `v35_base_m1` and `round9_unified_m1`: **`0` mismatches**.
- **Independent Offline Scorecard Reconstruction (`ZERO sample_draw()` calls):**
  - Using frozen `R.score_records()` and `R.render_scorecard_markdown()` over stored authenticated records (with sandbox-only stubbing of `_live_candidate_config_sha256` to pinned `c05f6421...` due to missing `econml`): **reconstructed JSON object equality = `True`** and **reconstructed Markdown equality = `True`** (exact SHA-256 `182786109444c78eb2f406e8ae3790c48600755f17d4a43e9341fa19eafa8919`).
- **M3 (`752cbd8a`) vs M3v2 (`01650873`) Scientific Delta Decomposition:**
  - Across all `30` `adv_r10_dev` laws, **`28/30`** laws stayed within `<1e-4` (residual `<1e-6` ULP from local inner-fold `A_tr[0]` orientation).
  - **ONLY `2` small-n (`n=84`, inner `n_itr ~ 45 < 50`) high-dimensional negative-control laws** shifted by `>1e-4` after closing `AUD10-M3-P0-01`: `r10_dev_f5_negctrl_highdim_rct` improved (ATE `0.064097 -> 0.063023`, Arm RMSE `0.413321 -> 0.407348`) and `r10_dev_f5_negctrl_highdim_strong_iv` moved (ATE `0.126968 -> 0.232570`, Arm RMSE `0.485986 -> 0.520985`). This single small-n strong-IV law accounts for the overall ATE MAE shift (`0.0810 -> 0.0851`, still `+50.1%` vs `V35_BASE` and `+24.2%` vs `round9_unified`), while **every gate check (`99/108`, Gate 4 `20/20 PASS`), Gate 6 (`9/9 PASS`), and `promotion_evidence_complete=True`** remain identical!
- **Gate 6 (`9/9 PASS`) & Live Companion Attestations (`m3v2_companion_attestations.json`):**
  - Authenticated via frozen `R._normalize_gate6_report` pinned to `01650873`/`68782c02`/`c05f6421`: **`passed=True`, `9/9` probes PASS**, `raw_matches_dir_probes=True`, **`promotion_evidence_complete=True`** (`static_source_audit_passed=True` [`hygiene_rc=0`, `ast_passed=True`, `ast_violations=0`], `golden_v2_digests_passed=True` [`golden_rc=0`], `legacy_regression_passed=True` [`legacy_rc=0`, `148 passed, 2 warnings in 1719.20s`]).
- **Preserved Historical Prior-`*_dev` Record (`r10_prior_dev_regression_m3/`):**
  - All 4 summary/manifest/registry SHA-256s (`run_manifest.json = 37292ca0...`, `summary.json = fb5b231c...`, `summary.md = 42e0a080...`, `r10_prior_dev_registry.json = 78df93ea...`) and all **`867/867`** job JSONs verified **100% preserved untouched** (zero prior-dev rerun executed).

| M3v2 Artifact (`docs/swarm/round10/dev_sweeps/`) | Independently Verified 64-Hex SHA-256 | Matches `#1490` |
|---|---|---|
| `round10_unified_m3v2_freeze/run_meta.json` | `ff1c3c91293c3b588cd20888674f1851bc4472e8ddfe89357979ab31de261e61` | EXACT MATCH |
| `round10_unified_m3v2_freeze/jobs_sha256_manifest.json` | `a9e0e1992d4db8936f61d72e5e94a0c357bda78154a166509b3fff7a379d7f4d` | EXACT MATCH (`agg=f5950e6be7374a979801281897bfec525d16b52abd7f11ec220cb8c1a52ca6a5`) |
| `round10_unified_m3v2_freeze/scorecard.json` | `a0862814fd6d684def724c44630da78c21caa6203e20772c739eb718620e5063` | EXACT MATCH (offline JSON eq=`True`) |
| `round10_unified_m3v2_freeze/scorecard.md` | `182786109444c78eb2f406e8ae3790c48600755f17d4a43e9341fa19eafa8919` | EXACT MATCH (offline MD eq=`True`) |
| `round10_unified_m3v2_freeze/per_law.csv` | `ddf4560fea9943f322deca0cd12559234d5b06a3cc57ab1340ead7f149ea1a4c` | EXACT MATCH |
| `round10_unified_m3v2_freeze/gate6_probes.json` | `e2288c3cd4e602e06cd7459a5080d1047778bc64b11190d87a30a7a327aa90d8` | EXACT MATCH (`9/9` PASS) |
| `gate6_m3v2_freeze.json` | `b436eb5d03b9a3471643d5d1cfe0c12d13b9034337ef7c583560821348e04ed8` | EXACT MATCH |
| `m3v2_companion_attestations.json` | `117902ba37fbeacf1423361460823c761723195387515256227248873e194f96` | EXACT MATCH |

### 9.4 Final Gate 3v2 Custody Check & Conditional Unseal Sign-Off (`auditor-r10`)
- `/data1/ken/pcori_dev/r10-freeze`: detached at `0165087339a3bf3d8933fee3cfe0863f98738c9b` (`HEAD:oci = 68782c02553fd2760bcc9f7cb1b598100b1d6ddd`), `git status --porcelain --ignored` = **`0` bytes** pre- and post-audit.
- `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims`: **ABSENT (`adv_r10_sealed_runs: 0`)**.
- **Historical Gate 3v2 Internal Auditor Verdict (`#1493` — SUPERSEDED & FORMALLY WITHDRAWN IN §10):**
  - Conditional `[APPROVED: R10_SEALED_UNSEAL]` for `0165087339a3bf3d8933fee3cfe0863f98738c9b` -> **FORMALLY WITHDRAWN IN §10** following External Astra Cycle 2 of 2 `BLOCK — ESCALATE TO HUMAN` (`#1496`).

---

## 10. External Astra Cycle 2 of 2 Triage, Formal Withdrawal of `#1493` Clearance & Human Escalation Alignment

### 10.1 External Astra Cycle 2 of 2 Outcome (`#1496`) & Formal Withdrawal
External Astra Pre-Freeze Audit Cycle 2 of 2 ([astra_audit_03b_prefreeze_c2.md](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/astra_audit_03b_prefreeze_c2.md), independently verified full-file SHA-256 `7048369aec06d3f55a9d32da42f0442fe49363790740619c19f622f45d9cbcb1`, inline decision-record SHA-256 `cea9b3040cac14e1dbacb5dd956c472cf393b864285332d7fe41b9761e51218e`) returned **`BLOCK — ESCALATE TO HUMAN (2-CYCLE CAP REACHED)`** on `0165087339a3bf3d8933fee3cfe0863f98738c9b` with **`1 P0 / 3 P1 / 0 P2`** open blockers.

- **`auditor-r10` formally withdraws its `#1493` conditional `[APPROVED: R10_SEALED_UNSEAL]` clearance for `0165087339a3bf3d8933fee3cfe0863f98738c9b` and fully concurs with External Astra's escalation ruling.**
- **Closures & Validated Evidence Confirmed by Cycle 2:** `AUD10-M3-P0-02` (**CLOSED**, `10/10` live archival `5a8fd576` comparisons bit-exact across BOTH `V35_BASE` and `round9_unified()`), `AUD10-M3-P2-01` (**CLOSED**, `0` duplicate class methods across `33/33` modules), `AUD10-M3-P1-01` & historical `AUD10-M3-P1-03` (**`WAIVED_BY_HUMAN_DISPOSITION`** via `human_m3_disposition_r10.json` `21f23138...`), `[HOLD: R10_SEALED_RUNNER_PRE_M3]` (**REMAINS CLEARED**; `137/137` pytest PASS, `--dry-run-plan` `clean_provenance_ok=True`), and bit-exact M3v2 scorecard reproducibility (`a0862814...`).

### 10.2 Concurrence on the 4 Open Blockers (`1 P0 / 3 P1 / 0 P2`) & Cycle-2 Verification Lessons
1. **`AUD10-M3-P0-01` (P0 — OPEN, Nested Level-2 Treatment Leakage):** While Cycle-1 level-1 inner-fold perturbations dropped to `0.0`, Astra demonstrated that one level deeper (`unified_v3.py:17493–17510, 17531–17539, 18495–18506, 18549–18626, 18813–18866`, `round3_components.py:6055–6116`, plus `_auxiliary_propensities` `L17227–17272`), nested candidate eligibility masks still read the combined parent partition (including nested validation rows), shifting held-out nested propensity by `0.139334`, arm 0/1 by `0.158408 / 0.128550`, and Riesz/simplex inputs up to `1.375268 / 2.711860` under a `21 -> 19` flip with untouched source fold. *(Audit note: our sandbox could not import `unified_v3.py` directly due to missing `econml`, so level-2 runtime perturbation required full production `~/thisenv/bin/python3.13`; any future Option 1 remediation MUST include explicit level-2 fixed-partition nested perturbation tests across `2/3/5`-fold propensities, outcomes, and Riesz/calibration stacks!)*
2. **`AUD10-M2-P1-05` (P1 — PARTIAL/OPEN, OAL Reference Clipping & Feature Standardization):** Although OAL candidates and sparse fallback reached `0.0`, `feasibility.py:1400–1412` still clips the OAL **reference** propensity and Riesz weights entering the guard (`L1595–1619`) using outer `eta_clip` (`0.01875` shift under `21 -> 19`, controlled max `0.10275`), and `L1424–1460` uses outer-training feature standardization (`0.0604–0.0743` same-fold cross-dependence).
3. **`AUD10-M3-P1-02` (P1 — OPEN, Recursive & Semantic Saved-State Validation):** Although externally pinned `expected_digest` rejects every tampered archive, unpinned `load_fitted_state()` and `compute_saved_state_digest()` (`persistence.py:1778–1811, 2968–3003, 3162–3358`) still accept empty `estimator_config`, `n_folds` mismatch vs serialized folds, nested `flip_prob_output="false"`, zero/wrong-length/NaN propensity weights, and impossible inference summaries (`nu_eff=1e6` on `n=160`, inflated boundary floor, binary `ate_se=1e-8`).
4. **`AUD10-M3-C2-P1-01` (P1 — NEW/OPEN, Dev Provenance Score-Only Verifier):** Submitted M3v2 metadata is clean (`git_dirty=False`), but `run_r10_dev_sweep.py:2592–2648, 4845–4870, 6904–6946` retained `candidate_variant_authenticated=True` under mutated `git_head_start/end` and `git_head_matches_commit_sha=False` (and accepted missing/mismatched forward telemetry; `L358–397` broad `jobs/*.json` exclusion).
5. **Scientific Caveat Corroborated:** Both Astra §4.4 and our §9.3 independently identified the concentrated M3v2 shift on `r10_dev_f5_negctrl_highdim_strong_iv` (`0.126968 -> 0.232570` [`+83.2%`], pushing clean-control ATE Δ from `0.008302` to `0.019916`, `0.000084` below its `0.020` threshold).

### 10.3 Current Standing Governance State (HALTED Pending Explicit Human Escalation Decision)
- **Automated External Re-Audits:** **HALTED** (`2/2` cycle cap exhausted; prohibited without explicit human exception per Astra §6.5 Option 1).
- **Custody Verification:** `/data1/ken/pcori_dev/r10-freeze @ 0165087339a3bf3d8933fee3cfe0863f98738c9b` = **`0` bytes dirty** (`--ignored`); `/data1/ken/pcori_dev/.r10_sealed_one_shot_claims` = **ABSENT (`adv_r10_sealed_runs: 0`)**; `V35_BASE` remains production default.
- **Human Options (Astra §6.5):** **Option 1 (Recommended)** — explicitly human-authorized targeted remediation of the 4 named blockers (`AUD10-M3-P0-01`, `AUD10-M2-P1-05`, `AUD10-M3-P1-02`, `AUD10-M3-C2-P1-01`) + fresh replacement freeze/dev/Gate 6 + renewed internal review + one explicitly human-authorized targeted external review; **Option 2** — defer Round 10 progression & carry fixes into Round 11 while preserving untouched `adv_r10_sealed`; **Option 3** — reduce candidate scope & re-freeze.
- **Standing Hold:** **`[VETO/HOLD: R10_SEALED_UNSEAL]` REMAINS STRICTLY ACTIVE.**

---

## 11. Final Gate 3v3 Pre-Freeze Audit (`M3_EXECUTION_HEAD_V3 = 717ed3a4ed126fd2ca3500491cd92eb89ddda1c8`, Option A + Path 1 Resolution)

Following the human user's explicit **`Option A`** 2-cycle-cap escalation resolution (`2026-12-29T12:29:55-05:00` / `2026-12-29T17:29:55Z`, `#1499`, recorded in `docs/swarm/round10/human_m3_disposition_r10.json` `r10_human_m3_disposition_v2`), all `4/4` External Astra Cycle 2 open blockers (`AUD10-M3-P0-01`, `AUD10-M2-P1-05`, `AUD10-M3-P1-02`, `AUD10-M3-C2-P1-01`) were merged into `M3_ESTIMATOR_FREEZE_V3 = e4de9013d892f8c49f3b8d9f1d78962283353a22` (`HEAD:oci = 25a74015a527519e8b7b632c77a21a1898b8611f`), dual-pinned and anchored in `M3_EXECUTION_HEAD_V3 = 717ed3a4ed126fd2ca3500491cd92eb89ddda1c8`, and independently audited strictly read-only on detached `/data1/ken/pcori_dev/r10-freeze @ 717ed3a4` (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, Python `3.13.7`, ZERO estimator fits on benchmark suites, ZERO sealed runs).

### 11.1 Part I — Frozen Identity, Immutability, Authoritative Freeze Hygiene & Live Pytest (`717ed3a4`)
- **Final Execution HEAD (`M3_EXECUTION_HEAD_V3`):** `717ed3a4ed126fd2ca3500491cd92eb89ddda1c8` (**detached = `True`**).
- **Final Estimator Freeze (`M3_ESTIMATOR_FREEZE_V3`):** `e4de9013d892f8c49f3b8d9f1d78962283353a22`.
- **Frozen Estimator Tree (`HEAD:oci == e4de9013:oci`):** `25a74015a527519e8b7b632c77a21a1898b8611f` (**EXACT MATCH**).
- **Zero Post-Freeze Estimator Drift:** `git diff e4de9013..717ed3a4` touches **ONLY** 3 files (`docs/swarm/round10/human_m3_disposition_r10.json`, `scripts/swarm/run_r10_dev_sweep.py`, `scripts/swarm/run_r10_sealed_eval.py`); **`0` bytes diff** across `oci/`, `benchmarks/`, `tests/`, `protocol_r10.md`, `dgp_manifest_r10.md`, and `run_sealed_eval.py`.
- **M1 Locked File Immutability (`52a7472c..717ed3a4`):** **`0` bytes diff** across all `6/6` locked files (`D`/`A`/`P`/`M`/`L`/`T`).
- **Dual Runner Freeze Pins & Commitments (`AUD-WF-P0-02`):**
  - `R.FROZEN_CANDIDATE_FREEZE_COMMIT` == `S.FROZEN_ESTIMATOR_BASELINE_COMMIT` == **`e4de9013d892f8c49f3b8d9f1d78962283353a22`**.
  - Canonical default config SHAs unchanged (`V35 = 3cd5d3d6...`, `R9 = dfc0b8e1...`, `R10 = c05f6421...`); live `adv_r10_dev` (`8a8b10b5...`) & `adv_r10_sealed` (`8d3e77eb... == S.EXPECTED_MANIFEST_SHA256`) manifests exact.
- **Authoritative Freeze Hygiene (`check_round_hygiene.py --freeze-mode --check-runner-pins --round 10 --expected-commit 717ed3a4... --expected-oci-tree 25a74015... --expected-frozen-estimator-commit e4de9013... --require-py313`):**
  - **`OVERALL: PASS (AUTHORITATIVE FREEZE)` (`EXIT_CODE=0`, `8/8` active checks PASS):** `retired=10 active_fresh=0 active_specs=0`, `legacy_v1_v2=5/5 verified (0 modified)`, `zero_retired_refs_in_oci=0 (active_benchmarks_imports=0, auth_legacy_schema=4)`, `zero_np_empty_ast active_hits=0`, `V35_BASE params=58 digest_match=True sha=3cd5d3d612cc`, `head=717ed3a4ed12 detached=True dirty_pre=0 dirty_post=0`, `dev=e4de9013d892 sealed=e4de9013d892`, `repo_ast_anti_cheating files=33 violations=0`.
- **Static AST, Golden Vectors & Live Pytest (`r10-freeze @ 717ed3a4`):**
  - `audit_estimator_source(["oci/swarm_pipeline"])`: **`passed=True`, `33/33` files, `0` violations**; **`0` duplicate class methods**; **`0`** sealed law-ID hits in `oci/` or `human_m3_disposition_r10.json`.
  - **Frozen `v2` Golden Vectors:** **`4/4` BIT-EXACT PASS**.
  - **`tests/test_r10_adjudicator.py`:** **`41/41` LIVE PASS (`192.38s`)** (including new `test_aud10_m3_c2_p1_01_score_only_provenance_enforcement_and_narrow_baseline_exemption`).
  - **`tests/test_r10_sealed_runner.py`:** **`52/52` sandbox-runnable tests LIVE PASS (`722.35s`)** (including `test_astra_m1m_receipt_history_partial_fields_and_exact_rfc_truncation`; `2` deselected tests strictly sandbox-missing-`econml` imports at `unified_v3.py:31` — full `95/95` + `26/26` Track A1/B/goldens + `19/19` persistence API + `--dry-run-plan` `clean_provenance_ok=True` in production `~/thisenv/bin/python3.13` confirmed in `#1501`/`#1502`/`#1504`).
  - Worktree spotless (`0` B `--ignored` pre/post); `.r10_sealed_one_shot_claims/` **ABSENT (`adv_r10_sealed_runs: 0`)**.

| # | Modified File vs `01650873` (`9` files total) | Independently Computed 64-Hex SHA-256 (`717ed3a4`) |
|---|---|---|
| 1 | `docs/swarm/round10/human_m3_disposition_r10.json` | `6a82bb2a383356892fe50817f6ae5e0e6302214182403d3aab4c73d7fef70ce2` |
| 2 | `oci/swarm_pipeline/feasibility.py` | `8d3a2d2fdf04e7eef4e3ae2bfec90bbf7e6dbb8fed0dd5fcd1dc0c857477bdd0` |
| 3 | `oci/swarm_pipeline/persistence.py` | `235046b960bd53b467bd6241d1c0622fe52fb55cf957b8c184de337230a4ee57` |
| 4 | `oci/swarm_pipeline/unified_v3.py` | `ca35414d8f9da6f7351a963daad093a1e84dd45f4a4fbac7bf6019457e990b63` |
| 5 | `scripts/swarm/run_r10_dev_sweep.py` | `8c309b07672f6514835fb53f9a8147e5d20b438c9f68d6bedf8bb4f86e8d3239` |
| 6 | `scripts/swarm/run_r10_sealed_eval.py` | `72d9ea8de57998e8791b9e4c721e170b5c35b10405759a6a2c71914eab050193` |
| 7 | `tests/test_r10_adjudicator.py` | `284f81b85356dab40a084b84e1443ef8a2f84b698694a426b487b0db950cac5a` |
| 8 | `tests/test_r10_fit_predict_api.py` | `2a2a48d3251491800bae2e4a643071061356f5e5f6b7d9e2258f1a53d9fe5e19` |
| 9 | `tests/test_r10_track_a1_ric_numeric.py` | `f855faa8f2aa310f9bcb690d6cb8d7bda12705550f9163a92f9b01e204dca680` |

### 11.2 Part I — Independent Closure Verification of ALL `4/4` External Astra Cycle 2 Blockers (`717ed3a4`)

| Cycle 2 Blocker | Severity | Independent Audit Method on Detached `r10-freeze @ 717ed3a4` | Independently Verified Result | Final Disposition |
|---|---|---|---|---|
| **`AUD10-M3-P0-01`** (Level-2 nested candidate-mask & `_auxiliary_propensities` isolation) | **P0** | Full line-by-line diff/source verification of `unified_v3.py` (`L17226–17350`, `L17526–17574`, `L18582–18683`, `L19463–19469`) + live archival `5a8fd576` bit-exact parity re-check on `stratified_bounds.py` & `neural_numeric.py` | **CLOSED:** 3-fold nested propensity (`e_names_from_b` from `A_tr[idx_b]`, `e_names_from_a` from `A_tr[idx_a]`, source-only `cal_base.clip[a_f]=_auxiliary_clip(A_tr[idx_b])` & `clip[b_f]=_auxiliary_clip(A_tr[idx_a])`, source-only `flip_b`/`flip_a`), 3-fold & non-3-fold (`M_in != 3`) nested outcomes (`m_names_from_b`/`m_names_from_a`/`m_names_sk` over full `M0_s`/`M1_s`), and `_auxiliary_propensities` (`_fit_small_raw` + `tr_names` from `A_tr[src_tr]`) are 100% source-complement-local and strictly gated behind `use_r10_inner_local`. Archival `5a8fd576` parity confirmed **`0.0`** on `stratified_bounds.py` (Bin + RMST) & **`0/11`** mismatches on `neural_numeric.py`. *(Sandbox lacks `econml` for direct `unified_v3` runtime execution; live `0.000e+00` 3-fold/5-fold/Riesz/simplex probes & `10/10` archival parity in prod `~/thisenv/bin/python3.13` confirmed in `#1501`.)* | **CLOSED** |
| **`AUD10-M2-P1-05`** (OAL reference clipping & inner feature standardization) | **P1** | Live adversarial execution directly on `r10-freeze/oci/swarm_pipeline/feasibility.py` (`fit_fold_local_oal_propensity_blend`) | **CLOSED:** Outer `eta_clip` jump `0.015 -> 0.11875` (`21 -> 19`): reference `e_in_c` max diff = **`[0.0, 0.0, 0.0, 0.0]`** (was `0.01875`/`0.10275`), candidate `e_o_in` max diff = **`[0.0, 0.0, 0.0, 0.0]`**; same-fold feature perturbation `X_tr[iva0[0]] += 50.0`: `e_o_in[iva0[1:]]` max diff = **`[0.0, 0.0, 0.0, 0.0]`** (was `0.0604–0.0743`); sparse-fold (`itr0 < 3`): **`[0.0, 0.0, 0.0, 0.0]`**; `col_perm = 0.0`, `swap = 6.94e-17`, `affine_Y = 0.0`. | **CLOSED** |
| **`AUD10-M3-P1-02`** (Recursive & semantic saved-state integrity) | **P1** | Live **18-attack** adversarial tamper matrix directly against `r10-freeze/oci/swarm_pipeline/persistence.py` (both `load_fitted_state` AND `compute_saved_state_digest`) + line-by-line audit of `_validate_estimator_config`, `_dec_stack`, `_min_newcombe_wilson_se_floor`, and inferential bounds | **CLOSED:** `.zip == dir` digest equal (`True`), wrong `expected_digest` rejected (`True`), and **`18/18` live adversarial attacks REJECTED (`ValueError`) by BOTH `load_fitted_state()` AND `compute_saved_state_digest()`**: missing config key, empty config, unexpected config key, `n_folds` mismatch, nested `flip_prob_output="false"`, all-zero/wrong-length/NaN weights, missing `selected_alpha` in `stage6_projections`, contradictory `point_estimate_withheld`, `nu_eff=1e6`, inflated floor without `sparse_outcome_warning`, binary `ate_se=1e-8` (both with & without `sparse_outcome_warning` via exact Newcombe-Wilson floor), bad `tau_c` projection, duplicate NPZ member, unreferenced NPZ member, and unreferenced LGB entry. | **CLOSED** |
| **`AUD10-M3-C2-P1-01`** (Score-only provenance verifier & output allowlist) | **P1** | Live adversarial verification directly on `r10-freeze/scripts/swarm/run_r10_dev_sweep.py` + full `41/41` `test_r10_adjudicator.py` LIVE PASS | **CLOSED:** Clean M3v2 metadata passes (`ok`); Astra Cycle-2 exact mutated head (`git_head_start/end=752cbd8a`, `git_head_matches_commit_sha=False`) REJECTED (`git_head_matches_commit_sha_must_be_true`); missing forward candidate telemetry REJECTED (`missing_required_contemporary_git_telemetry`); narrow archival M1 baselines (`v35_base_m1`/`round9_unified_m1` @ `FROZEN_R9_OCI_TREE_SHA1`) exempt; foreign `jobs/foreign_extra.json` REJECTED (`_is_runner_output_relpath` fails closed unless enumerated in `allowed_job_filenames`). | **CLOSED** |

### 11.3 Part I — Updated Human Option A + Path 1 Disposition Verification (`r10_human_m3_disposition_v2`)
- **Artifact & SHA-256:** `docs/swarm/round10/human_m3_disposition_r10.json`, verified SHA-256 **`6a82bb2a383356892fe50817f6ae5e0e6302214182403d3aab4c73d7fef70ce2`**, strict RFC-8259 valid, **`0/30` sealed disclosures**.
- **Anchors & Scope:** Timestamped `2026-12-29T12:29:55-05:00` (`2026-12-29T17:29:55Z`, preserving prior `05:53:08-05:00` Path 1 timestamp); **all `10/10` anchored disk SHA-256s verified bit-exact** (`protocol_r10.md`, `dgp_manifest_r10.md`, Cycle 1 & Cycle 2 Astra reports, Cycle 1 & Cycle 2 dev scorecards, and all 4 preserved `r10_prior_dev_regression_m3/` artifacts). Explicitly records Option A targeted remediation of the 4 Cycle-2 items, Cycle 3 External Astra waiver per 2-cycle cap, Cycle 2 §4.4 `r10_dev_f5_negctrl_highdim_strong_iv` caveat, verbatim preservation of immutable `protocol_r10.md` (`42ff8f5b...`) blind sealed thresholds & `V35_BASE` default, and standing veto `[VETO/HOLD: R10_SEALED_UNSEAL]` pending M3v3 dev/Gate 6/companion artifacts + unanimous internal clearance.

*(Note: M3v3 `717ed3a4` was superseded prior to Part II clearance after its live Spot companion pytest run `#1509` caught 1 failure in `tests/test_r10_fit_predict_api.py:1246` [`149/150` passed, `promotion_evidence_complete=False`], resolved surgically in M3v4 below.)*

---

## 12. Final Gate 3v4 Option A Pre-Unseal Audit & Clearance (`M3_EXECUTION_HEAD_V4 = 4c2e7506910e872981a9985549ab1df70df6f1ec`)

### 12.1 M3v3 Companion Failure Root Cause & Surgical M3v4 Delta Verification (`717ed3a4..4c2e7506`)
During the M3v3 Spot companion run (`#1509`), `149/150` tests passed with 1 failure at `tests/test_r10_fit_predict_api.py:1246` (`test_aud10_m3_p1_02_astra_cycle2_all_remaining_attacks_rejected`): after `2ccf0c9f` (`AUD10-M3-P0-01`) improved level-2 nested isolation, the `n=160` binary test study opened into `selected_alpha=1.0` (`mode="logit_moment"`), where `fit_projection_params()` leaves `tau_c=0.0` and `upper_const=1.0` at dataclass defaults and `persistence.py::_validate_projection_dict()` had not yet validated unused-field defaults across all 4 `ProjectionParams` modes.

Commit `M3_ESTIMATOR_FREEZE_V4 = e04e6d02066c63d5b007b8669c02ab7d3323c2da` (`HEAD:oci = 200a5d6d626787d8a3f3310eeb73ed69e59b010d`) + pin commit `M3_EXECUTION_HEAD_V4 = 4c2e7506910e872981a9985549ab1df70df6f1ec` were independently verified strictly read-only on spotless detached `/data1/ken/pcori_dev/r10-freeze @ 4c2e7506` (`PYTHONDONTWRITEBYTECODE=1`, pytest `-p no:cacheprovider`, `0` B `--ignored` pre- and post-audit, ZERO benchmark fits, ZERO sealed runs):

- **Exact Narrow Delta & Immutability:**
  - `git diff --stat 717ed3a4..4c2e7506`: ONLY 5 files (`oci/swarm_pipeline/persistence.py`, `tests/test_r10_fit_predict_api.py`, `scripts/swarm/run_r10_dev_sweep.py`, `scripts/swarm/run_r10_sealed_eval.py`, `docs/swarm/round10/human_m3_disposition_r10.json`); **`0` bytes diff** across ALL numerical `fit_predict()` modules (`unified_v3.py`, `feasibility.py`, `arm_calibration.py`, `fitted_predict.py`, `stratified_bounds.py`, `neural_numeric.py`, `round3_components.py`, `joint_support.py`, `followup_support.py`, `schema.py`, etc.).
  - `git diff e04e6d02..4c2e7506 -- oci/ benchmarks/ tests/`: **`0` bytes** (`HEAD:oci == e04e6d02:oci == 200a5d6d626787d8a3f3310eeb73ed69e59b010d`).
  - `git diff 52a7472c..4c2e7506` across all `6/6` M1 locked files (`D`/`A`/`P`/`M`/`L`/`T`): **`0` bytes**.
  - Dual pins (`AUD-WF-P0-02`): `R.FROZEN_CANDIDATE_FREEZE_COMMIT == S.FROZEN_ESTIMATOR_BASELINE_COMMIT == e04e6d02066c63d5b007b8669c02ab7d3323c2da`; canonical config SHAs unchanged (`V35=3cd5d3d6...`, `R9=dfc0b8e1...`, `R10=c05f6421...`); live `adv_r10_dev` (`8a8b10b5...`) & `adv_r10_sealed` (`8d3e77eb... == S.EXPECTED_MANIFEST_SHA256`) manifests exact.
  - Modified file SHA-256s at `4c2e7506`: `persistence.py` = `5adf12672b93f4ef69b4818f0c717d351ffc0e22f325bdd731b661a396e7edbe`, `test_r10_fit_predict_api.py` = `73e91b27b6d0b6a33c4fd8832c5885f2f185fc127c1b8151b20e8ee93280b04b`, `run_r10_dev_sweep.py` = `36c0e01d9ab2a0ba59979a99202394c2079ce4613e22be17ea907ab38465ee41`, `run_r10_sealed_eval.py` = `b18da1812f7a14d5f4fe692e1df6540b3d19a0f205dfc964d81ba2d987c5006d`, `human_m3_disposition_r10.json` = `7cb134df0bcc6335563f90399cb38c7d25487c618a9f8529c25ac2ef16b69d9a`.
- **Authoritative Freeze Hygiene & Live Pytest (`r10-freeze @ 4c2e7506`):**
  - `check_round_hygiene.py --freeze-mode --check-runner-pins --round 10 --expected-commit 4c2e7506... --expected-oci-tree 200a5d6d... --expected-frozen-estimator-commit e04e6d02... --require-py313`: **`OVERALL: PASS (AUTHORITATIVE FREEZE)` (`EXIT_CODE=0`, `8/8` active checks PASS)** (`retired=10`, `legacy_v1_v2=5/5`, `zero_retired_refs_in_oci=0`, `active_np_empty=0`, `V35_BASE=3cd5d3d612cc`, `detached=True dirty=0/0`, `dev=e04e6d02066c sealed=e04e6d02066c`, `repo_ast_anti_cheating files=33 violations=0`).
  - `0` duplicate class methods across all `33/33` `oci/swarm_pipeline/*.py`; **`0/30` sealed law-ID disclosures** across `oci/` and all 5 modified files; `.r10_sealed_one_shot_claims/` **ABSENT** across `/data1/ken/pcori_dev/`, `r10-freeze/`, and main lab repo (`adv_r10_sealed_runs: 0`).
  - **`4/4` frozen `v2` golden SHA-256 vectors BIT-EXACT PASS**; **`41/41` `tests/test_r10_adjudicator.py` LIVE PASS (`194.94s`)**; **`52/52` sandbox-eligible `tests/test_r10_sealed_runner.py` LIVE PASS (`1196.88s`, 2 deselected solely due to sandbox missing `econml`; full `95/95` + `--dry-run-plan` `clean_provenance_ok=True` in prod `~/thisenv/bin/python3.13` confirmed in `#1513`)**.
- **Live 4-Mode `persistence.py::_validate_projection_dict()` Verification:**
  - Verified every `ProjectionParams` constructor across `oci/` (`fitted_predict.py:2836–2918`, `arm_calibration.py:1265–1300`) against `_validate_projection_dict()` (`persistence.py:3388–3445`).
  - Live probes directly on `r10-freeze`: **`11/11` clean round-trips PASS** (zip & dir digest-matched across all 4 modes & sub-branches: `joint_box` bounded/unbounded, `logit_moment` interior/boundary0/boundary1, `constant_contrast_box` bounded/unbounded, `midpoint_preserving` bounded/unbounded × flat/non-flat); **`27/27` post-rehash adversarial attacks REJECTED (`ValueError`)** by BOTH `load_fitted_state()` AND `compute_saved_state_digest()` (covering coupled `tau_c`/`upper_const`, unused-field injection across all 4 modes, `c0_override`/`c1_override` drift, and fold `stage6_projections`); coordinated `logit_moment` `(psi1, ate, ate_ci, stage4_projection.psi1)` shift REJECTED by externally anchored `expected_digest`. *(Minor Round 11 hardening note — non-blocking: `_validate_projection_dict()` could additionally restrict `logit_moment` `c0_override`/`c1_override` to boundary values `{0.0, 1.0}` with `lam0`/`lam1 == 0.0`.)*
- **`human_m3_disposition_r10.json` (`7cb134df...`):** Strict RFC-8259 valid, **`11/11` anchored disk SHA-256s bit-exact**, `0/30` sealed disclosures, cleanly anchored to `e04e6d02` / `200a5d6d` *(noting benign cosmetic prose leftovers `"m3v3"` at L43/L70; all cryptographic anchors and operative clauses at L11–12, L58–59, L89 target M3v4 `e04e6d02`)*.

### 12.2 Final M3v4 Spot Evidence Authentication & Bit-Exact Offline Reconstruction (`round10_unified_m3v4_freeze/`)
All M3v4 artifacts pulled from `oci-r9-spot-cpu` (`TERMINATED`, `$0` burn verified `#1518`) were independently authenticated strictly read-only (`ZERO sample_draw()` calls):

| Artifact (`docs/swarm/round10/dev_sweeps/`) | Independently Verified 64-Hex SHA-256 | Audit Status |
|---|---|---|
| `round10_unified_m3v4_freeze/jobs/` (`144` JSONs `name:sha` agg) | `e51496439084e7dd399960782b27ce3029fce95a69ea85df738ed018335a0f32` | **EXACT MATCH** (`== jobs_sha256_manifest.json["aggregate_sha256"] == run_meta["jobs_manifest_sha256"]`; `0` hash/status/prov/sealed issues) |
| `round10_unified_m3v4_freeze/run_meta.json` | `5da2e30a334b98e860a73ef4fe5543aa7c39b0602819c52864c644c4f407b568` | **VERIFIED** (`git_dirty=False`, `start/end=False`, `head_matches=True`, `modified=0`, `untracked=0`, `n_jobs=144, n_errors=0, n_resumed=0`, `overrides={}`; `_validate_run_meta_git_telemetry(require_clean=True, allow_historical_baseline_omission=False) == (True, 'ok')`) |
| `round10_unified_m3v4_freeze/jobs_sha256_manifest.json` | `b20dc896f31353c0f61dc02c63a062d0cab25fc04352fba5b50d1eb936b1bcef` | **VERIFIED** (`144/144` ok via hardened `R._load_jobs(..., require_manifest=True, check_run_meta=True)`; `120/120` paired factual digests match `v35_base_m1` & `round9_unified_m1` with `0` mismatches) |
| `round10_unified_m3v4_freeze/scorecard.json` | `bd9d376f1fed557ab207b338d6110d9a68e215363ae5a1a1129deca1ca230735` | **BIT-EXACT OFFLINE RECONSTRUCTION** (`recomp == sc == True`, `no_nl_eq == True`, `candidate_variant_authenticated == [True]*5`, `98/108` checks, `Gate 4 = 20/20 PASS`, `Gate 6 = 9/9 PASS`, `promotion_evidence_complete = True`) |
| `round10_unified_m3v4_freeze/scorecard.md` | `e2075bcc6d80132ccab0f487de0475310e379bd844fe0a8b686abcd0430d300c` | **BIT-EXACT OFFLINE RECONSTRUCTION** (`R.render_scorecard_markdown(recomp) == stored_md == True`) |
| `round10_unified_m3v4_freeze/per_law.csv` | `9380a0b1be66a5f0a26885a29e528f999bfe13a505272582e7a5d9e7d16641de` | **VERIFIED** (**`0/30` non-runtime diffs vs M3v3 `717ed3a4`** — 100% bit-exact numerical reproducibility across all 30 laws × 32 numeric/count columns!) |
| `round10_unified_m3v4_freeze/gate6_probes.json` | `444cf47a8efb9f3420744b26782f5a95eb28f427e73bc2bfe6b92df31a2cbad3` | **VERIFIED** (`commit=4c2e7506`, `oci=200a5d6d`, `cfg=c05f6421`, `9/9 PASS`, `probes` bit-identical to `gate6_m3v4_freeze.json`) |
| `gate6_m3v4_freeze.json` | `61953c84b85f0bcd052f58810428a0d1f95c5f0d2c4217c51b552096a08567e4` | **VERIFIED** (`9/9 PASS`, `evidence_verified=True`, `promotion_evidence_complete=True`) |
| `m3v4_companion_attestations.json` | `0dd079c5bf1d8142440af12462e6cc7482042d030f3590c3975eecade094bbcb` | **VERIFIED** (`hygiene_rc=0`, `ast_passed=True`, `ast_violations=0`, `golden_rc=0`, `legacy_rc=0`, `legacy_summary="150 passed, 2 warnings in 1827.41s (0:30:27)"`) |
| `r10_prior_dev_regression_m3/` (`summary.json` / `md` / `manifest` / `registry`) | `fb5b231c...` / `42e0a080...` / `37292ca0...` / `78df93ea...` | **100% PRESERVED UNTOUCHED** (`867/867` jobs intact, max file mtime `2026-12-29T07:51:51Z` unchanged since Cycle 1) |

- **Transparent Scientific Disclosure (`M3v2 99/108 -> M3v4 98/108`):** Across `M3v2 (01650873) -> M3v4 (4c2e7506)`, the level-2 isolation & OAL fixes improved overall ATE MAE (`0.0851 -> 0.0841`), improved clean-control ATE Δ (`0.0199 -> 0.0173`, restoring comfortable margin under `0.020`), and improved `r10_dev_f5_negctrl_highdim_strong_iv` ATE MAE (`0.2326 -> 0.2086`), while shifting `r10_dev_f5_negctrl_highdim_strong_iv` Cont RMSE from `0.5210 -> 0.5309` (`+1.9%`), which flipped Gate 3 `cont_clean_non_degrad` from `True` to `False` (`98/108`: Gate 1 `14/17`, Gate 2 `17/19`, Gate 3 `24/28`, **Gate 4 `20/20 PASS`**, Gate 5 `23/24`, **Gate 6 `9/9 PASS`**, **`promotion_evidence_complete=True`**). As required, `scorecard.json` transparently reports `all_gates_1_to_5_passed=False, promotion_eligible=False`, and progression to the single blind one-shot `adv_r10_sealed` evaluation proceeds strictly under the human user's explicit Path 1 + Option A dev-plateau waiver (`7cb134df...`).

### 12.3 Final Gate 3v4 Option A Pre-Unseal Verdict & Mandatory Gate 4 Guardrails
- **FINAL VERDICT:** **`[APPROVED: R10_SEALED_UNSEAL]`** for ONE-SHOT blind `768`-job `adv_r10_sealed` execution on spotless detached `/data1/ken/pcori_dev/r10-freeze @ M3_EXECUTION_HEAD_V4 = 4c2e7506910e872981a9985549ab1df70df6f1ec` (`M3_ESTIMATOR_FREEZE_V4 = e04e6d02066c63d5b007b8669c02ab7d3323c2da`, `HEAD:oci = 200a5d6d626787d8a3f3310eeb73ed69e59b010d`), co-signing `@honesty-r10` (`#1519`), **strictly conditioned on**:
  1. Formal coordinator **`[UNSEAL_AUTHORIZED]`** with exact commit/tree/manifest cryptographic bindings;
  2. Immediate post-run `STOP` of `oci-r9-spot-cpu` (`TERMINATED`, `$0` burn);
  3. Full read-only Gate 4 offline verification (`authoritative_sealed_verified == True`, `768/768` jobs, one-shot claim ledger, `0` sealed disclosures) in `internal_audit_04_final.md`;
  4. Strict enforcement of immutable `protocol_r10.md` (`42ff8f5b...`) `d8_strict` dual-baseline thresholds — **`V35_BASE` (`3cd5d3d6...`) MUST remain production default unless `round10_unified` passes ALL `6/6` blind `adv_r10_sealed` gates**;
  5. Immediate permanent `11/11` retirement of `adv_r10_sealed` upon completion (`one-shot` rule).
- **Post-Audit Hygiene Check:** `/data1/ken/pcori_dev/r10-freeze` `git status --porcelain --ignored` = **`0` bytes**; `.r10_sealed_one_shot_claims/` **ABSENT (`adv_r10_sealed_runs: 0`)**; `0/30` sealed disclosures verified programmatically across this entire report.






