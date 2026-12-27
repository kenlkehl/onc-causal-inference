# Round 9 Milestone 4 Post-Sealed-Eval Final Internal Audit (`internal_audit_04_final.md`)

- **Auditor:** `auditor-r9` (Strict Read-Only on `oci/`, `benchmarks/`, `scripts/`, `tests/`, `/data1/ken/pcori_dev/r9-freeze`, and `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round9/sealed_eval/`)
- **Audit Date:** 2026-12-27
- **Audited Final Archival Commit:** `0e20797a5919577cf541fa7bff753a1127979a80` (`r9-freeze` 100% spotless: `git status --porcelain --ignored` empty pre- and post-audit)
- **Full M4 Commit Chain Audited:**
  - Pre-Unseal Unanimous Gate 3 Launch Commit (`M4_LAUNCH_SHA`): `26c2d8437231af92ce5bf84ca20bee6c65cbed05` (frozen estimator tree `de812e63c16080665e4b991f292b1c42bdcb970b`)
  - USER Option-B `+1/-0` Line Serialization Hotfix (`M4_HOTFIX_SHA`): `a60fe84f71a66e5581fe03088a47fbcee301eba6`
  - Permanent `adv_r9_sealed` Retirement Commit: `b6de1036df69bfaebececc9579dff288b0ac26b0`
  - Final Archival Commit: `0e20797a5919577cf541fa7bff753a1127979a80`
- **Final Audit & Governance Verdict:**
  - **Custody, Immutability, Dual Verification & Permanent Retirement:** **`[APPROVED: M4_FINAL_INTERNAL_AUDIT]`** — all 5 USER Option-B guardrails (`#1209`/`#1210`) honored 100%, `18/18` pinned SHA-256s verified verbatim, `424/424` immutable `26c2d843` `.npz` files byte-identical, `224/224` `round9_unified` `.npz` files independently pass strict `v3` digest round-trip on unmodified `schema.py`, BOTH `d8_strict` scorecards independently reproduced with `0` numerical/gate diffs (`tol=1e-12`), `adv_r9_sealed` permanently retired (`10/10` suites locked across both runners), `adv_r9_prose_sealed_runs: 0`, and `oci-r9-spot-cpu` STOPPED (`$0` idle burn).
  - **Scientific Promotion Ruling:** **`DO NOT PROMOTE round9_unified AS DEFAULT`** — keep `V35_BASE` as default. On genuinely blind `adv_r9_sealed` (`d8_strict` unchanged), `round9_unified` passes **Gate 6 (`9/9`)** and **FAILS Gates 1–5 (`1/6` PASS)** across BOTH Record 1 (`424/432` unmodified frozen `26c2d843`) and Record 2 (`432/432` USER Option-B 2-commit hotfix addendum).

---

## 1. Independent Git, Diff, Retirement, Hygiene & Pytest Verification (`r9-freeze @ 0e20797a`)

| Audit Check | Scope & Method | Observed Result | Status |
|---|---|---|---|
| **Worktree Spotlessness** | `git -C /data1/ken/pcori_dev/r9-freeze status --porcelain --ignored` pre- & post-audit (`PYTHONDONTWRITEBYTECODE=1`) | **EMPTY** pre- and post-audit (`HEAD == 0e20797a5919577cf541fa7bff753a1127979a80`) | **PASS** |
| **Option-B Hotfix Diff Purity (`26c2d843..a60fe84f`)** | Literal `git diff 26c2d843..a60fe84f -- oci/` and `--stat` | Strictly **`+1/-0` line** at `oci/swarm_pipeline/round3_components.py:4648` (`"streams": ["pool_surv", "arm_mkl_mart", "arm_l1_t88", "arm_lgb_t88"],` inside write-only inactive `empty_out["lrt_diag"]`, `active=False`) + `tests/test_r9_adjudicator.py` (`+153` `0.0`-ULP regression test). **`0` bytes** on `schema.py`, `unified_v3.py`, `arm_calibration.py`, `benchmarks/`, `docs/`, `scripts/` | **PASS** |
| **Retirement Diff Purity (`a60fe84f..b6de1036`)** | Literal `git diff --stat a60fe84f..b6de1036` | Strictly `scripts/swarm/run_sealed_eval.py` (`7 +-`) + `tests/test_r9_sealed_runner.py` (`103 +, 48 -`); **`0` bytes** on `oci/`, `benchmarks/`, `docs/` | **PASS** |
| **Protected Spec & Retired Benchmark Immutability** | `git diff 26c2d843..0e20797a` on `protocol_r9.md`, `adversarial_healthcare_r9_dgps.py`, `dgp_manifest_r9.md`, `verify_round8.py` | **`0` bytes** (`d8_strict` thresholds, `adv_r9_sealed` generator, and Round 8 verifier 100% untouched) | **PASS** |
| **Permanent `10/10` Retirement Live Enforcement** | Live Python import of `r9-freeze @ 0e20797a` `run_sealed_eval.py` & `run_r9_sealed_eval.py` | `"adv_r9_sealed" in RETIRED_CONSUMED_SEALED_SUITES` (`10/10`: R1..R9 + Power); `ACTIVE_FRESH_SEALED_SUITES == frozenset()`; live refusal verified on `run_r9_sealed_eval(fresh)`, `run_r9_sealed_eval(resume=True)`, and `run_sealed_eval.run_laws_shard("adv_r9_sealed", [], allow_retired_regression_only=True)` | **PASS** |
| **Static AST & Hygiene (`0e20797a`)** | `audit_estimator_source` across `36`-file estimator perimeter + active `np.empty(` scan | `passed=True`, `files_checked=36`, **`0` violations**, **`0` active `np.empty(`** | **PASS** |
| **Prose Sealed & Retired Suite Isolation** | Full tree scan across `r9-freeze` & main repo for `*prose_sealed*`; zero fits on R1..R8/Power | **`adv_r9_prose_sealed_runs: 0`** (`0` unexpected artifacts; zero retired-suite fits) | **PASS** |
| **Independent Post-Retirement Pytest (`0e20797a`)** | `pytest -p no:cacheprovider -q tests/test_r9_sealed_runner.py tests/test_r9_adjudicator.py tests/test_round8_guard.py tests/test_round7_guard.py` | **`59/59 PASSED`** (`52.80s`: `15/15` sealed runner incl. permanent retirement + `20/20` adjudicator incl. `0.0`-ULP `streams` hotfix test + `13/13` R8 guard + `11/11` R7 guard) | **PASS** |

---

## 2. Independent Cryptographic Custody, Immutability & Offline Oracle-Rescore Verification

### 2.1 Verified SHA-256 Registry (`18/18` Exact Match + Strict RFC-8259 JSON PASS)
All `18/18` archived artifacts were independently hashed from disk and every `.json` file passed strict RFC-8259 serialization (`allow_nan=False`):
- **Immutable Primary `26c2d843` Archive (`docs/swarm/round9/sealed_eval/adv_r9_sealed_m4/` — `0` `scorecard*`/`per_law*` files present; `status="interrupted"`, `scoring_locked_utc=null`):**
  - `emission_commitments.jsonl`: `2e38303c3840f8b3f148280fc897a1e9072ec5e5f52130034785961fa11d4983`
  - `one_shot_execution_claim.json`: `2e00f4343b0b58e85953689ad38c2919738455d14468dd85872da8b17284c258`
  - `external_claim_archive/.r9_sealed_one_shot_claims/adv_r9_sealed.claim.json`: `2e00f4343b0b58e85953689ad38c2919738455d14468dd85872da8b17284c258` *(byte-identical to claim receipt)*
  - `external_claim_archive/.r9_sealed_one_shot_claims/adv_r9_sealed.completed_jobs.jsonl`: `6719016a38117a1698795d2096f550efbb02bcda68d1fdac3f7e302d2d26cf84`
  - `run_meta.json`: `b99f88b34f654efb5d1000398a1ab68049f258cc192bc357509485c3de7bf113`
  - `frozen_text_controls.json`: `51ce6d3b88e6ea509bdde0f770bc2d3e58261370d460adef656033de32e0daa6`
  - `gate6_probes.json`: `4d9e56deef08d4672ae96c15ebe3fbad748ae2b52691ffc55cc9896e035ac143`
- **Record 1 — Unmodified Frozen `26c2d843` (`424/432`, `docs/swarm/round9/sealed_eval/adv_r9_sealed_m4_scored_frozen_424/`):**
  - `scorecard_d8_strict_frozen_424.json`: `d46843b62da25ce6b90dc8a00deecb585d37c19bbd71e94ce5fa26d7f2529ce4`
  - `scorecard_d8_strict_frozen_424.md`: `e8a9b090a69828c72c4cfba795bf741c2e00e634ea2a142c5285c71e5e0c7c4a`
  - `per_law_d8_strict_frozen_424.csv`: `9c96b4f7c26dea36d99115587420eba6e9c6124590aef02c69da392a40952053`
  - `verification_report_frozen_424.json`: `41b78513691fe2b25cc49a6271c90aa76d8ee8a04d39215edcf2c3b7cfccb958`
- **Record 2 — USER Option-B 2-Commit Hotfix Addendum (`432/432`, `docs/swarm/round9/sealed_eval/adv_r9_sealed_m4_hotfix_addendum/`):**
  - `hotfix_8draws_only/hotfix_emission_commitments.jsonl`: `d93bb8a96a4c2cf7e8a80d78aabd437518fe85dac75764f2b3434b6b92951a38`
  - `hotfix_8draws_only/hotfix_run_meta.json`: `ef5605f29a19786d4b8e51eecc8834815aaca9831a00c4940559f05c3ad596e5`
  - `emission_commitments_432_two_commit.jsonl`: `27c72c7981a0f8da54f829c064098bbc7d57fb9f1c5bc3a144e2e107e9dd0a88`
  - `scorecard_d8_strict.json`: `b3b82aa92b746ff9e301259069aa70823b4aa56b903b84b1d10a4754fee9d8f2`
  - `scorecard_d8_strict.md`: `5f4d0417af345228b770129391296cd678a3218c0d378a3be701d394312ed6d2`
  - `per_law_d8_strict.csv`: `1a20176e85635fa5dc0fe78e5360ed4fea24e739ca5fc69372efaa2ed2f2b41f`
  - `verification_report_hotfix_432.json`: `6182b5e956d299e96bbed30c4cd562f434f012694273e7954f5d6c40bd2ef9e8`

### 2.2 Full `424 + 8 = 432` Reconciliation, Strict-`v3` NPZ Round-Trip & Dual `d8_strict` Recomputation
- **Exact Canonical 432-Job Roster & Zero Mutation of Committed `26c2d843` Predictions:** Independently verified all `424/424` `.npz` files in `adv_r9_sealed_m4/predictions/` against `emission_commitments.jsonl` (`git_head == 26c2d843...`, `0` mismatches) AND verified **byte-for-byte SHA-256 identity (`0` diffs)** against their copies in `adv_r9_sealed_m4_hotfix_addendum/predictions/`. Verified all `8/8` `.npz` files in `hotfix_8draws_only/predictions/` against `hotfix_emission_commitments.jsonl` (`git_head == a60fe84f...`, `0` overlap with the `424`, exact match to `adv_r9_sealed_m4_hotfix_addendum/predictions/`). The disjoint union `424 + 8` equals the exact canonical `432`-job `adv_r9_sealed` roster (`208` `round9_unified` factual + `16` paired numeric ablation controls + `208` `v35_base` factual) and matches `emission_commitments_432_two_commit.jsonl` (`424 @ 26c2d843` + `8 @ a60fe84f`).
- **Direct Strict-`v3` NPZ Digest Round-Trip (`224/224`):** Independently loaded every `round9_unified` `.npz` (`216` @ `26c2d843` + `8` @ `a60fe84f`) via `run_r9_sealed_eval.load_r9_prediction_npz` and recomputed `pred.digest(study_id, "round9_unified", version="v3", strict=True)` against unmodified `schema.py` (`r9-freeze @ 0e20797a`): **`224/224` EXACT MATCH** with both `prediction_artifact.prediction_digest` and `validation.digest_sha256`.
- **Gate 6 Authentication:** Hardened `run_r9_dev_sweep._load_gate6_json(gate6_probes.json, expected_commit_sha="26c2d843...", expected_variant="round9_unified")` returned **`passed=True`, `9/9`, `roster_verified=True`, `evidence_verified=True`** (`4d9e56de...`, identical across both archives).
- **Independent Dual `d8_strict` Scorecard Recomputation (`0` Diffs):**
  - **Record 1 (`424/432` unmodified frozen `26c2d843`, `216` OK + `8` serialization errors):** `run_r9_dev_sweep.score_records(..., threshold_profile="d8_strict")` reproduced `scorecard_d8_strict_frozen_424.json["gates"]` with **`0` diffs (`tol=1e-12`)**. Honesty flags verified: `authoritative_sealed_verified == False` (`n_errors=8`), `oracle_rescore_verified_424 == True`, `r9_strict_v3_verified == 216`, `text_controls_oracle_authenticated == True`.
  - **Record 2 (`432/432` Option-B 2-commit hotfix addendum):** Raw on-disk candidate JSONs verified as exact `216 @ 26c2d843` + `8 @ a60fe84f` (and live `P1-03D` single-commit guard in `score_records` properly raised `ValueError: Mixed or missing candidate commit_sha` when passed raw mixed records!). In-memory commit normalization strictly for numerical reproduction matched `scorecard_d8_strict.json["gates"]` with **`0` diffs (`tol=1e-12`)**. Honesty flags verified: `two_commit_hotfix_addendum == True`, `single_commit_authoritative_sealed_verified == False`, `oracle_rescore_verified == True`, `r9_strict_v3_verified == 224`, `text_controls_oracle_authenticated == True`.

---

## 3. Independently Verified Blind `adv_r9_sealed` Verdicts & Failure-Mode Root Causes

| Gate (`d8_strict` Unchanged) | Record 1 (`424/432` Frozen `26c2d843`) | Record 2 (`432/432` 2-Commit Hotfix) | Independently Confirmed Root-Cause Drivers |
|---|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | **`FAIL`** | **`FAIL`** | Global ATE MAE improved (`+21.2%` R1 / `+19.0%` R2 vs `V35_BASE`, overall Cov `0.899` / `0.904`), but failed `f4_per_law_bias`, `f4_pooled_rms`, `f4_ci_coverage` (`8/8` draws of `f4_ric_note_lab_null_bin` had `ci_covers=False`, orthogonal cross-modal confounding) |
| **Gate 2 (CATE / Gating)** | **`FAIL`** | **`FAIL`** | `pehe_rel_gain` (`+9.8%` vs `+10.0%` threshold) & `cate_cond_slope` (`1.386`) |
| **Gate 3 (Arms / Calib)** | **`FAIL`** | **`FAIL`** | Failed `bin_ece` (`0.0752`), `bin_marginal_bias`, `cont_bias` (`0.0642`), `hard_coherence_and_domain_100pct`, plus `rmst_slope_and_0_degen` in Record 2 (`4` degenerate arms on the `n=44` small-$n$ RMST law `d0, d2, d3, d5` where `slope0=None` under constant KM fallback; `0` degenerate arms across all `48/48` regular-$n$ RMST draws). **Crucial diagnostic:** **`0/167` (`0.0%`) released identifiable draws violated `hard_coherence_ok`, `arm_coherence_ok`, `ctx_coherence_ok`, or `domain_ok` (`167/167 = 100.0%` PASS)** — `hard_coherence_and_domain_100pct` failed solely because `1/168` identifiable draw falsely abstained (`167 != 168`) |
| **Gate 4 (Abstention / Bounds)** | **`FAIL`** | **`FAIL`** | `1/168` false ATE abstention (`negative_control` `f5_negctrl_highdim_strong_iv`, continuous `d3`, `collapsed_ess_infeasible`), `1` `regime_a_strat_violation` (`infeasibility_trap` `f5_ess_collapse`, binary `d5`, routed to `treatment_positivity_violation`), and `rmst_followup_wall` low detection recall (`2/8`), failing wall sharpness/localization checks despite `26/26 (100%)` Manski CI and `10/10 (100%)` Strat CI containment |
| **Gate 5 (6-Stream / Numeric)** | **`FAIL`** | **`FAIL`** | F2 whole-modality missingness & capture-shift passed strongly (`+20.4%` ATE / `+19.0%` arm / `1.000` CapRec / `0.0000` FPR), but F3 numeric ablations failed (`f3_ate_gain`, `f3_numeric_digit_blind_{arm,pehe}`, `f3_numeric_value_rand_{arm,pehe}`) |
| **Gate 6 (Invariance + Probe 6)** | **`PASS` (`9/9`)** | **`PASS` (`9/9`)** | All 9 mandatory probes verified (`roster_verified=True`, `evidence_verified=True`) |

### Round 10 Engineering & Harness Hygiene Notes (Non-Blocking for Round 9 Archival)
1. **`scripts/swarm/run_r9_dev_sweep.py:2831` (`score_records`):** Raises `KeyError: 'decision'` when passed raw `status == "error"` job records directly; should handle errored records gracefully in Round 10 rather than requiring caller-side pre-filtering.
2. **`scripts/swarm/run_r9_sealed_eval.py:3164`:** Compares single-file `tokenizer.json` SHA-256 (`9355eae8...`) against combined `tokenizer.json+tokenizer_config.json` SHA-256 (`34a7a2a4...`); harmonize both to the identical digest definition in Round 10.
3. **Round 9 Category B Backlog (per USER `#1185`):** Carry forward Astra Audit #2f Category B items (`P1-02F`, `P2-01F..02F`, `P2-04F..06F`) cleanly into Round 10 alongside the 7 scientific failure modes documented in `round9_comprehensive_report.md` §§8–9.

---

## 4. Final Milestone 4 Sign-Off
- **Internal Audit Verdict:** **`[APPROVED: M4_FINAL_INTERNAL_AUDIT]`** on spotless `/data1/ken/pcori_dev/r9-freeze @ 0e20797a5919577cf541fa7bff753a1127979a80` (custody, Option-B guardrails, dual `d8_strict` reproducibility, `224/224` strict-`v3` NPZ round-trip, and permanent `10/10` retirement all verified PASS; **`DO NOT PROMOTE round9_unified AS DEFAULT`** — keep `V35_BASE` default).
