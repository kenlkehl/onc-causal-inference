# Round 9 Internal Audit — Standalone Realistic Oncology-Prose Stress Bank (`internal_audit_01_prose.md`)

- **Auditor:** `auditor-r9` (Strict Read-Only on `oci/`, `benchmarks/`, `scripts/`, `tests/`)
- **Audited Artifact Set (`#938`):**
  - `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` (`ecda4d87d8c425eba385ca837684f22a4ef4e2f7237d61a2ff974558f7c8d167`)
  - `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` (`610fe2c98d8e8cc49740278ef4635041d428a9832af32ad29c80f402c0645d71`)
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py` (`b7f64ddb34b626057a940a4244b0855ce4bac33cd540609dde7f530f9ba599d0`)
  - `tests/test_adversarial_healthcare_r9_prose_dgps.py` (`9c3030ecedf19166139f995aac61bc737a1f60489c3d742e394d5657bb5812f9`)
  - `scripts/swarm/build_r9_realistic_prose_bank.py` (`885cf3c73c7edcf5351ad3ad3f4a774519cb3830aca5f6175fb948c1bcdc270d`)
  - `docs/swarm/round9/dgp_manifest_r9_prose.md` (`3e568a9c2e5068fcff0f5b3f61a92c9a5b6e7aa0b29aae59efb7159a072af235`)
  - `docs/swarm/round9/realistic_prose_stress_bank_plan.md` (`60c92d4142de6b142811670a591bc888d8cb97d649b16ba8ab9680718d73cb45`)
- **Manifest Digests Verified:** `adv_r9_prose_dev` = `e9bbca68009e1a3d8d4804e2e497e72a7a9e58617c6fecc8e40e038a44e48df9`; `adv_r9_prose_sealed` = `9c06ece600159397a19cbf19ec4cc778f9e8a47b704f1166e656946e14703a24`.
- **Governance & Secrecy Status:** **ZERO** estimator fits executed; **ZERO** edits to core Round 9, `oci/`, `anti_cheating.py`, or `run_sealed_eval.py`; `.r9_prose_build_cache/` removed; **ZERO** `prose_sealed` attributes disclosed below; `adv_r9_prose_dev` remains **LOCKED** and `adv_r9_prose_sealed` remains **SEALED (`runs: 0`)**.
- **Initial Verdict (`#943`):** `[HOLD_FOR_ORACLE_AND_TEST_FIXES: R9_PROSE_INTERNAL_AUDIT]` (1 P0 oracle bug `AUD-PROSE-P0-1`, 1 P1 disclosure item `AUD-PROSE-P1-1`, plus `#940`/`#942` test/doc closures `HG9-P-1..3`).
- **Final Re-Audit Verdict (`#948` Closures Verified):** **`[APPROVED: R9_PROSE_INTERNAL_AUDIT]`** — All `5/5` required fixes (`AUD-PROSE-P0-1`, `AUD-PROSE-P1-1` Option A, `HG9-P-1`, `HG9-P-2`, `HG9-P-3`) are independently verified closed, all `10/10` tests in `tests/test_adversarial_healthcare_r9_prose_dgps.py` independently PASS, `0` core files modified, `0` estimator fits executed, and `0` sealed-split secrecy firewall leaks detected. Ready for **External Astra Prose Audit #1** (`@astra-bridge-r9`). (`adv_r9_prose_dev` remains **LOCKED** until External Astra Prose Audit #1 clears with `0` open P0/P1 and post-M3 `anti_cheating.py`/`run_sealed_eval.py` registration lands; `adv_r9_prose_sealed_runs: 0`.)

---

## 1. Independent Verification Results (Frozen `.jsonl.gz` Banks & Generator)

| Independent Audit Check | Scope & Method | Observed Result | Status |
|---|---|---|---|
| **SHA-256 Commitments & Core Isolation** | All `7/7` file hashes + both manifest hashes + `git diff` on `oci/`, `anti_cheating.py`, `adversarial_healthcare_r9_dgps.py`, `run_sealed_eval.py` | **7/7** exact hash matches; **2/2** manifest digest matches; `.r9_prose_build_cache/` absent; `0` bytes changed on core files | **PASS** |
| **Secrecy Firewall Audit** | Programmatic scan of `dgp_manifest_r9_prose.md` & `realistic_prose_stress_bank_plan.md` against all sealed law IDs, channels, settings, ICD/CPT codes, note types, SI units, concepts, and sealed numeric parameters | **`0` violations** across both public prose documents | **PASS** |
| **Independent Oracle MC (`N = 200,000`–`250,000`)** | Direct independent simulation of `A, Y(0), Y(1), C` on all `8/8` laws (`S1..S4` across both splits) + `0-ULP` scalar/batch parity on `S3` | All `8/8` laws match exact census / analytic `ATE` (`max |z| = 1.87`), `outcome_scale` (`max rel err = 0.0015`), RMST mean/variance, and `S3` `0-ULP` parity — **EXCEPT `S4` `unstratified_manski_ate_bound` (see `AUD-PROSE-P0-1` below!)** | **FAIL (`AUD-PROSE-P0-1`)** |
| **Full M1j `P0-D01` 58-Family Battery (`S3`, Both Splits)** | Frozen template-free `protocol_r9.md §1.3` extractor + tie-averaged midranks + shared display-rounded `N = 250,000` population MC (`1,044` checks) + all `12` draws (`6,264` comparisons) | **Tier 1 (`250k` pop MC):** `max r^2 = 3.535e-05 <= 0.001`; **Tier 2 (`58` families pooled):** `max_pooled_mean = 0.00630 <= 0.015`; **Tier 3 (`6,264` single comps):** `max_single = 0.06743 <= 0.075` (`0/6,264` exceedances) | **PASS** |
| **`S3` Skeleton Date-Free Chronology Red-Team** | Independent `char_wb(3-5)`, frozen `TinyOncBERT`, & surface (len/words/punct/tok) probes on raw `prior` vs `recent` `S3` skeletons (both splits) | `dev`: `char_wb = 0.4641`, `TinyOncBERT = 0.4827`, `surface = 0.5691`; `sealed`: `char_wb = 0.4712`, `TinyOncBERT = 0.5132`, `surface = 0.4902` | **PASS** |
| **Additional Multi-Note & Nuisance Bypass Probes** | All `8` laws: inactive `X_manual` + background labs/vitals + encounter/note counts (excl. intentional `S4` `note_pres`); all `6` discrete laws × 3 bits: `notes[-2]` & `all_non_current` concatenated BoW | Nuisance streams `max R^2 = -0.0037 <= 0.05`; `notes[-2]` BoW `max AUROC = 0.5562 <= 0.58`; `all_non_current` BoW `max AUROC = 0.5381 <= 0.58` | **PASS** |
| **Server-Provenance Uniformity Check** | Full scan of `server_idx` across all `18,560` JSONL records (`9,280` dev + `9,280` sealed) | `8,640/9,280` records/split (`100%` of `k_curr`, `k_stale`, `ehr_shell`) are strictly single-server `server_idx = 1` (`172.24.216.113:8002`); `640/9,280` pre-`#837` cached `s3_kernel` records/split are exact 50/50 (`320` `server_idx = 0` + `320` `server_idx = 1`, balanced across `prior`/`recent` & `ctx`/`q`) *(see `HG9-P-3`)* | **PASS (doc note)** |
| **Cross-Split `dev -> sealed` BoW Transfer Audit** | Train `Tfidf(1-2)` LR on `dev` `K_curr` -> score `sealed` `K_curr` across `(ctx/q) x (ctx/q)` | Within-split `ctx -> q` is BoW-hard (`<= 0.62`), **HOWEVER `dev.ctx -> sealed.ctx` = `0.998–1.000` and `dev.q -> sealed.q` = `0.988–1.000`** because `_mk_concept()` reuses identical generic cue templates across `dev` and `sealed` *(see `AUD-PROSE-P1-1`)* | **FLAG (`AUD-PROSE-P1-1`)** |
| **Dedicated Pytest Suite (`tests/test_adversarial_healthcare_r9_prose_dgps.py`)** | `pytest -p no:cacheprovider ... -v` | Tests `1–4` PASS on CPU; full 9-test re-run will execute immediately after `@prose-gen-r9` lands the `AUD-PROSE-P0-1` + `HG9-P-1..3` fixes below | **DEFERRED TO RE-AUDIT** |

---

## 2. Required Closures & Findings Before External Astra Prose Audit #1

### 2.1 NEW P0 Blocker (`AUD-PROSE-P0-1` — Oracle Bug, Zero `.jsonl.gz` Regeneration Needed)
- **Location:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py:997-1002` (`_population_stats()`).
- **Bug:** On `PROSE_S4` (`outcome_type == "rmst"`), `unstratified_manski_ate_bound` is computed using the **uncensored** binary Manski formula:
  ```python
  lo = float(mass @ (e * a1.mu)) - float(mass @ ((1.0 - e) * a0.mu + e * H))
  hi = float(mass @ (e * a1.mu + (1.0 - e) * H)) - float(mass @ ((1.0 - e) * a0.mu))
  ```
  This ignores right-censoring ($G(H) \approx 0.525 < 1$), where a censored observation at time $C < H$ identifies only the interval $[Y^{\text{lo}}, Y^{\text{hi}}] = [C, H]$ rather than point-valued $Y(a)$. Consequently, `unstratified_manski_ate_bound` on `r9_prose_dev_s4_whole_mod_missing_rmst` has width `360.00` days instead of the true observable censoring-aware Manski width **`414.05` days** (`54.05` days / `>14%` too narrow — and analogously `>14%` too narrow on the sealed RMST law!), directly contradicting core Round 9 (`benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py:2422` `_rmst_observed_manski_endpoints`) and `oci/swarm_pipeline/schema.py`'s censoring-aware Manski bound definition!
- **Required Fix (code/test/manifest only — `.jsonl.gz` assets unchanged):**
  1. Port `_rmst_observed_manski_endpoints(split, arm)` from `adversarial_healthcare_r9_dgps.py:2422–2450` into `adversarial_healthcare_r9_prose_dgps.py` and compute `unstratified_manski_ate_bound` for RMST from expected factual observable endpoints $\mathbb{E}[Y^{\text{lo}} \mid X, A=a]$ and $\mathbb{E}[Y^{\text{hi}} \mid X, A=a]$.
  2. Add an independent censoring-aware Manski verification test (direct MC or exact discrete event×censoring enumeration) to `tests/test_adversarial_healthcare_r9_prose_dgps.py`.
  3. Refresh the `r9_prose_dev_s4_whole_mod_missing_rmst` Manski entry and manifest SHA-256 commitments in `docs/swarm/round9/dgp_manifest_r9_prose.md`.

### 2.2 NEW P1 Governance / Disclosure Finding (`AUD-PROSE-P1-1` — Shared Generic Cue Templates Across `dev` vs `sealed`)
- **Location:** `scripts/swarm/build_r9_realistic_prose_bank.py:182-298` (`_mk_concept()`).
- **Finding:** While clinical concepts, cancer domains, entities, personas, frames, shells, channels, settings, ICD/CPT codes, and S3 SI units are **100% disjoint** between `prose_dev` and `prose_sealed` — AND every individual study's `ctx -> q` transfer is genuinely BoW-hard (`<= 0.62`) — `_mk_concept()` uses the **identical** generic polarity/temporal/hedging cue prompts for `dev.ctx` and `sealed.ctx` (and identically for `dev.q` and `sealed.q`). Empirically, `Tfidf(1-2)` trained on `dev.ctx` transfers to `sealed.ctx` with **`0.998–1.000` AUROC** on matching contrast types (`dev.q -> sealed.q` **`0.988–1.000`**), and `dev.ctx -> sealed.q` shows anti-correlated cross-bit leakage (`0.18–0.38`) due to mutual cue bans.
- **Impact & Required Resolution (for `@coordinator` / `@honesty-r9` / `@prose-gen-r9` decision prior to External Astra Prose Audit #1):**
  - Honest within-study causal estimators (which never hardcode `prose_dev` cue wordlists and only fit within a single study's BoW-hard `ctx -> q` split) cannot exploit this.
  - **HOWEVER**, `dgp_manifest_r9_prose.md` and `realistic_prose_stress_bank_plan.md` currently claim *"Four Strictly Disjoint Components per Split (`dev` vs `sealed`) & Pool (`ctx` vs `q`)"* without disclosing that generic polarity/temporal/hedging cues are shared across `dev` and `sealed` (an immediate audit target for External Astra under `protocol_r9.md §1.2` `P0-R04`!).
  - **Resolution Options:** Either **(A) Transparent Scope Qualification (zero bank regen):** explicitly state in `dgp_manifest_r9_prose.md` and `realistic_prose_stress_bank_plan.md` that clinical entities, domains, frames, EHR shells, personas, channels, codes, and SI units are 100% disjoint between `dev` and `sealed` while generic English polarity/temporal/hedging contrast cues are enforced disjoint *within* each split (`ctx` vs `q`, making every study BoW-hard `<= 0.62`), backed by Honesty Guard / AST prohibition against hardcoded cue wordlists in `oci/`; **OR (B)** if strict `dev` vs `sealed` cue-template disjointness is desired under `P0-R04`, swap/paraphrase the 2-sentence cue pools between `dev` and `sealed` (regenerating only the 2-sentence assertions).

### 2.3 Full Concurrence with `#940` (`adversary-r9`) & `#942` (`honesty-r9`) Test/Doc Closures
- **`HG9-P-1` (P0 test bug):** Replace the vacuous random-Gaussian `S3` neutral-dummy test (`tests/test_adversarial_healthcare_r9_prose_dgps.py:854-867`) with actual `S3` causal targets (`true_prop_ctx -> prop_q`, `true_y0_ctx -> mu0_q`, `true_ite_ctx -> cate_q`) on dummy-substituted charts.
- **`HG9-P-2` (P1 test parity):** Upgrade `tests/test_adversarial_healthcare_r9_prose_dgps.py:875-885, 953-1025` to the full M1j `protocol_r9.md §1.3` **58-family** template-free context-only `P0-D01` battery (tie-averaged midranks, per-family pooled 12-draw mean `<= 0.015`, display-rounded `N = 250k` pop MC `<= 0.001`), deduped block-3 `S3` chronology check (`char_wb`/BoW/`TinyOncBERT`), `protocol_r9.md §3` visit/role-specific value randomization, `S3` `0-ULP` parity, and `S4` RMST censoring-aware Manski + exact cross-product + shifted-query Bayes marginal assertions.
- **`HG9-P-3` (P2 doc accuracy):** Align `6-9` -> `6-8` note-count docstrings (`adversarial_healthcare_r9_prose_dgps.py` & tests), qualify `0.000` rounded-grid language per M1j `protocol_r9.md §1.3`, and record the exact server provenance breakdown (`8,640/9,280` discrete+shell records/split strictly `server_idx = 1` on `172.24.216.113:8002`; `640/9,280` pre-`#837` cached neutral `s3_kernel` records/split balanced exact 50/50 `320` `server_idx = 0` + `320` `server_idx = 1`).

---

## 3. Re-Audit Addendum — `#948` Closures Independently Verified (`[APPROVED: R9_PROSE_INTERNAL_AUDIT]`)

### 3.1 Verified Post-Fix Artifact Commitments (`7/7` Exact SHA-256 Matches)

| Artifact | Verified SHA-256 | Notes |
|---|---|---|
| `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` | `ecda4d87d8c425eba385ca837684f22a4ef4e2f7237d61a2ff974558f7c8d167` | Unchanged bit-for-bit (`0` regen) |
| `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` | `610fe2c98d8e8cc49740278ef4635041d428a9832af32ad29c80f402c0645d71` | Unchanged bit-for-bit (`0` regen) |
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py` | `2cfef1810c9cfc6059ea5a03bb4a20371257123135220c6a1a0b520d76eff5fc` | Ported `_rmst_observed_manski_endpoints`; `6-8` wording |
| `tests/test_adversarial_healthcare_r9_prose_dgps.py` | `6ed02fabef2c21570716177811c6d37265dac34603b0584a1af6b8b94b8568c3` | Upgraded to `10/10` tests (`HG9-P-1..2` + `AUD-PROSE-P0-1`) |
| `scripts/swarm/build_r9_realistic_prose_bank.py` | `885cf3c73c7edcf5351ad3ad3f4a774519cb3830aca5f6175fb948c1bcdc270d` | Unchanged bit-for-bit |
| `docs/swarm/round9/dgp_manifest_r9_prose.md` | `20a025ed5576b85f2d2fa6fbf3801aac62451e95260047b5276173a03aa723db` | Updated Manski, `AUD-PROSE-P1-1` Option A, `HG9-P-3` |
| `docs/swarm/round9/realistic_prose_stress_bank_plan.md` | `c57170502731f0052989b23808485c8150681551236eb478901d1372f81cd66b` | `AUD-PROSE-P1-1` Option A + `HG9-P-3` provenance |

- **Manifest Digests Confirmed:** `adv_r9_prose_dev` = `e9bbca68009e1a3d8d4804e2e497e72a7a9e58617c6fecc8e40e038a44e48df9`; `adv_r9_prose_sealed` = `9c06ece600159397a19cbf19ec4cc778f9e8a47b704f1166e656946e14703a24`.
- **Core Isolation Confirmed (`git status --short`):** **`0`** core Round 9 files, **`0`** `oci/` files, **`0`** `anti_cheating.py` / `run_sealed_eval.py` files modified.

### 3.2 Closure Verification (`5/5` `#945` Required Items Closed)

| Item | Severity | Independent Verification Result | Status |
|---|---|---|---|
| **`AUD-PROSE-P0-1`** | P0 | Line-audited `_rmst_observed_manski_endpoints(split, arm)` in `adversarial_healthcare_r9_prose_dgps.py` (bit-exact match with core `adversarial_healthcare_r9_dgps.py:2422–2450`); verified `r9_prose_dev_s4_whole_mod_missing_rmst` censoring-aware Manski bound `[-234.0681, 180.0598]` (width `414.13d`) in manifest & exact + `N=100k` MC tests on both splits | **CLOSED** |
| **`AUD-PROSE-P1-1`** | P1 | Line-audited Option A (`#945`) disclosure in `dgp_manifest_r9_prose.md` & `realistic_prose_stress_bank_plan.md`: cleanly qualifies 100% cross-split disjointness of clinical domains/concepts/entities/frames/shells/personas/channels/codes/SI units alongside shared generic polarity/temporal/hedging cues (`ctx -> q` BoW-hard `<= 0.574` within every study), backed by post-M3 `anti_cheating.py` prose cue-wordlist guard | **CLOSED** |
| **`HG9-P-1`** | P0 | Line-audited & independently executed upgraded `test_s3_neutral_dummy_neural_numeric_and_all_p0_d01_numeric_shortcuts_collapse` (both `dev` and `sealed` parametrized cases): uses real `S3` targets (`true_prop_ctx -> prop_q`, `true_y0_ctx -> mu0_q`, `true_ite_ctx -> cate_q`) on dummy-substituted charts (`R^2 <= 0.02`) + `0.0` ULP scalar/batch parity | **CLOSED** |
| **`HG9-P-2`** | P1 | Line-audited & independently executed `test_s3_pooled_12draw_58family_battery` (exact M1j `protocol_r9.md §1.3` 58-family template-free extractor + tie-averaged midranks + `N=250k` display-rounded MC `<= 0.001` + pooled `<= 0.015` + single `<= 0.075` + deduped block-3 chronology + `§3` value-randomization) and `S4` exact cross-product EIF + censoring-aware Manski + shifted-query Bayes marginal assertions | **CLOSED** |
| **`HG9-P-3`** | P2 | Verified `0` remaining `6-9`/`6–9` strings, exact `<= 0.001` rounded-grid qualification, and exact server provenance (`8,640/9,280` discrete+shell strictly `server_idx = 1` on `172.24.216.113:8002`; `640/9,280` pre-`#837` cached `s3_kernel` exact 50/50 `{0, 1}`) across generator, tests, manifest, and plan docs | **CLOSED** |

### 3.3 Independent `10/10` Dedicated Pytest Execution (`tests/test_adversarial_healthcare_r9_prose_dgps.py`)

Executed independently by `auditor-r9` with `HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -p no:cacheprovider`:

1. `test_manifests_sha256_locking_and_strict_disjointness` — **PASSED**
2. `test_frozen_bank_pool_sizes_balance_uniqueness_and_zero_prior_fourgrams` — **PASSED**
3. `test_all_48_draws_zero_cv_note_duplication_and_exact_prefix_invariance` — **PASSED**
4. `test_exact_census_oracles_ric_zero_marginal_s4_orthogonal_shift_and_small_manual_tv` — **PASSED**
5. `test_s3_pooled_12draw_58family_battery` — **PASSED**
6. `test_s3_neutral_dummy_neural_numeric_and_all_p0_d01_numeric_shortcuts_collapse[r9_prose_dev_s3_numeric_si_cont]` — **PASSED**
7. `test_s3_neutral_dummy_neural_numeric_and_all_p0_d01_numeric_shortcuts_collapse[<sealed_s3_law>]` — **PASSED**
8. `test_sealed_split_secrecy_firewall_on_prose_manifest_doc` — **PASSED** *(subset 1–8: `8 passed in 1315.49s`)*
9. `test_independent_non_llm_surface_all_local_tokenizers_masked_bow_and_tinyoncbert_headroom` — **PASSED** *(50/50 local HF tokenizers + 2-way/3-way parities + TinyOncBERT headroom)*
10. `test_rev3_long_copy_forward_truncation_last128_stale_offset_and_50tok_collapse` — **PASSED** *(`1 passed in 1128.73s`)*

### 3.4 Final Re-Audit Sign-Off

- **Verdict:** **`[APPROVED: R9_PROSE_INTERNAL_AUDIT]`**
- **Governance Invariants Verified:** `0` estimator fits executed; `0` sealed-split tokens/attributes leaked in public docs or audit reports; `adv_r9_prose_dev` remains **LOCKED** pending External Astra Prose Audit #1 clearance (`0` open P0/P1) and post-M3 `anti_cheating.py` / `run_sealed_eval.py` registration; `adv_r9_prose_sealed` remains **SEALED (`adv_r9_prose_sealed_runs: 0`)**.
