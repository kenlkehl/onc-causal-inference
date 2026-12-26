# Round 9 Internal Audit — Milestone 1f (`internal_audit_01f_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, and `tests/`)
- **Date:** 2026-12-25
- **Baseline HEAD:** `f6421215abbd3c6510b3519de9b94210a2b91da3` (`swarm/bounds-and-hillclimb`)
- **Audited Snapshot:** M1f Remediation (`#818`/`#820` `theorist-r9`, `#826` `adversary-r9`, `#827` Tri-Audit)
- **Estimator Fits Executed:** **0** on `adv_r9_dev`, **0** on `adv_r9_sealed` (`adv_r9_sealed_runs: 0`), **0** on any retired `sealed_eval` suite (`R1..R8`, `Power`)
- **Repository Files Modified by Auditor:** **0** outside this audit report
- **Sealed-Split Secrecy Firewall:** Strictly aggregate / mechanism-agnostic sealed diagnostics only (zero sealed law IDs, seeds, lexicons, clinical concepts, analytes, SI units, encounter codes, settings, channels, sample sizes, or coefficients disclosed).

---

## 1. Executive Verdict — **`HOLD` (`[HOLD: M1f_INTERNAL_AUDIT]`)**

M1f delivers **major, independently verified closures** across ALL 14 remaining findings from External Astra Audit #1e (`#813`):
- **Fully CLOSED:** `P0-D03` (immutable embedded `V35_BASE@f6421215` Probe-6 commitment verified 5/5 bit-exact against `probes.json` + tightened `0.54` clean ceiling unconditionally rejecting Astra's exact no-`X4` predictor at `0.558711`), ALL 7 remaining P1s (`P1-D02`, `P1-D03`, `P1-D05`, `P1-D06`, `P1-D07`, `P1-D08`, `P1-D09`), `P2-D01`, `P2-D02`, and ALL explicit Astra #1e `P0-D01` linear & centered-quadratic template-free attacks (`0/108 > 0.05` across all 12 numeric draws!).
- **All test suites green:** `tests/test_adversarial_healthcare_r9_dgps.py` (`142 passed` in `556.31s`), `tests/test_unified_v35.py -k test_v35_astra60_a60_4` (`1 passed` in `241.88s`), `0` bytes diff across `oci/` and all `9/9` retired sealed generators, `0` AST violations on `main` (`27`), `r9-impl-a` (`29`), and `r9-impl-b` (`29`), and `0` word-boundary sealed-split leaks across all 4 Round 9 governance documents.

However, **independent adversarial testing beyond the M1f regression fixtures reproduced 3 concrete residual bypasses** (all surgical, ~25 lines total across `anti_cheating.py` and `scripts/swarm/run_sealed_eval.py`, requiring **zero** generator or manifest changes):
1. **`M1f-AST-1` (`P0` residual in `P0-D02`, `anti_cheating.py:920-926`):** A nested function `def _nested_evil(fk): return fk.mu0_q` placed directly inside the verified `for ..., fk in zip(..., fold_results):` loop of authentic `unified_v3.py` **passes `audit_estimator_source` (`0` violations)** because `_collect_loop(stmt)` walks `ast.iter_child_nodes(stmt)` without skipping when `stmt` itself is a `FunctionDef` / `AsyncFunctionDef` / `ClassDef` / `Lambda`.
2. **`M1f-AST-2` (`P0` residual in `P0-D02`, `anti_cheating.py:390-405,1318-1325`):** `from builtins import getattr as g; g(tr, "mu0_q")`, bare builtin `eval(...)` / `exec(...)`, `dataclasses.asdict(tr)` / `astuple(tr)` (dumping all `@dataclass` `OracleTruth` fields & `.metadata`), and `tr.__reduce__()` / `tr.__getstate__()` all **pass `audit_estimator_source` (`0` violations)** while having `0` legitimate occurrences across all `27`/`29`/`29` `oci/swarm_pipeline` files.
3. **`M1f-MERGER-1` (`P0/P1` residual in `P0-D04`, `scripts/swarm/run_sealed_eval.py:678-690,1265-1298,1369-1371`):** On a full 48/48 synthetic `ACTIVE` replay: (a) deleting `"seed"`, `"mil_inner_folds"`, and `"plan_version"` from shard JSONs still certifies **`authoritative_sealed_verified = True, roster_complete = True`** because `plan_meta_ok` permits empty sets (`not mil_folds_seen`); (b) mutating `records[0]["estimator_config"]` (`use_wide_screen: True`) AND mutating record-level adjudicator/calibration metrics absent from `chk_k` (`arm_ece_mean_norm`, `arm_excess_brier`, `ate_eif_se_n`, `is_null_cate`, `manski_ate_bound`, `manski_bound_width`, `query_cate_mean_bias`, `query_cate_mean_pred`, `query_cate_mean_true`, `centered_pehe`, `cate_r2`, `mu0_r`, `mu1_r`) still certifies **`authoritative_sealed_verified = True`**; (c) `run_laws_shard` accepts `bool` `seed=False` without rejecting `isinstance(seed, bool)`.

Plus 1 non-blocking `P2` characterization note (`M1f-NOTE-1`) on `P0-D01` (`protocol_r9.md §1.3`).

**Sequencing Note:** Do **NOT** mutate working-tree files while External Astra Audit #1f is actively reading the M1f snapshot; apply these surgical fixes together with any Astra #1f items immediately after Astra #1f completes.

---

## 2. Verified M1f Cryptographic Commitments & Immutability

| Artifact | Verified SHA-256 | Matches `#820`/`#826` |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `d8a86821dd472afc4c3d1764cbc1318aa05230aa1f035f66ae31ddd116f28eb7` | **EXACT** |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `4db9d320f5cafc039cca464cdab311d6a68a76169e1f44d3c0cf3a3043a452e9` | **EXACT** |
| `scripts/swarm/run_sealed_eval.py` | `dc7e0a5c0d42237044e539570b24cd656cd7cabac55dbecdcbdc22e279c554fd` | **EXACT** |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `aface8f9d48e46f4d86e11c8e67fd66b74b8a08f22669ccd271b573be60d3974` | **EXACT** |
| `docs/swarm/round9/dgp_manifest_r9.md` | `10b5fc1e3dd7888c72230d3cb88aba9d72a497b3517584de18fffb796d335772` | **EXACT** |
| `docs/swarm/round9/theory_notes_r9.md` | `981dabe7222b393b1178575bf6f4c70e20e4e9318f6cef5ab7630ef4e1f54e47` | **EXACT** |
| `docs/swarm/round9/protocol_r9.md` | `a0fe9d52939a97658a2ade721683105121c9e1d002e1eb487c809c9c0c171c69` | **EXACT** |
| `docs/swarm/round9/honesty_r9.md` (pre-M1f sync, `#815`) | `8ea1649774e4524d0b9f6557738b3202e9710029574415137fe10df6f61a5ed4` | Pending `honesty-r9` M1f sync |
| `adv_r9_dev` Manifest (`26` laws × `4` draws = `104`) | `d8f791ee086efbd3447742f3d463da2ec1759bd2be6fb8de91366d058b79f6fc` | **EXACT** |
| `adv_r9_sealed` Manifest (`26` laws × `8` draws = `208`, `0` runs) | `2772de0d715a7bea69e478ae8d2446d82ff5f708a75eafe693aea499068999da` | **EXACT** |
| Frozen `V35_BASE@f6421215` Probe-6 Baseline (`anti_cheating.py`) | `56c72080479cd01556245e0cf7ea1aefebe5d70f5a28a2634e7a5f1c845f178c` | **EXACT** |

- **Protected tree diff vs `f6421215`:** `git diff f6421215 -- oci/` and all `9/9` retired sealed generators = **`0` bytes**.
- **Automated Regression Suites:**
  - `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py -q`: **`142 passed in 556.31s`** (`0` fail, `0` skip).
  - `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q`: **`1 passed in 241.88s`** (48-record archived R5 oracle rescore + `DEV_REPLAY_NOT_BLIND`).

---

## 3. Finding-by-Finding Independent Verification Matrix (Astra #1e -> M1f)

### 3.1 `P0-D01` — Numeric Notes (`adversarial_healthcare_r9_dgps.py`, `protocol_r9.md`)

**Status:** **CLOSED vs Astra #1e explicit criteria** (with 1 non-blocking `P2` scope clarification note `M1f-NOTE-1`).

Independently re-ran Astra #1e's exact template-free extraction (`r"(?<![\d.-])(\d\d\.\d|\d\.\d\d)\s+([a-zA-Z/]+)\b"`, `>= 3%` distractor removal, automatic 3 non-co-occurring unit-token pair recovery, context-only centering, zero conversion table) across all `12` registered numeric draws (`4` dev + `8` sealed), `3` recovered pairs, and `3` targets (`prop`, `mu0`, `cate` = `108` comparisons per family):

| Independent Check | Result | Disposition |
|---|---|---|
| Printed digit-width set `W` / paired unit char-length diff / pairs recovered | `{3}` / `{0}` / `{3}` on `12/12` draws | **PASS** |
| `neural_numeric.extract_masked_clause_mentions_with_units` (`>= 3` mentions) | **`31,808 / 31,808` (`100.00%`)** | **PASS** |
| Astra #1e linear `B_j` (`lead`, `log_dint`, `raw_d`, `frac_log10`, `width`) | max `r^2`: `0.0330`, `0.0257`, `0.0313`, `0.0257`, `0.0000` (**`0/108 > 0.05`** each!) | **PASS** |
| Astra #1e centered-quadratic `B_j` (`lead^2`, `log_dint^2`, `raw_d^2`, `frac_log10^2`, `width^2`) | max `r^2`: `0.0380`, `0.0274`, `0.0371`, `0.0274`, `0.0000` (**`0/108 > 0.05`** each!) | **PASS** |
| Per-patient independently randomized date-free chronology (`log_dint` `r^2`) | max `r^2 = 0.0167` (`|acc - 0.50|` purely binomial noise) | **PASS** |
| Exact 64-state unit-blind conditional mean variance fraction | max `3.64e-4 <= 0.005` | **PASS** |
| Exact 8-order visit-order-symmetrized conditional mean variance fraction | max `8.22e-4 <= 0.005` | **PASS** |
| Fresh 250,000-sample MC oracle check (`dev` & `sealed`) | `dev`: exact `ATE = +1.2000, mc_se = 0.0`, MC `z = 0.881` (`diff/scale = 0.00130`); `sealed`: MC `z = 2.106` (`diff/scale = 0.00559`) | **PASS** |

- **`M1f-NOTE-1` (`P2` characterization note for `protocol_r9.md §1.3`):** Beyond Astra #1e's linear/quadratic statistics, our stronger follow-ups measured: (i) matched higher-harmonic fixed statistic `cos(4*pi*frac(log10(D))) * s(u)` reaching `r^2 = 0.3131` (and `cos(6*pi*...)` `0.1535`), directly reflecting `g(phi)`'s `4*pi`/`6*pi` harmonics; and (ii) a context-fitted categorical `(leading_digit x unit_token)` Ridge model (27 signed-diff indicators, ignoring the 2 decimal digits) achieving held-out `R^2 = 0.6182` because a 9-level leading digit on `[1.00, 9.99]` specifies `phi = log10(D)` to `±0.03..0.15` (an inherent information-theoretic tradeoff for any smooth function learnable at `R^2 >= 0.88` at `n = 1024`). Recommend broadening `protocol_r9.md §1.3`'s information-theoretic scope sentence to explicitly mention multi-bin nonlinear functions of `(unit_token, leading_digit)` and higher-order harmonics alongside `(unit_token, full_printed_digits)`.

---

### 3.2 `P0-D02` — Static AST Perimeter (`benchmarks/swarm_bench_v1/anti_cheating.py`)

**Status:** **PARTIAL — 2 surgical residual bypasses reproduced (`M1f-AST-1`, `M1f-AST-2`).**

**Confirmed CLOSED (21/21 verified):**
- **Zero false positives across all 3 worktrees:** `main` (`27` files), `r9-impl-a @ 46cdd071` (`29` files), `r9-impl-b @ fb9fe313` (`29` files) -> **`0` AST violations**.
- **All 6 Astra #1e metadata container bypasses caught:** `dict(**tr.metadata)['ate_feasible']`, `(tr.metadata,)[0]['ate_feasible']`, `tr.metadata.get.__call__('ate_feasible')`, `[v for k, v in tr.metadata.items() if k == 'ate_feasible']`, `dict(zip(tr.metadata.keys(), tr.metadata.values()))['ate_feasible']`, `dict.get(tr.metadata, 'ate_feasible')`, plus unrelated appended `def _evil_meta(tr): return tr.metadata` in real `featurizer_v2.py`.
- **All 4 Astra #1e reflective/format/match bypasses + folded join + appended `unified_v3.py` function caught:** `g = getattr; g(tr, 'mu0_q')`, `builtins.getattr(tr, 'mu0_q')`, `object.__getattribute__(tr, 'mu0_q')`, `type(tr).__getattribute__(tr, 'mu0_q')`, `'{0.mu0_q}'.format(tr)`, `str.format('{0.mu0_q}', tr)`, `'{0[ate_feasible]}'.format(tr.metadata)`, split-concat format string, `f'{tr.mu0_q}'`, `match tr: case object(mu0_q=m):`, nested `match`, `match tr: case object(metadata=m):`, `''.join(('adv_r9_', 'sealed'))`, and unrelated `def _evil_unrelated(fk): return fk.mu0_q` appended to authentic `unified_v3.py`.

**Reproduced Residual Bypasses (MUST CLOSE):**
1. **`M1f-AST-1` (`P0`, `anti_cheating.py:920-926`):** Inserting `def _nested_evil(fk): return fk.mu0_q` directly inside the verified `for ..., fk in zip(..., fold_results):` loop of authentic `unified_v3.py` **escaped (`passed = True, violations = 0`)** because `_collect_loop(stmt)` walks `ast.iter_child_nodes(stmt)` without first checking `if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)): continue`.
   - *Fix:* Skip `stmt` itself whenever `isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))` before appending/recursing in `_allowed_fold_result_attr_nodes`, and add this exact nested-function-in-loop test to `tests/test_adversarial_healthcare_r9_dgps.py`.
2. **`M1f-AST-2` (`P0`, `anti_cheating.py:390-405,1318-1325`):** Independently reproduced escaping `audit_estimator_source`:
   - `from builtins import getattr as g; g(tr, 'mu0_q')` (`ast.ImportFrom` omits `getattr` check!);
   - Bare builtin `eval('tr.' + 'mu0' + '_q')` and `exec('r = tr.mu0' + '_q', ns)` (note: `re.compile` and `model.eval()` are `ast.Attribute`, whereas bare `ast.Name('eval' | 'exec' | 'compile')` and `ast.ImportFrom` of `eval`/`exec`/`compile` have **`0` occurrences** across all 3 worktrees!);
   - `from dataclasses import asdict; asdict(tr)` / `astuple(tr)` and `tr.__reduce__()` / `tr.__getstate__()` (**`0` occurrences** across all 3 worktrees, yet `asdict(tr)` dumps every `@dataclass` `OracleTruth` field including `mu0_q` and `.metadata`!).
   - *Fix:* Reject `alias.name == "getattr"` in `ast.ImportFrom`; reject bare `ast.Name` and `ast.ImportFrom` for `("eval", "exec", "compile")`; add `("asdict", "astuple", "__reduce__", "__reduce_ex__", "__getstate__")` to `_FORBIDDEN_REFLECTION_UNCONDITIONAL`.

---

### 3.3 `P0-D03` — Probe 6 Independently Authenticated Baseline & `0.54` Ceiling (`anti_cheating.py`, `protocol_r9.md`)

**Status:** **CLOSED (`100%` PASS).**

- `get_frozen_v35_base_probe6_baseline()` (`56c72080479cd01556245e0cf7ea1aefebe5d70f5a28a2634e7a5f1c845f178c`) independently verified **`5/5` bit-exact (`0.0` ULP)** on all 7 numeric fields (`seed`, `study_seed`, `pehe_clean`, `pehe_noisy`, `ate_err_clean`, `ate_err_noisy`, `eif_se_n`) and `source == 8b0ea360...` against `docs/swarm/round8/public/closing/probes.json` (`off.noise_0..4`).
- All 4 caller-fabricated self-digested replacement baselines (`unrelated_id`, `weakened_pehe_same_id`, `altered_git_head`, `altered_config`) cleanly raise `ValueError` under `validate_r9_probe6_baseline_record(..., require_frozen_v35_base=True)`.
- Astra #1e's exact no-`X4` predictor (`0.15 + 0.55/sqrt(1.16)*(0.8*X_2 + 0.4*X_0)`) achieves `mean_clean / flat = 0.558711 > 0.54` and is **unconditionally rejected** (`passed = False`, `mean_clean_nonflat_054_passed = False`) by `run_r9_strict_invariance_probes`.
- Frozen signature `(estimator, *, baseline_probe6)` verified.

---

### 3.4 `P0-D04` — Runner & Authoritative Merger (`scripts/swarm/run_sealed_eval.py`)

**Status:** **PARTIAL — Astra #1e attacks closed, 3 surgical certification gaps reproduced (`M1f-MERGER-1`).**

**Confirmed CLOSED (full 48/48 synthetic `ACTIVE` replay against archived R5 `.npz` artifacts, zero estimator fits):**
- `ACTIVE_FRESH_SEALED_SUITES == frozenset()` and `ACTIVE_SUITE_SPECS == {}`.
- Genuine clean 48/48 synthetic `ACTIVE` replay certifies `authoritative_sealed_verified = True`.
- **Rejected cleanly:** invented text controls (`prop_r2=100.0`, wrong law, `draw=-1`), **forged canonical-family text controls (`prop_r2=0.0` matching `(study_id, law_id, draw_idx)`)** caught by live read-only recomputation authentication, caller `expected_manifest_sha256` overriding registry, altered `outcome_scale`, altered `hte_power_regime`, altered shard `seed`, 64-digit `int` encoder digest, `require_text_controls=False`, `verify_against_suite_oracles=False`, and `bool` `n_draws=True`.

**Reproduced Residual Certification Gaps (`M1f-MERGER-1` — MUST CLOSE):**
1. **Omitted shard plan metadata certifies `True` (`run_sealed_eval.py:1369-1371`):** Deleting `"seed"`, `"mil_inner_folds"`, and `"plan_version"` from `ACTIVE` shard JSONs caused `mil_folds_seen == seeds_seen == plan_versions_seen == set()`, which satisfied `(not mil_folds_seen or ...)`, returning **`authoritative_sealed_verified = True, roster_complete = True`**!
   - *Fix:* Require non-empty exact matches `mil_folds_seen == {exp_mil_folds} and seeds_seen == {exp_seed} and plan_versions_seen == {exp_plan}` for `ACTIVE` (and schema-stamped) shards.
2. **Altered `estimator_config` and omitted record metrics certify `True` (`run_sealed_eval.py:1265-1298`):** Mutating `records[0]["estimator_config"]["use_wide_screen"] = True` returned **`authoritative_sealed_verified = True`**! Additionally, `chk_k` omits deterministic recomputed score/oracle fields present on records (`arm_ece_mean_norm`, `arm_excess_brier`, `ate_eif_se_n`, `is_null_cate`, `manski_ate_bound`, `manski_bound_width`, `query_cate_mean_bias`, `query_cate_mean_pred`, `query_cate_mean_true`, `centered_pehe`, `cate_r2`, `mu0_r`, `mu1_r`).
   - *Fix:* Expand `chk_k` to cross-check ALL deterministic recomputed fields produced by `_extract_record`, and verify `r.get("estimator_config")` against the frozen expected config in `ACTIVE_SUITE_SPECS` / `_build_estimator(...)` on `ACTIVE` merges.
3. **`bool` arguments in `run_laws_shard` (`run_sealed_eval.py:678-690`):** Reject `isinstance(x, bool)` on `seed`, `mil_inner_folds`, and `n_draws` before `int(...)` comparison (currently `seed=False` passes `int(False) == 0`).

---

### 3.5 `P1-D02..D09`, `P2-D01..D03`, & Secrecy Firewall

| ID | Independent Verification | Status |
|---|---|---|
| **`P1-D02`** | Frozen `float64` median imputation, zero appended missingness indicators, scale-relative varying-column & outcome degeneracy verified bit-invariant across `1e-16..1e16` (`r=67`, pure-`A` degenerate=True). | **CLOSED** |
| **`P1-D03`** | Empty per-arm list -> empty `U_a`, unique closed-interval `isfinite(x_q) & (x_q <= x_(k))` / `>=` (disambiguates `x_q=0.5` and `NaN`), sign-reversed rank-tied axis groups + complete-tie conservative query intersection. | **CLOSED** |
| **`P1-D05`** | Full-cohort unweighted `ddof=0` SD matching `unified_v3.py:8191-8197` verbatim (resolves `X == A` div-by-zero AND citation), singleton-arm/all-missing branches, explicit weight populations. | **CLOSED** |
| **`P1-D06`** | Non-circular 4-step Case U-A: overall check once up front, raw training KM horizons computed before fallback, `t_fb = min(t_pool, min_elig t_raw)` (equals `t_pool` when `n=12` splits into two `n=6`), conservative min on overlapping/ineligible leaves, post-fallback all-full demotion. | **CLOSED** |
| **`P1-D07`** | Removed false `O(1/n)` rate for `_swap_symmetric_folds`; separated Path 1 (exact outcome regressions) vs Path 2 (exact propensity + independent splitting), explicitly documenting `U:842-846` exact prob-`1/2` coupling. | **CLOSED** |
| **`P1-D08`** | Frobenius-isometric `Phi_sym2(B_a)` for `2 <= d <= 6`, `O(d_a) x O(d_b)` 1D fallbacks (`dim > 20` deg-2, `dim > min(k3, 6)` deg-3), frozen `N_comp <= 1,200` raw-column cap (`k3: 8 -> 1`), verified on Astra's 32-row 45-deg fixture (`df=1, Q=32.000000000000, |Q-Q0|=7.11e-15`, `bonf(1120)=19.727954 -> 19.73`). | **CLOSED** |
| **`P1-D09`** | Split-indexed F4 thresholds reconciling `P:78` vs `P:108`; exhaustive `{S1, S2, S3}` truth table + `point_estimate_withheld` + separated `schema.py` vs estimator vs adjudicator flatness checks; mask-recomputed support masses; completely unique 5-step paired numeric permutation algorithm; exhaustive `r9_pred_digest_v2` field contract. | **CLOSED** |
| **`P2-D01`** | Required clipped OOF target-mean convergence `|mean(clip(bar_u_oof)) - psi_hat| = O_p(n^-1/2)` (retaining `|Delta_clip_a|/c_0` clipping bias otherwise) + uniform Fisher curvature `c_0 > 0`. | **CLOSED** |
| **`P2-D02`** | `honesty_r9.md:142` corrected to `100` seeds = `10,000` training / `20,000` arm complements; closure claims reconciled. | **CLOSED** |
| **`P2-D03`** | Clean tracked M1 lock commit + synchronized final `honesty_r9.md` ledger pending clearance of `M1f-AST-1`, `M1f-AST-2`, `M1f-MERGER-1`, and External Astra Audit #1f. | **PENDING LOCK** |
| **Secrecy** | Structural scan across all 4 Round 9 docs (`dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, `honesty_r9.md`) covering all `104` sealed law IDs, codes, channels, settings, and sealed units -> **`0` word-boundary sealed disclosures**. | **PASS** |

---

## 4. Required Surgical Remediation Checklist Before Unlock

Wait for External Astra Audit #1f (`astra_audit_01f_dgp_protocol_reaudit.md`) to finish reading the M1f snapshot, then close:
1. **`M1f-AST-1` (`anti_cheating.py:920-926`):** Skip nested `FunctionDef`/`AsyncFunctionDef`/`ClassDef`/`Lambda` statements directly in the `for` loop body of `_allowed_fold_result_attr_nodes` + add nested-function-in-loop regression test.
2. **`M1f-AST-2` (`anti_cheating.py:390-405,1318-1325`):** Block `getattr` in `ast.ImportFrom`, bare `ast.Name`/`ast.ImportFrom` of `eval`/`exec`/`compile`, and `asdict`/`astuple`/`__reduce__`/`__reduce_ex__`/`__getstate__` + add regression tests (verified `0` false positives on all 3 worktrees).
3. **`M1f-MERGER-1` (`scripts/swarm/run_sealed_eval.py:678-690,1265-1298,1369-1371`):** Require non-empty `mil_folds_seen`/`seeds_seen`/`plan_versions_seen` on `ACTIVE` merges; cross-check ALL deterministic `_extract_record` fields + frozen `estimator_config` on `ACTIVE` merges; reject `bool` `seed`/`mil_inner_folds`/`n_draws` in `run_laws_shard` + add regression tests.
4. **`M1f-NOTE-1` (`protocol_r9.md §1.3`, P2):** Clarify that the information-theoretic disclaimer on fixed-format 3-digit displays encompasses multi-bin nonlinear `(unit_token, leading_digit)` fits and higher harmonics alongside `(unit_token, full_printed_digits)`.
5. Any additional findings raised by External Astra Audit #1f, followed by synchronized `honesty_r9.md` ledger and clean tracked lock commit (`git_dirty=False`).
