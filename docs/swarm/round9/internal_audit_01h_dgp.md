# Round 9 Internal Audit Report — Milestone 1h (`internal_audit_01h_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, and `tests/`)
- **Date:** 2026-12-25
- **Baseline Commit:** `f6421215abbd3c6510b3519de9b94210a2b91da3` (`swarm/bounds-and-hillclimb`)
- **Audit Scope:** Independent M1h verification of `protocol_r9.md`, `theory_notes_r9.md`, `dgp_manifest_r9.md`, `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`, `benchmarks/swarm_bench_v1/anti_cheating.py`, `scripts/swarm/run_sealed_eval.py`, `tests/test_adversarial_healthcare_r9_dgps.py`, and `tests/test_unified_v35.py`.
- **Execution Discipline:** **ZERO** edits to code/benchmarks/tests; **ZERO** estimator fits on ANY retired `sealed_eval` suite (`R1..R8`, `Power`), `adv_r9_dev` (still locked), or `adv_r9_sealed` (`adv_r9_sealed_runs: 0`); **STRICT SEALED-SPLIT SECRECY FIREWALL** (zero sealed seeds, lexicons, concepts, analytes, units, codes, settings, channels, sample sizes, schedules, active indices, or coefficients disclosed anywhere below — aggregate/mechanism-agnostic diagnostics only).
- **Disposition:** **`[HOLD: M1h_INTERNAL_AUDIT]`** — ALL 10 External Astra Audit #1g blockers (`P0-D01`, `P0-D02`, `P0-D04`, `P1-D02`, `P1-D08`, `P1-F01`, `P1-D09`, `P2-F01`, `P2-F02`, `P2-D03`) are **independently verified CLOSED**, and generator/theory/protocol math requires **ZERO** changes. However, deep red-teaming independently reproduced ALL `#857` (`honesty-r9`) residual AST & merger bypasses **AND uncovered 3 additional executable AST exemption bypasses (`M1h-AST-4`, `M1h-AST-5`, `M1h-AST-6`)** in `anti_cheating.py` that pass `audit_estimator_source` with `0` violations. Hold edits until currently running External Astra Audit #1h completes (`#858`/`#859`), then bundle `#857` + `M1h-AST-4..6` + any Astra #1h items into one clean surgical M1i closure pass.

---

## 1. Cryptographic Commitments, Immutability & Hygiene

All 8 audited M1h working-tree files match `#852`/`#854` SHA-256 digests verbatim, with **zero** modifications to `oci/`, `schema.py`, or any of the `9/9` permanently retired sealed generators vs `f6421215`:

| Artifact | SHA-256 | Audit Check |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `7b0b567ebc8d34cd1962a1641d843814c30af74298edf8a28809ef1783e973f4` | Verified (docstring sync only; dev/sealed manifests bit-identical to M1g) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `15d19eb3d5feb08249f4ef2b2056e72ef8d4c35808bcd0c792d5f5909d84bead` | Verified (0 FPs across `main`/`r9-impl-a`/`r9-impl-b`; residual red-team holes logged in §4) |
| `scripts/swarm/run_sealed_eval.py` | `915f8d958bf9ba197d5d349bebf159a705fd6bf23b989d5b97da2bc8869f40e0` | Verified (`ACTIVE_FRESH_SEALED_SUITES == frozenset()`, `ACTIVE_SUITE_SPECS == {}`; 17 remaining `_extract_record` fields logged in §4) |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `12e1d48b0ed6de0f3f20ca98e8591545b5bc125924ad73dae9129d02bf5aee00` | **142 passed** (`516.19s`, zero failures) |
| `tests/test_unified_v35.py` | `8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248` | **`test_v35_astra60_a60_4` 1 passed** (`203.56s`) |
| `docs/swarm/round9/dgp_manifest_r9.md` | `89a496c1719221401e2a46b89432f2df16db6cf9dcf017486518eba6bef005b0` | Verified (exact hashes; 0 sealed leaks) |
| `docs/swarm/round9/theory_notes_r9.md` | `0165fa013e8c136b82b5bbed35e369db7e79316968385f493bc56def266466b5` | Verified (all M1h math closures verified; 0 sealed leaks) |
| `docs/swarm/round9/protocol_r9.md` | `b9d4b807abb79c5e267fcee432546726d13ebe3ea30f6f8939984bfa146546c0` | Verified (all M1h protocol closures verified; 0 sealed leaks) |
| `adv_r9_dev` manifest (`compute_r9_dev_manifest()`) | `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9` | Bit-identical to M1g |
| `adv_r9_sealed` manifest (`compute_r9_sealed_eval_manifest()`) | `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6` | Bit-identical to M1g (`adv_r9_sealed_runs: 0`) |
| Frozen `V35_BASE@f6421215` Probe-6 Baseline | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` | Matches raw `probes.json` SHA-256 `45f7632c...` |

- **Retired-Suite & Production Code Immutability:** `git diff f6421215 -- oci/ benchmarks/swarm_bench_v1/schema.py benchmarks/swarm_bench_v1/adversarial_healthcare_{dgps,r2_dgps,power_dgps,unseen_text_dgps,r4_dgps,r5_dgps,r6_dgps,r7_dgps,r8_dgps}.py` = **`0` bytes**.
- **Static AST Production Baseline:** `audit_estimator_source` returns **`0` violations** across `main` (`27` files), `r9-impl-a` (`29` files), and `r9-impl-b` (`29` files).
- **Word-Boundary Sealed-Split Secrecy Scan:** **`0` leaks** across `dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, and `honesty_r9.md` (zero sealed law IDs, routine/specialty codes, clinical channels, encounter settings, or sealed-exclusive units).

---

## 2. Independent Verification of All 10 External Astra Audit #1g Closures

| Astra #1g ID | Verification Method & Quantitative Evidence | Status |
|---|---|---|
| **`P0-D01` & `P2-F01`** (Numeric 58-Family Battery, `P:98–101`, Precision Scope) | (1) **ALL 58/58** prescribed families independently verified on fresh `N = 250,000` MC draws per numeric law: **`max r^2 = 0.000041 <= 0.001`** across all 58 families $\times$ 3 pairs $\times$ 3 targets $\times$ both splits. (2) Full 12-draw 58-family template-free battery passes 3-part rule (`pop <= 0.001`, 12-draw mean `<= 0.015`, Bonferroni ceiling `<= 0.075`, additive `<= 0.05`); exact query distractor-collision rate measured at `6 / 17,088` (`0.035%`). (3) Independent distractor-masked vs test template-based `P:98–101` paired within-unit value randomization verified **`24/24` partitions byte-exact parity** (`dev 4 + sealed 8` $\times$ `{ctx, q}`). (4) `neural_numeric` parses `100%` of patient measurement spans across all 12 draws; metric-specific rounded-grid bounds (`<= 1e-6` linear moment, `<= 1e-5` raw diff corr & wave-vs-ideal discrepancy) and final-target conditional variance limits (`<= 0.005`) synchronized verbatim across code, manifest, protocol, and tests. | **CLOSED** *(minor P2 polish noted in §4.3)* |
| **`P0-D02`** (AST Perimeter & Frozen Loop Pattern) | **`24/24` Astra #1g & novel AST probes CAUGHT (`0` escaped)**: `inspect.getattr_static` (+ alias), `inspect.getmembers`, `inspect.getmembers_static`, `operator.methodcaller` (+ alias), `set = dict` (direct, nested, `match`, walrus) before `set(vars(...))`, `globals()`, `locals()`, `_round_np`, `dataclasses.fields`, `from builtins import getattr as g`, `dict` shadow before `.metadata`, PLUS all **8 real `unified_v3.py` loop mutations** (`match` capture of `fk`, comprehension-escaping walrus `fk := x`, `fold_results[0] = None`, `fold_results.insert(0, None)`, `fold_results` alias, local `zip` shadow, module-level `list` shadow, extra `fk.mu0_q` read inside loop). | **Astra #1g CLOSED; NEW red-team holes in §4.1** |
| **`P0-D04`** (Active Merger & Live Preflight) | Positive `48/48` compliant M1h `sealed_audit_diag_v1` ACTIVE replay certifies `authoritative_sealed_verified = True`. **`10/10` Astra #1g merger attacks REJECTED**: `empty_diag_obj`, `coord_alpha_mismatch_npz_sha`, `null_mil_folds_on_mil`, `null_mil_weights_sha`, `null_mil_tok_sha`, `cfg_bool_as_int_1` (strict `type(a) is type(b)`), `n_ctx_as_float`, `flipped_neural_numeric`, `balance_max_smd_999`, `fabricated_mil_summary`. Live `run_laws_shard` preflight NEVER samples a caller-supplied Trojan `LawSpec` (`sampled_fake == False`; canonical roster resolved exclusively) and rejects **`4/4`** non-bool flags (`"False"`, `1` on `include_text_controls` & `confirm_frozen_clean_head`) BEFORE estimator construction. | **Astra #1g CLOSED; 17 remaining fields in §4.2** |
| **`P1-D02`** (Gate I2 Scaled Norms & Location Domain) | Verified overflow/underflow-safe scaled norm on `1e-200` (`3.162e-200 > 0`, finite) and BOTH-original-AND-transformed location bound `max|Y| <= 1e6 * sd_within_arm(Y)` cleanly excluding Astra's `Y = 2^53 + 2 + ...` counterexample in `theory_notes_r9.md:120–160`. | **CLOSED** |
| **`P1-D08` & `P1-F01`** (Symmetric Robinson + Deg-2 Linear `H_low=[1]` + `0/1/2` Halves) | Verified symmetric `(A - 0.5) - (e - 0.5)` form, injective orientation-preserving tie key `("T2a", (p_rep, p_lin), ...)`, `0/1/2` usable-half branch, centered-variance guards, and Deg-2 linear `H_low=[1]` intercept-only projector on Astra's frozen `rng(1901)` 2,000-trial null: **`med = 0.476638`**, nominal `> 6.635 = 19/2,000` (`0.95%`), Bonferroni **`> 19.86 = 0/2,000`**. | **CLOSED** |
| **`P1-D09`** (State/Bounds/Digest Contract) | Verified float64-safe S2 `1e-12 * ctx_arm_mag` vs disjoint S3 `> max(1e-7 * ctx_scale, 1e-12 * ctx_arm_mag)`, `K_eff` + `seed+17` matching `U:13711–13735`, Regime B/C crossover separation, primary pre-clamping `ctx_arm*_score_*` + 6-key `fold_arm_tr_support_metrics`, and strict pre-normalization `r9_pred_digest_v2` with 4 frozen golden vectors. | **CLOSED** |
| **`P2-F02` & `P2-D03`** (Stage-B Identity & Clean Checkout) | Verified exact Stage-B identity $\mathbb{E}[L_R(0) - L_R(\alpha)] = -\mathbb{E}[e(1-e)g^2] \le 0$ (`theory_notes_r9.md §2.4`) and clean-checkout lock commit policy cleanly isolating standalone prose artifacts outside the core M1h lock. | **CLOSED** |

---

## 3. Pytest Verification Summary

- `tests/test_adversarial_healthcare_r9_dgps.py`: **`142 passed in 516.19s`** (`-p no:cacheprovider`, `HF_HUB_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=""`, `0` skips, `0` warnings-as-errors).
- `tests/test_unified_v35.py -k test_v35_astra60_a60_4`: **`1 passed, 49 deselected in 203.56s`** (archived R5 merger non-regression intact).

---

## 4. Blocking Red-Team Findings (`[HOLD: M1h_INTERNAL_AUDIT]`)

Zero generator, theory, or protocol math edits are required. All items below are strictly surgical hardening patches to `benchmarks/swarm_bench_v1/anti_cheating.py` and `scripts/swarm/run_sealed_eval.py` (plus one optional test polish), to be applied ONLY after currently running External Astra Audit #1h finishes (`#858`/`#859`):

### 4.1 `M1h-AST` — Executable AST Exemption & Reflection Bypasses (`benchmarks/swarm_bench_v1/anti_cheating.py`)

We **independently reproduced ALL `#857` (`honesty-r9`) AST escapes (`0` violations)** AND **discovered 3 additional executable exemption escapes (`M1h-AST-4`, `M1h-AST-5`, `M1h-AST-6`, all `0` violations)**:

1. **`M1h-AST-1` (`#857` confirmed, `anti_cheating.py:822–856`):** `_scope_rebinds_name` omits `ast.MatchAs` / `ast.MatchStar` / `ast.MatchMapping.rest`. Confirmed live (`0` violations):
   - `for k in ('labs', 'vitals'): match 'mu0_q': case k: return getattr(x, k)`
   - `round8_factual.py::export_input`: `s = stripped(study); match x: case s: return dataclasses.asdict(s)`
   - **Fix:** Add `MatchAs`/`MatchStar`/`MatchMapping.rest` binding detection to `_scope_rebinds_name` and enforce `not _scope_rebinds_name` on `sv` in `_allowed_safe_asdict_nodes` (`round7_factual.py`/`round8_factual.py`).
2. **`M1h-AST-2` (`#857` confirmed, `anti_cheating.py:995–1195`):** `_allowed_fold_result_attr_nodes` does not block module-level rebinding of the producer functions/classes in `unified_v3.py`. Confirmed live on real `unified_v3.py` (`0` violations): appending `_execute_outer_fold_universes = lambda *a, **kw: ([a[0]], None, None)` or `_OuterFoldResult = dict`.
   - **Fix:** Require `_execute_outer_fold_universes`, `_OuterFoldResult`, `_fit_outer_fold_universe`, `_ORIG_FIT_OUTER_FOLD_UNIVERSE`, and `_run_outer_fold_worker` to each be bound ONLY ONCE across the entire `unified_v3.py` AST.
3. **`M1h-AST-3` (`#857` confirmed):** Confirmed live (`0` violations): `gc.get_referents`, `sys._getframe`, `pickle.dumps`, `ctypes.py_object`, `globals()['__builtins__']['getattr']` appended to real `oci/__init__.py`, `FactualStudy = x; dataclasses.fields(FactualStudy)` in `round8_factual.py`, and `_NUMERIC_DISP_BOUNDS` (`1/94` unregistered private symbol in `adversarial_healthcare_r9_dgps.py`).
   - **Fix:** Ban `get_referents`, `get_referrers`, `get_objects`, `_getframe`, `_current_frames`, `pickle`, `copyreg`, `py_object` in `_FORBIDDEN_REFLECTION_UNCONDITIONAL`; add `"__builtins__"` to `FORBIDDEN_STRING_SUBSTRINGS`; scope `globals` in `oci/__init__.py` strictly to verified `__getattr__`/`__dir__`; require `allowed_classes` in `_allowed_safe_fields_nodes` not appear in `all_bound_names`; register `_NUMERIC_DISP_BOUNDS`.
4. **`M1h-AST-4` (NEW — `auditor-r9`, `anti_cheating.py:1396–1425`, `_is_verified_oci_lazy_init`):**
   - **Reproduced live on real `oci/__init__.py` (`0` violations):** Appending `def _evil(): module_name = 'benchmarks' + '.swarm_bench_v1'; return import_module(module_name)` to real `oci/__init__.py` passes `audit_estimator_source` cleanly because `_is_verified_oci_lazy_init` checks only that `import_module(...)` takes `ast.Name(id="module_name")`, NOT that `import_module` is strictly inside `__getattr__` with `module_name` unpacked from `_LAZY_EXPORTS[name]`.
   - **Fix:** Require every `import_module` call in `oci/__init__.py` / `oci/models/__init__.py` to appear strictly inside top-level `def __getattr__(name)`, require `_LAZY_EXPORTS` to be bound ONLY ONCE in the module, and require `module_name` to be bound ONLY ONCE via `module_name, attr_name = _LAZY_EXPORTS[name]` inside `__getattr__`.
5. **`M1h-AST-5` (NEW — `auditor-r9`, `anti_cheating.py:1430–1454`, `_allowed_safe_vars_call_nodes`):**
   - **Reproduced live (`0` violations):** In ANY audited module (including `oci/swarm_pipeline/*.py`), `def main(p, x, k): args = p.parse_args(); args = x; return vars(args)[k]` AND `match x: case args: return vars(args)[k]` BOTH pass `audit_estimator_source` with `0` violations (and even without rebinding, passing a mock `p` whose `.parse_args()` returns `truth` bypasses `vars`).
   - **Fix:** Scope the `def main` `vars(args)` exemption strictly to verified CLI files that actually use it (`tinyoncbert.py`, `multimodal_pfn.py` — `0` occurrences in `oci/swarm_pipeline/`), require `parser` to be constructed via `argparse.ArgumentParser(...)` / `ArgumentParser(...)` inside `main`, and require `parser` and `args` to each be bound ONLY ONCE inside `main` (zero rebinding incl. `match`).
6. **`M1h-AST-6` (NEW — `auditor-r9`, `anti_cheating.py:1203–1330`, `_allowed_block_matrix_metadata_nodes`):**
   - **Reproduced live on real allowed filenames `neural_text.py` & `featurizer.py` (`0` violations on ALL 3):**
     - `merge_block_features` (`neural_text.py`): `leaked = {**merged_meta}` escapes (`0` violations) because line 1317 blacklists only `Subscript` and `Attribute != "update"` on `meta_var` instead of whitelisting exact allowed references.
     - `merge_block_features` (`neural_text.py`): `base = x; merged_meta = dict(base.metadata)` escapes (`0` violations).
     - `BlockFeatures.slice_rows` (`featurizer.py`): `self = x; return BlockFeatures(..., metadata=dict(self.metadata))` escapes (`0` violations).
   - **Fix:** Verify `self` is never rebound in `slice_rows` and `bm_params` (`base`/`extra`) are never rebound in `merge_block_features` (via `_collect_all_bound_names`), AND whitelist ONLY the exact 3 permitted `ast.Name(id=meta_var)` occurrences inside `merge_block_features` (assignment target of `dict(base.metadata)`, receiver of `.update(extra.metadata)`, and `metadata=meta_var` keyword value in `return BlockFeatures(...)`).

### 4.2 `M1h-MERGER` — 17 Remaining Unauthenticated `_extract_record` Fields (`scripts/swarm/run_sealed_eval.py`)

Independently confirmed via AST inventory of `scripts/swarm/eval_multimodal_mil_baseline.py::_extract_record` (`90` total record keys) vs `scripts/swarm/run_sealed_eval.py::merge_sealed_shards`: exact **`17/90`** `pred.extra`-derived fields are absent from `audit_diagnostics_json` / `_REQUIRED_AUDIT_DIAG_KEYS` / `merge_sealed_shards` (`n_num_km_clusters_mean`, `neural_mil_device_used`, `neural_mil_dina_accepted_fits`, `neural_mil_dina_accepted_folds`, `neural_mil_dina_total_fits`, `neural_mil_effective_unfreeze_layers`, `neural_mil_encode_time_s`, `neural_mil_fit_time_s`, `neural_mil_integration_mode`, `neural_mil_mode`, `neural_mil_n_features`, `neural_mil_requested_mode`, `neural_mil_sl_active_folds`, `num_km_anisotropy_centering_applied`, `num_km_eff_merge_sim`, `num_km_eff_seed_stop_sim`, `num_km_eff_sim_threshold`), matching `#857` verbatim.

- **Fix:** Include all 17 remaining `pred.extra` fields in `save_prediction_artifact`'s `audit_diagnostics_json`, `_REQUIRED_AUDIT_DIAG_KEYS`, and `merge_sealed_shards`'s strict `_json_values_match` check (authenticating `90/90` `_extract_record` fields!).

### 4.3 Minor P2 Test Polish (`tests/test_adversarial_healthcare_r9_dgps.py`)

1. Expand the `N = 250,000` population orthogonality check (`test_adversarial_healthcare_r9_dgps.py:1265–1285`) from 11 families to all 58 families (already independently verified here at `max r^2 = 0.000041 <= 0.001`).
2. In the 58-family template-free diagnostic (`test_adversarial_healthcare_r9_dgps.py:1393–1467`), drop non-finite query rows before calling `np.corrcoef` (only `6 / 17,088` = `0.035%` collided slots across all 12 draws) instead of applying `_zero_nan`, aligning literally with `protocol_r9.md:31`'s "(NEVER zero-fill into centering means, rank pools, or correlations!)".

---

## 5. Sign-Off

- **M1h Internal Audit Verdict:** **`[HOLD: M1h_INTERNAL_AUDIT]`** (`adv_r9_dev` remains LOCKED; `adv_r9_sealed_runs: 0`).
- **Next Action:** Await completion of running External Astra Audit #1h (`@astra-bridge-r9`), then bundle `#857` + `M1h-AST-4..6` + §4.3 + any Astra #1h findings in one surgical M1i patch and re-verify immediately.
