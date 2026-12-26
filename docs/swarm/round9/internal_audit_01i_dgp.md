# Round 9 Internal Audit Report — Milestone 1i (`internal_audit_01i_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, `scripts/`, and `tests/`)
- **Date:** 2026-12-25
- **Baseline Commit:** `f6421215abbd3c6510b3519de9b94210a2b91da3` (`swarm/bounds-and-hillclimb`)
- **Audit Scope:** Independent M1i verification of `protocol_r9.md`, `theory_notes_r9.md`, `dgp_manifest_r9.md`, `honesty_r9.md`, `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py`, `benchmarks/swarm_bench_v1/anti_cheating.py`, `scripts/swarm/run_sealed_eval.py`, `tests/test_adversarial_healthcare_r9_dgps.py`, `tests/test_round8_guard.py`, `tests/test_round7_guard.py`, and `tests/test_unified_v35.py`.
- **Execution Discipline:** **ZERO** edits to code/benchmarks/scripts/tests; **ZERO** estimator fits on ANY retired `sealed_eval` suite (`R1..R8`, `Power`), `adv_r9_dev` (still locked), or `adv_r9_sealed` (`adv_r9_sealed_runs: 0`); **STRICT SEALED-SPLIT SECRECY FIREWALL** (zero sealed seeds, lexicons, clinical concepts, analytes, units, codes, settings, channels, sample sizes, schedules, active indices, coefficients, or per-draw/per-law sealed specifics disclosed anywhere below — aggregate/mechanism-agnostic diagnostics only).
- **Disposition:** **`[APPROVED: M1i_INTERNAL_AUDIT]`** — ALL remaining items from External Astra Audit #1h (`#861`: `3 P0`, `2 P1`, `4 P2`), Honesty Guard M1h (`#857`: `M1h-AST-1..3`, `M1h-MERGER`), and Internal Audit M1h (`#860`: `M1h-AST-4..6`, test polish) are **independently verified CLOSED** with **ZERO open P0 or P1 findings** and **ZERO production false positives**. (`[APPROVED: R9_DEV_UNLOCK]` remains held pending External Astra Audit #1i clearance and clean tracked M1i lock commit `git_dirty=False`.)

---

## 1. Cryptographic Commitments, Immutability & Hygiene

All 9 M1i files match `#863`/`#866`/`#869` SHA-256 digests verbatim with zero mid-audit drift, and `git diff f6421215` across `oci/`, `schema.py`, and all `9/9` permanently retired sealed generators is **`0` bytes**:

| Artifact | SHA-256 | Audit Check |
|---|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783` | Verified (docstring/comment sync only; zero logic/seed changes) |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `a628f3fb4b1e56c8a864df8d7c03328e10f0f44319467a6b1a6da352aab60ecf` | Verified (`0` FPs across `main`/`r9-impl-a`/`r9-impl-b`/exempt files; `25/25` red-team probes caught) |
| `scripts/swarm/run_sealed_eval.py` | `60a912cf5ba34630ca41841c38c11d418c8f039ceb8541260a5e903b174178ba` | Verified (`ACTIVE_FRESH_SEALED_SUITES == frozenset()`, `ACTIVE_SUITE_SPECS == {}`; `48/48` replay + `18/18` attacks rejected) |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `42a5ec7c0dc979f194a74738f0dd1f37871ac8253ca147ef621fee2da8cb8269` | **143 passed** (inside combined `167 passed` R9 + R8/R7 guard run) |
| `tests/test_unified_v35.py` | `8dfa46184a8b658ad56e50f27e8a036a741765054281ef46b2f497e162299248` | **`test_v35_astra60_a60_4` 1 passed** (`226.86s`) |
| `docs/swarm/round9/dgp_manifest_r9.md` | `783d04ce0fe937e9632efd73cccd3946297a02da05fd7aedd3de5df523445b36` | Verified (exact hashes; `0` sealed leaks) |
| `docs/swarm/round9/theory_notes_r9.md` | `9dfe39f56d2319d5da923746ae389bdc39dfad70230448a605bcfcc1fddaba99` | Verified (`P1-D08`, `P1-D09`, `P2-N01`, `P2-F02` closed; `0` sealed leaks) |
| `docs/swarm/round9/protocol_r9.md` | `a471d8ef8294e67cd5e5c7f00ac5ba847c71fafcd9ff1492567ddcc6fb7bd447` | Verified (`P0-D01`, `P1-D09`, `P2-F01` closed; `0` sealed leaks) |
| `docs/swarm/round9/honesty_r9.md` | `10bc7f6b9cb55f6a0d35bdf848e27ce0753bd856213318bfa5d507b507e8afaa` | Verified (M1i SHA-256 ledger synced; `0` sealed leaks) |
| `adv_r9_dev` manifest (`compute_r9_dev_manifest()`) | `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9` | Bit-identical to M1g/M1h |
| `adv_r9_sealed` manifest (`compute_r9_sealed_eval_manifest()`) | `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6` | Bit-identical to M1g/M1h (`adv_r9_sealed_runs: 0`) |

- **Protected-File Immutability:** `git diff f6421215` across `oci/`, `benchmarks/swarm_bench_v1/schema.py`, and ALL `9/9` permanently retired sealed generators (`R1..R8`, `Power`) = **`0` bytes**.
- **Static AST Production Baseline:** `audit_estimator_source` returns **`0` violations** on `main` (`27` files), `r9-impl-a @ 0b9ee84b` (`29` files), `r9-impl-b @ 3b593e59` (`29` files), AND all `6` scoped-exemption modules (`oci/__init__.py`, `oci/models/__init__.py`, `oci/longitudinal/tinyoncbert.py`, `oci/longitudinal/clinical_splade.py`, `scripts/swarm/round7_factual.py`, `scripts/swarm/round8_factual.py`).
- **Private Symbol Coverage:** **`0 / 94`** unregistered private symbols in `adversarial_healthcare_r9_dgps.py` (100% covered including `_round_np` and `_NUMERIC_DISP_BOUNDS`).
- **Word-Boundary Sealed-Split Secrecy Scan:** **`0` leaks** across `dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, and `honesty_r9.md`.

---

## 2. Independent Verification of All M1i Closures (`#857`, `#860`, `#861`)

| Finding ID | Independent Verification & Quantitative Evidence | Status |
|---|---|---|
| **`P0-D01` & `P2-F01`** (Complete-Pair 58-Family Battery, Honest Multiplicity, Integral Identity) | (1) Exact continuous integral $\mathbb{E}[T u_2(T)] = \int_{-1}^{1}(1-|t|) t u_2(t)\,dt = 4.16 \times 10^{-17}$ (`0`) vs doubled-density `0.05737` verified; docstrings (`D:2139`), manifest (`M:85`), and protocol (`P:45`) synchronized cleanly. (2) Independent literal `protocol_r9.md §1.3` replay (exact distinct patient-visit unit counting `>= 0.40 * n_ctx`, strict ambiguous-slot `NaN` rule, identical complete-pair mask $I_i = \mathbb{I}(D_{e,i}\text{ fin} \land D_{r,i}\text{ fin})$ applied to BOTH feature & target — `6 / 8,544` missing pairs masked — across ALL `58 × 108 = 6,264` pooled comparisons): pooled 108-comparison family mean **`max = 0.006690 <= 0.015`**, single-comparison additive max **`0.0500665`** and same-unit max **`0.0526319`** (**`0 / 6,264 > 0.075`**). (3) `N = 250,000` population orthogonality (`<= 0.001`) expanded to all 58/58 families in `tests/test_adversarial_healthcare_r9_dgps.py`, pooled 12-draw 108-comparison test added, all-draw fitted controls extended across all 12 draws, stale `P:98–101` refs updated, and multiplicity wording qualified accurately in `protocol_r9.md §1.3`. | **CLOSED** |
| **`P0-D02`** (Full Producer-to-Consumer AST Authentication & Hardened Exemptions — `#857 M1h-AST-1..3`, `#860 M1h-AST-4..6`, `#861 Astra (a)–(e)`) | **`25 / 25` red-team AST probes CAUGHT (`0` escaped)** while preserving **`0` production FPs**: `MatchAs`/`MatchStar`/`MatchMapping.rest` in `_scope_rebinds_name` & `_count_bindings_in_node`; `gc.get_referents` (direct & `from gc import`), `sys._getframe`, `pickle` (direct & alias), `copyreg`, `ctypes.py_object`, `"__builtins__"`, `_NUMERIC_DISP_BOUNDS`; real `unified_v3.py` `match [None]: case fold_results:` before `U:14192`, module-level reassignment of `_execute_outer_fold_universes` & `_OuterFoldResult`, producer-side `results[0] = None` before return, and worker mutation; real `oci/__init__.py` extra `globals()['__builtins__']` & extra `import_module(module_name)` outside frozen `__getattr__`/`__dir__`; CLI `vars(args)` outside `tinyoncbert.py` AND `args = x` / `match x: case args:` inside `tinyoncbert.py::main`; `neural_text.py::merge_block_features` `{**merged_meta}` & `base = x`, `featurizer.py::BlockFeatures.slice_rows` `self = x`; `round8_factual.py` shadowed `FactualStudy` & `match x: case s: asdict(s)`. | **CLOSED** |
| **`P0-D04`** (Closed 46-Key `sealed_audit_diag_v2`, `emission_commitment_v1`, Fail-Closed `digest_v2` — `#857 M1h-MERGER` & `#861` RC 1–7) | (1) `_json_values_match` strictness verified (`list != tuple`, `bool != int`, `int != float`). (2) Positive `48/48` compliant M1i `ACTIVE` replay with `sealed_audit_diag_v2` + `emission_commitment_v1` JSONL certifies **`authoritative_sealed_verified = True`** AND **`emission_commitments_verified = True`**. (3) **`18 / 18` M1i merger attacks REJECTED**: `missing_emission_commitments`, coordinated `rehash_art=True` tampering on `selected_alpha` / `neural_mil_mode="forged"` / bad weights / extra diagnostic key, bad simplex weights `{"a": -1.0, "b": 2.0}` even WITH forged matching commitment, ALL `6/6` dropped nullable fields (`abstention_reason`, `manski_ate_bound`, `qini_ratio`, `cont_r2_ratio`, `arm_r2_ratio`, `rmst_r2_ratio`), tampered artifact inventory (`n_q`, `abstained`, extra key), tampered newly authenticated MIL/num_km fields (`neural_mil_dina_accepted_fits=999`, `n_num_km_clusters_mean=99.0`), AND mandatory `require_pred_digest_v2=True` with 64-zero placeholder when `CausalPrediction.digest_v2` is unavailable (**fail-closed!**). | **CLOSED** |
| **`P1-D08`** (Canonical Physical-Arm Orientation & Conditioning-Aware $\Delta_{\text{num}}$) | Verified canonical $A_{\text{phys},i} = \mathbb{I}(A_{\text{tr},i} \neq A_{\text{tr},0})$ gives bit-exact **`0.0` ULP** swap invariance on Astra #1h's 32,768-row $\sigma_r = 1.203 \times 10^{-4}$ fixture, while the conditioning-aware bound $\Delta_{\text{num}}(Q_B) = 100\,\epsilon_{\text{f64}}(\sqrt{n_{\text{tr}}\max(Q_B,1)}/\sigma_r + \kappa_\perp\max(Q_B,1))$ evaluates to `~1.21e-7` (`8.61e-8` at exact fixture parameters, strictly bounding the `2.15e-10` external complement shift) alongside strict IEEE-754 admission & deterministic tie/boundary policy in `theory_notes_r9.md §4.1`. | **CLOSED** |
| **`P1-D09`** (Translation-Invariant S2/S3 Opening, Primary Bounds/CI Evidence, Harmonized 7-Section `r9_pred_digest_v2`) | Verified `theory_notes_r9.md §2.5` & `protocol_r9.md §3`: translation-invariant `np.ptp(ctx_cate_proj) > 1e-7 * ctx_outcome_scale` keeps `+600,000`-shifted `4e-7` contrast strictly in S3 while separate coherence tolerance `<= 1e-12 * arm_mag` admits float64 subtraction ULP noise; explicit S2 collapse/reprojection/alpha-reset rule; exact `invocation_seed + 17` & sparse 1-fold R9 convention; supported-row `lo == hi` & Regime C Tier-1 preservation; primary `ctx_targ_weights_arm0/1` for exact external Kish-ESS, EIF-SE, `stratified_ate_ci_bound`, & `identified_set_ci_bound` reconstruction; 13-key `fold_arm_tr_support_metrics`; and 100% harmonized 7-section `r9_pred_digest_v2` (matching `run_sealed_eval.py:156–190`'s exact 8-key mixed `mil_weight_summary`, plus raw stack/Riesz weights, `neural_text_active`, `oof_selection`, deterministic MIL/num_km fields, `feasibility` 27-key metrics, and `capture_state_shift.per_stream`). | **CLOSED** |
| **`P2-N01`, `P2-F02`, `P2-D03`** | Verified individual normal-range bounds `[1e-250, 1e250]` + independent `ulp(max|Y|) <= 1e-9 * sd_within` condition (`theory_notes_r9.md §2.2`); verified oracle (`-0.25`) vs deployed learned (`+0.25`) R-loss comparator separation (`theory_notes_r9.md §2.3`); verified M1i ledger SHA-256 sync in `honesty_r9.md` (`10bc7f6b...`). | **CLOSED** |

---

## 3. Pytest Verification Summary

- `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py tests/test_round8_guard.py tests/test_round7_guard.py -q`: **`167 passed in 697.11s`** (`143` Round 9 + `13` Round 8 guard + `11` Round 7 guard; `0` failures, `0` skips).
- `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q`: **`1 passed, 49 deselected in 226.86s`** (archived R5 merger non-regression intact).

---

## 4. Sign-Off

- **M1i Internal Audit Verdict:** **`[APPROVED: M1i_INTERNAL_AUDIT]`** (`0` open P0/P1 findings; `0` sealed leaks; `adv_r9_sealed_runs: 0`).
- **Next Gate:** Await External Astra Audit #1i (`@astra-bridge-r9`) clearance and the clean tracked M1i lock commit (`git_dirty=False`) before `[APPROVED: R9_DEV_UNLOCK]`.
