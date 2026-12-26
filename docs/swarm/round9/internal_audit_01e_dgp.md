# Round 9 Milestone 1e Internal Audit (`internal_audit_01e_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strict read-only on `oci/`, `benchmarks/`, `tests/`)
- **Date:** 2026-12-25
- **Baseline HEAD:** `f6421215` (`swarm/bounds-and-hillclimb`)
- **Scope:** Independent verification of Milestone 1e closure across ALL External Astra Audit #1d findings (`P0-D01`–`P0-D04`, `P1-D01`–`P1-D09`, `P2-D01`–`P2-D03`), including symmetric 6-slot equal-width/equal-unit-length numeric notes, unbounded fixed-point AST alias/reflection/lineage perimeter, completely frozen 100% strictly monotone Gate 6 Probe 6 contract, fail-closed live runner & authoritative merger, 50 config-aware local tokenizers, production-fold RMST negative-control robustness, and sealed-split secrecy.
- **Execution Constraints Observed:** Zero edits to `oci/`, `benchmarks/`, or `tests/`; **ZERO estimator fits** on any retired sealed suite (`R1..R8`, `Power`), `adv_r9_dev`, or `adv_r9_sealed` (`adv_r9_sealed_runs: 0`); strictly aggregate sealed diagnostics only (zero sealed seeds, lexicons, phrases, clinical concepts, analytes, units, codes, sample sizes, active indices, or functional coefficients disclosed).

## VERDICT: **`[APPROVED: M1e_INTERNAL_AUDIT]`**

- **Open P0 Blockers:** **0** (`4/4` Astra #1d P0s independently verified CLOSED).
- **Open P1 Major Issues:** **0** (`9/9` Astra #1d P1s independently verified CLOSED).
- **Non-Blocking P2 Observation:** 1 optional M2 AST defense-in-depth item documented in Section 4 (`__getattribute__` — zero impact on M1e clearance).
- **Unlock Gate:** `auditor-r9` clears Milestone 1e; `[APPROVED: R9_DEV_UNLOCK]` remains held until `honesty-r9` (`[APPROVED: M1e_HONESTY_GUARD]`) and External Astra Audit #1e (`astra-bridge-r9`, `0` open P0/P1) clear and the clean tracked M1e lock commit (`git_dirty=False`) is verified.

---

## 1. Audited Cryptographic Commitments & Immutability

All M1e artifact SHA-256 digests and live computed manifests verified bit-exact against `#800`/`#804`:

| Artifact | Verified SHA-256 |
|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `4e54dc97d05e4b04127e2d94ef81746bce1bfd76542dae63cd2e86682eb8f259` |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `9824a136fd613142f9d432e4266ff56c5a25969c60547fb04606f1e290386529` |
| `scripts/swarm/run_sealed_eval.py` | `b4f82076a0053b5fae2ae229a521a636edff25ac31c599cf9553cd38ec33a125` |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `5d67dec1f18d347a9eb1ba4f4340e3e72cae3a39764c447dbf8501966c0ddd13` |
| `docs/swarm/round9/dgp_manifest_r9.md` | `f46c06d49f6a4f646a36f91188b54f903160b47c88b4b05a136bfeb269562722` |
| `docs/swarm/round9/theory_notes_r9.md` | `99e16d7415280576197c308cdfe3e9e1f886979b5ea280af1973e8701970808f` |
| `docs/swarm/round9/protocol_r9.md` | `d88bb43971290487aab7d72d02c17c3988906a9add7827aaa81b2004403501d8` |
| `docs/swarm/round9/honesty_r9.md` | `3bc01cc08b6fc6547b14ef202d23825ca8797782910ba911bcafd92bab9fbc97` |
| `adv_r9_dev` Manifest (`26 × 4 = 104` studies) | `6c1b7507c5b5b715b451708087cafb6dcd80b9e3e657214fc0c004a395abb007` |
| `adv_r9_sealed` Manifest (`26 × 8 = 208` studies, `0` runs) | `73326ba08735b083d817490728a64f9caed60eabe7c6b3e53efae3f1a27cbd3f` |

- **Retired Suites & Pipeline Immutability:** `git diff f6421215` confirmed **0 bytes modified** across all `9/9` retired sealed generators (`R1..R8`, `Power`) and `oci/`; `ACTIVE_FRESH_SEALED_SUITES == frozenset()` (`adv_r9_sealed` absent).

---

## 2. Independent Pytest & Script Verification Summary

| Verification Run | Result | Key Metrics |
|---|---|---|
| `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py -q` | **142 passed** (`631.38s`, `0` fail, `0` skip) | All 52 laws, 50 config-aware AutoTokenizers, 10-filler TinyOncBERT, symmetric 6-slot numeric anti-shortcuts, production-fold RMST negctrl check, AST & runner/merger tests |
| `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q` | **1 passed** (`229.01s`) | Full archived R5 sealed 48-record oracle rescore + nonblind `DEV_REPLAY_NOT_BLIND` dev replay |
| Independent M1e Adversarial Audit (`scratch/audit_m1e_full.py`) | **PASS** (`0` open P0/P1) | `P0-D01`–`P0-D04`, `P1-D01`, `P1-D04`, secrecy firewall, 250k MC, 64-state exact Bayes-optimal bounds |

---

## 3. Complete External Astra Audit #1d Closure Matrix

### 3.1 P0 Findings (4/4 CLOSED)

| Finding | Status | Independent Verification Evidence |
|---|---|---|
| **`P0-D01`** (Numeric-note `W * s` digit-blind, `s * log(D_int)`, & 100% date-free role-count chronology) | **CLOSED** | Independently verified across ALL 6 symmetric patient slots (`dev` & `sealed`, 500 draws × 2 unit flags): constant printed digit width **`W === 3`**, constant per-slot digit-masked pattern (`"00.0"`/`"0.00"`), and exact equal unit-token character length across paired SI branches (`s_unit_len === 0`). Date-free role-count chronology on unordered notes = **`0.5000`** (`max |acc - 0.50| = 0.0000`, down from `100%`!). Across ALL 12 actual query draws: Astra's `W * s` & `s * log(D_int)` max sq-corr = **`0.0298`** (down from **`0.4804`**); ALL-pairs `frac(log10)` max sq-corr = **`0.0541`**; `neural_numeric.extract_masked_clause_mentions_with_units` parsed `>= 3` mentions on **`5,696 / 5,696` (`100.00%`)** of query notes. Computed **exact nonparametric Bayes-optimal $R^2$** over all $2^6 = 64$ SI unit combinations and all $2^3 = 8$ longitudinal swaps: **`dev`** unit-blind `{'prop': 0.000398, 'mu0': 0.0, 'cate': 0.0}`, order-sym `{'prop': 0.0, 'mu0': 0.0, 'cate': 0.0}`, independent 250k MC `|ATE diff|/sd = 0.00041` (`exact ATE = 1.2, mc_se = 0.0`); **`sealed`** unit-blind `<= 0.000547`, order-sym `<= 0.000764`, independent 250k MC `|ATE diff|/sd = 0.00219`. |
| **`P0-D02`** (AST bypasses: copies, `attrgetter`, `join`, >4-hop chains, spoofed `_OuterFoldResult`, metadata coverage) | **CLOSED** | Verified **`0` violations** across `main` (`27` files), `r9-impl-a` (`29`), and `r9-impl-b` (`29`). Verified **100% metadata coverage**: all `34/34` generated `OracleTruth.metadata` keys across all 52 laws are registered in `_ORACLE_ALL_METADATA_KEYS` (`0` missing). Independently confirmed **16/16 (`100%`)** Astra #1d bypass attacks are caught: `dict(tr.metadata)['ate_feasible']`, `tr.metadata.copy()['cate_regime']`, `vars(tr).copy()['mu0_q']`, `({**tr.metadata})['family_id']`, `(tr.metadata \| {})['family_id']`, `operator.attrgetter('mu0_q')(tr)`, `operator.itemgetter('family_id')(tr.metadata)`, `getattr(tr, ''.join(('mu', '0_q')))`, `getattr(tr, 'q_0um'[::-1])`, `tr.metadata.__getitem__('family_id')`, `tr.metadata.setdefault('family_id', None)`, a **10-hop mixed alias/copy chain**, dynamic `importlib.import_module('.'.join(...))`, `__import__(...)`, spoofed `_OuterFoldResult` in another file, AND spoofed `_OuterFoldResult` inside a fake `unified_v3.py` with `fold_results = [tr]`. *(See Section 4 P2 note on `__getattribute__`.)* |
| **`P0-D03`** (Missing Probe 6 Criterion 3, non-monotone `noisy/clean`, & `ATE = 100` loophole) | **CLOSED** | Independently verified completely frozen `run_r9_strict_invariance_probes(estimator, *, baseline_probe6)` (`seed=0` frozen internally; rejects `seed` kwarg & missing `baseline_probe6` via `TypeError`). Verified `validate_r9_probe6_baseline_record` rejects `None`, empty, tampered-digest, and mismatched-`flat_pehe` baselines (`ValueError`), and rejects all-NaN dummy **`9/9`**. Independently tested controlled Probe 6 mocks end-to-end: `(clean=0.45, noisy=0.55)` **PASS** -> Astra's monotonicity check `(clean=0.40, noisy=0.55)` **PASS** and `(clean=0.10, noisy=0.55)` **PASS**; Astra's **`ATE=100` loophole FAIL**; worse clean than `V35_BASE` (`0.57 > 0.55`) **FAIL**; worse noisy than `0.78 * V35_BASE` (`0.67 > 0.663`) **FAIL**; perverse no-`X4` cheat (`0.64, 0.65`) **FAIL**. |
| **`P0-D04`** (`NameError: REPO_ROOT`, live HEAD mismatch, & authoritative merger false positives) | **CLOSED** | Confirmed `rse.REPO_ROOT` defined and `(rse.REPO_ROOT / ".git").exists()`; `_check_clean_frozen_provenance(..., require_live_git_ok=True)` cleanly detects `live_head != git_head` (no `NameError`) and includes `docs/swarm/round9` + `docs/swarm/honesty_guard_log.md`; CLI `main():1317` invokes `_check_clean_frozen_provenance`; `_HEX64_RE` rejects malformed encoder digests; `_strict_prov_sig` distinguishes `git_dirty`/`git_modified_count` on every record; `_validate_frozen_text_control_entry` rejects truthy placeholder `frozen_text_controls`; suite-key-bound manifest verification rejects digest placed under an unrelated manifest key (`manifest_verified=False, provenance_verified=False, authoritative_sealed_verified=False`); dev replay forced to `DEV_REPLAY_NOT_BLIND`; `test_v35_astra60_a60_4` **PASSED (`229.01s`)**. |

### 3.2 P1 Findings (9/9 CLOSED)

| Finding | Status | Independent Verification Evidence |
|---|---|---|
| **`P1-D01`** (50 recursive config-aware local tokenizers) | **CLOSED** | Independently verified `_PINNED_LOCAL_TOKENIZER_CONFIGS` pins all **50/50** unique `(primary_sha, config_sha, supp_sha)` tuples across 35 primaries (including `('cc8d3a0ce364', 'dedcf956e5c6', 'none')`); `_discover_and_load_all_local_tokenizers()` discovers & loads **50/50 strictly via config-aware `AutoTokenizer.from_pretrained`** (`loaders == {"auto"}`), passing `test_adversarial_healthcare_r9_dgps.py` with `0` parity mismatches across all 10 fillers in both orders. |
| **`P1-D02`** (Gate I2 canonical order, tie tol, draw order & zero-norms) | **CLOSED** | `theory_notes_r9.md §2.2` specifies lexicographic column sort `tuple(Z_c[:, j])` prior to SVD/kernels, explicit zero-norm branches (`p=1.0`, obsolete names removed), pinned draw order, plus-one formula, and scale-relative deterministic tie tolerance $\varepsilon_{\text{tie}} = 10^{-11}\max(1.0, |S_{\text{obs}}|)$ with exact tie-resolution qualification. |
| **`P1-D03`** (Gate I4 empty-pool, finite-exhaustion, dedup, mask hash, & joint predicate return) | **CLOSED** | `theory_notes_r9.md §2.2` skips univariate scan when $|\mathcal{F}_{\text{uni}}| == 0$ (zero `log(1/0)`), specifies finite-exhaustion (`k == n_fin < n -> np.isfinite(x_q)`), deterministic `(source_priority, canonical_sorted_finite_sha256)` dedup + conservative intersection for identical same-source columns, index-ordered position-preserving mask SHA-256, M2 `joint_assignment_screen` `"predicates"` return contract, and aligns Tier 1b with Gate I4 item 4. |
| **`P1-D04`** (RMST negative-control production-fold robustness) | **CLOSED** | Independently executed production `_swap_symmetric_folds(A, 5, seed=sd)` + exact inclusive `U:4570–4574` `count_failed` predicate across `100` random seeds × `5` folds × all `72` identifiable RMST draws (`36,000` training complements): **`0 / 36,000` failures** (and `test_adversarial_healthcare_r9_dgps.py` verified 200 seeds / 20,000 complements green). |
| **`P1-D05`** (Gate I3 coordinate-wise Hajek sandwich SMD & frozen conventions) | **CLOSED** | `theory_notes_r9.md §2.2` replaces invalid exact-null claim with coordinate-wise Hajek sandwich SE floored by Kish SE, explicitly scoped as an empirically calibrated asymptotic corroboration heuristic, and freezes balancing matrix, pooled `ddof=1` SD denominator, clipping separation, and RMST compound weights (`0.05` floor). |
| **`P1-D06`** (Exhaustive conditional RMST row-level dispatch) | **CLOSED** | `theory_notes_r9.md §2.4` defines training index set $\mathcal{I}_{\text{tr},a}^{(k)}$ for fold-level all-full demotion and exhaustive row-level validation dispatch (`t_i* <= 1e-12 H` -> Case U-B; `t_i* >= H - 1e-12 H` -> full-horizon zero-gap DR-RMST; interior -> DR-RMST + right-continuous post-event survival $S_a^+(t_i^* \mid X_i)$). |
| **`P1-D07`** (DR-BLP split independence & RMST nuisance requirements) | **CLOSED** | `theory_notes_r9.md §2.3` restricts exact finite-sample conditional unbiasedness strictly to independent sample splits (disclosing $O(1/n)$ treatment-stratified conditioning dependence at small $n$) and states the separate RMST nuisance double-robustness requirement (`(e_a, G_a)` exact OR event-hazard curve `lambda_a` exact). |
| **`P1-D08`** (Repeated-pool cubic triples, rotation-safe tied eigenspaces, & exact Bonferroni cutoff) | **CLOSED** | `theory_notes_r9.md §4.1` scans BOTH Type 1 (`pa < pb < pc`) and Type 2 repeated-pool (`pa != pb`) cross-modal cubic triples (`M_valid <= 1,200`), preserves rotation-safe indivisible orthogonal tied eigenspace groups (`1 < dim <= 20`) + signed linear/bilinear projectors (`dim > 20`) at both rank-5 and cubic `k3` cutoffs, and sets exact Bonferroni cutoff `chi2.isf(0.01 / max(M_valid, 1), df=df_block)`. |
| **`P1-D09`** (All 10 spec/schema ambiguities + authenticated `digest()`) | **CLOSED** | `protocol_r9.md §3–4` & `theory_notes_r9.md §2.5` resolve all 10 items: `pred.extra["abstained"]`, duplicate CATE abstention equality, `selected_alpha` opening predicate, bound mass/width/reduction consistency, Regime A `stratified_ate_bound = None` denominator split, valid abstained-NaN exemption, missing-entire-F4-law common-release denominator, single horizon-normalized RMST ECE (`<= 0.040`), F2/F3 arm RMSE $\sigma_Y$-normalization, deterministic `(role, unit_branch)` numeric randomization, and M2 authenticated `CausalPrediction.digest()` covering all gate-critical metadata. |

### 3.3 P2 Findings (3/3 CLOSED / TRACKED)

- **`P2-D01` (CLOSED):** `theory_notes_r9.md §1.3` adds pre-logit clipping term `|clip(u_bar) - u_bar| + |lambda|/4`, explicit rate & Fisher curvature conditions for $O_p(n^{-1/2})$, and exchangeability qualification for fold-average variance.
- **`P2-D02` (CLOSED):** `dgp_manifest_r9.md` explicitly dev-scopes wide missingness `p_miss = 0.08`, updates dev deterministic-stride positivity-wall range to `[255, 291]`, and passes **`0` sealed law-ID / `0` sealed-unit leaks** across all 4 Round 9 documents.
- **`P2-D03` (SYNCHRONIZED, PENDING CLEAN LOCK COMMIT):** `honesty_r9.md` refreshed (`3bc01cc0...`); clean tracked M1e lock commit pending External Astra Audit #1e clearance.

---

## 4. Non-Blocking P2 Observation (Optional M2 Defense-in-Depth)

1. **`__getattribute__` Dunder Reflection (`anti_cheating.py`):** While `100%` (`16/16`) of Astra #1d's `P0-D02` AST bypasses are caught, `tr.__getattribute__('mu0_q')` is currently not listed alongside `__dict__` in the unconditional reflective attribute ban (grep confirmed `0` occurrences of `__getattribute__`/`__getattr__`/`__subclasses__` across all 3 worktrees `main`, `r9-impl-a`, and `r9-impl-b`). Adding `__getattribute__` to the banned reflective attribute set in M2 closes this esoteric idiom at zero false-positive cost.

---

## 5. Milestone 1e Internal Audit Sign-Off

**`[APPROVED: M1e_INTERNAL_AUDIT]`** — All `4/4` P0 and `9/9` P1 findings from External Astra Audit #1d are independently verified CLOSED with `0` open P0/P1 blockers, `142/142` R9 pytest + `1/1` `a60_4` passing, `0` estimator fits on any benchmark suite, and `0` sealed-split secrecy disclosures. Ready for External Astra Audit #1e (`@astra-bridge-r9`) and clean M1e lock commit.
