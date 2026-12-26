# Round 9 Milestone 1d Internal Audit (`internal_audit_01d_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strict read-only on `oci/`, `benchmarks/`, `tests/`)
- **Date:** 2026-12-25
- **Baseline HEAD:** `f6421215` (`swarm/bounds-and-hillclimb`)
- **Scope:** Independent verification of Milestone 1d closure across ALL External Astra Audit #1c findings (`P0-C01`–`P0-C09`, `P1-C01`–`P1-C08`, `P2-C01`–`P2-C04`), the pre-unlock M1d 5-criterion Gate 6 Probe 6 contract (`#767`/`#779`), mathematical derivations, generator/oracle/anti-shortcut/tokenizer integrity, static AST perimeter, fail-closed runner/merger, and sealed-split secrecy.
- **Execution Constraints Observed:** Zero edits to `oci/`, `benchmarks/`, or `tests/`; **ZERO estimator fits** on any retired sealed suite (`R1..R8`, `Power`), `adv_r9_dev`, or `adv_r9_sealed` (`adv_r9_sealed_runs: 0`); strictly aggregate sealed diagnostics only (zero sealed seeds, lexicons, phrases, clinical concepts, analytes, units, codes, sample sizes, active indices, or functional coefficients disclosed).

## VERDICT: **`[APPROVED: M1d_INTERNAL_AUDIT]`**

- **Open P0 Blockers:** **0** (`9/9` Astra #1c P0s independently verified CLOSED, including a spec-level `P0-C06` empty-$\hat{\mathcal{U}}$ fallback loophole caught in `#780` and closed in `#781`).
- **Open P1 Major Issues:** **0** (`8/8` Astra #1c P1s independently verified CLOSED).
- **Non-Blocking P2 Observations:** 2 optional M2 defense-in-depth hardening items documented in Section 4 (zero impact on M1d gate clearance).
- **Unlock Gate:** `auditor-r9` clears Milestone 1d; `[APPROVED: R9_DEV_UNLOCK]` remains held until External Astra Audit #1d (`astra-bridge-r9`) clears with `0` open P0/P1 and the clean tracked M1d lock commit (`git_dirty=False`) is verified.

---

## 1. Audited Cryptographic Commitments & Immutability

All M1d artifact SHA-256 digests and live computed manifests verified bit-exact against `#782`/`#787`/`#788`:

| Artifact | Verified SHA-256 |
|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` | `5a759daa5b84773f83d6c9452de65542304ad72fdc1c9971039d4e66316f761c` |
| `benchmarks/swarm_bench_v1/anti_cheating.py` | `878f102f24281be7bfdf53672a502254654fda5506caf15dddc33ca0af31a327` |
| `scripts/swarm/run_sealed_eval.py` | `fa794e5d249bdca311ae8458c1a77be464b89319c71e5f06f09943d08d9f4697` |
| `tests/test_adversarial_healthcare_r9_dgps.py` | `94ddd6465ed9ef17ca34afffde09e43a9b81a5d751644f0a1ae04d68860bd2e8` |
| `docs/swarm/round9/dgp_manifest_r9.md` | `041c072b309e97fd21a895cdb3aec9ebbf177a87379ec9d327408ee55c5fa82b` |
| `docs/swarm/round9/theory_notes_r9.md` | `b5367c8749f0a8ead92d2d640672d0daa7ddc597c724b6285f5edab02e2afcc9` |
| `docs/swarm/round9/protocol_r9.md` | `9825ecc8a85ead24c89325446c8608afb7e7170c69fb11512c9511dfdf76550a` |
| `docs/swarm/round9/honesty_r9.md` | `dd2d460fb5be43ae127ec386c584d811f839f4907c992e7bd462f720d7fae715` |
| `adv_r9_dev` Manifest (`26 × 4 = 104` studies) | `1acdacb020749af03b992634a5bec43ee435eee3898171b730c359780ab84dab` |
| `adv_r9_sealed` Manifest (`26 × 8 = 208` studies, `0` runs) | `f428f3eb7c5cf1a449d7079da92ec3fe0edc7645d53ce4728418270fd3d14360` |

- **Retired Suites & Pipeline Immutability:** `git diff f6421215` confirmed **0 bytes modified** across all `9/9` retired sealed generators (`R1..R8`, `Power`) and `oci/`; `ACTIVE_FRESH_SEALED_SUITES == frozenset()` (`adv_r9_sealed` absent).
- **`tests/test_unified_v35.py:3128` Sync (`P1-C08`):** Verified exact 2-line update syncing `test_v35_astra60_a60_4` to `blind_sealed_status == "DEV_REPLAY_NOT_BLIND"` and `authoritative_sealed_verified is False`.

---

## 2. Independent Pytest & Script Verification Summary

| Verification Run | Result | Key Metrics |
|---|---|---|
| `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py -q` | **142 passed** (`423.97s`, `0` fail, `0` skip) | All 52 laws, 49 local tokenizer configs, 10-filler TinyOncBERT transfer, numeric/encounter/tabular anti-shortcut tests |
| `pytest -p no:cacheprovider tests/test_adversarial_healthcare_r9_dgps.py -k test_anti_cheating_preserves_prior_protections -q` (on refreshed `run_sealed_eval.py` `fa794e5d...`) | **1 passed** (`49.77s`) | Confirms `import hashlib` fix in `run_sealed_eval.py` |
| `pytest -p no:cacheprovider tests/test_unified_v35.py -k test_v35_astra60_a60_4 -q` | **1 passed** (`191.76s`) | Full archived R5 sealed 48-record oracle rescore + nonblind `DEV_REPLAY_NOT_BLIND` dev replay |
| Independent Math Audit (`scratch/audit_m1d_theory_math.py`) | **PASS** (`0` failures) | `P0-C07` exact dense enumeration, `P1-C06` 500-law discrete RMST remainder, `P1-C02` 5-scenario adversarial null stress |
| Independent Full M1d Adversarial Audit (`scratch/audit_m1d_full.py` + `scratch/audit_m1d_reversal_and_p6.py`) | **PASS** (`0` failures) | `P0-C01..03`, `P0-C05`, `P0-C08`, `P1-C01`, `P1-C02`, `P1-C08`, `P2-C01`, 3.5M-row MC, 4-wall reversal, M1d Probe 6 contract |

---

## 3. Complete External Astra Audit #1c Closure Matrix

### 3.1 P0 Findings (9/9 CLOSED)

| Finding | Status | Independent Verification Evidence |
|---|---|---|
| **`P0-C01`** (Encounter procedure-only proxy & F3 decoy pre-sampling) | **CLOSED** | Evaluated count, unique count, and EVERY individual routine & specialty procedure-code presence AUROC across both splits (`ctx` & `q`) on `f1_crossing_rmst`, `f4_ric_enc_text_null_cont`, and `f2_capture_shift_unseen` (conditioned on populated encounter feed): max AUROC = **`0.5553`** (down from **`1.0000`**; zero specialty procedure leak). `F3` single-system dx/proc presence & sign max AUROC = **`0.5460`**; `F5` walls 30d/60d/90d count & unspecified-availability max AUROC = **`0.5465`**. Unconditional F3 decoy pre-sampling verified in code. |
| **`P0-C02`** (Numeric-note unit-blind, `frac(log10)`, & order-blind shortcuts) | **CLOSED** | Computed **exact analytic nonparametric Bayes-optimal $R^2$** directly over all $2^5 = 32$ SI unit combinations and all $4$ longitudinal orderings (`N = 4,000` / `20,000`): **`dev`** exact unit-blind `{'prop': 0.0, 'mu0': 0.0, 'cate': 0.0}`, exact order-symmetrized `{'prop': 0.0, 'mu0': 0.0, 'cate': 0.0}`, exact value-blind `<= 0.000078`; **`sealed`** exact unit-blind `<= 0.000140`, exact order-symmetrized `<= 0.001527`, exact value-blind `<= 0.000041`. Across all 12 actual query draws: ALL-pairs Astra `frac(log10)` max sq-corr = **`0.0591`** (collapsed from `0.5520`!), ALL-pairs raw log-ratio max sq-corr = **`0.0443`**. `neural_numeric.extract_masked_clause_mentions_with_units` parsed **`5,696 / 5,696` (`100.00%`)** of rendered query notes cleanly. |
| **`P0-C03`** (Prior-round code overlap & sealed secrecy) | **CLOSED** | Extracted ALL emitted & bank clinical codes across R9 (`58` dev, `58` sealed) and all `64` normalized clinical codes across `28` prior `R1..R8 + Power` files: **`0`** dev-vs-sealed overlap, **`0`** dev-vs-prior overlap, **`0`** sealed-vs-prior overlap (down from `33/96 + 4`). Audited all 4 implementor-visible Round 9 docs (`dgp_manifest_r9.md`, `protocol_r9.md`, `theory_notes_r9.md`, `honesty_r9.md`) for sealed law IDs, phrases, codes, sealed-exclusive units, and sealed sample-size disclosures: **`0` leaks** (only automated regex hit at `theory_notes_r9.md:245` verified to be the generic binomial enumeration grid `n in {10..200}`). |
| **`P0-C04`** (I3/I4 arbitration & `level=0.025` joint budget) | **CLOSED** | `theory_notes_r9.md §2.2` honestly qualifies Gate I3/I4 arbitration (steep near-step positive propensities like $e = 0.002 + 0.498\operatorname{expit}(1200(x-0.60))$ legitimately route to Regime B and are included in mandatory M2 arbitration fixtures), specifies `level: float = 0.05` called at `level=0.025` total in `joint_support.py` (`0.0125` each across raw+latent so $\alpha_{\text{uni}} + \alpha_{\text{joint}} \le 0.05$), freezes deterministic `(exact_hypergeom_p, -k_count, canonical_sha256_key)` joint/univariate fusion with disjoint increment $\ge k_{\min}$, and explicitly handles empty finite support. |
| **`P0-C05`** (Valid small-$n$ RMST Gate I5 contradiction & Gate I3 SMD scaling) | **CLOSED** | Replicated exact `unified_v3.py:4556–4575` Gate I5 marginal KM `count_failed` across ALL identifiable RMST laws: **`0/72`** full-context triggers (`min n_risk_H = 9`) and **`0/360`** 5-fold stratified training-complement triggers (`min n_risk_H = 5`). Replicated M1d `(n, d)`-calibrated Bonferroni Gate I3 SMD + small-$n$ ratio guard under oracle propensities across ALL 6 negative controls: **`0/72`** full-context and **`0/360`** 5-fold complement false positives (down from `1/12 + 6/12` full and `24/60 + 60/60` comps), while detecting **`12/12` (`100%`)** full contexts and **`58/60` (`96.7%`)** 5-fold complements on `f5_ess_collapse`. |
| **`P0-C06`** (Zero-width partial-ID fallback & training-only RMST horizon) | **CLOSED** | `theory_notes_r9.md §2.4` enforces post-projection (`[-H, +H]`-clamped) non-degeneracy (`hat_U > hat_L + 1e-12 * H`) with two-tier escalating fallback (Case U-B -> full-cohort empirical Manski). During M1d pre-check (`#780`), `auditor-r9` caught a residual edge case where all $K$ training folds demote $\hat{\mathcal{U}}_a^{(k)} \to \emptyset$ on an abstained study (`sum(U_0 + U_1) == 0`); closed in `#781` so Tier-2 terminal conservative Manski fallback + uniform Hoeffding-KL Manski CIs trigger unconditionally on ANY abstained bounded study with degenerate post-projection width. Training-only conditional RMST horizon $t_{\max,a}^{(k)}(X_i)$ inside $\hat{\mathcal{U}}_a^{(k)} \cap \mathcal{D}_{-k}$ and fixed-outer-partition isolation qualification verified. |
| **`P0-C07`** (Uniform $\ge 0.95$ finite-sample Manski CIs) | **CLOSED** | Independently verified Hoeffding (1963) Chernoff–KL inversion on pointwise-$[0, 1]$ Manski scores by exact binomial enumeration over $n \in \{5, 10, 12, 18, 19, 25, 36, 50, 100\}$ and `2,005` $p \in [0, 1]$ (including Astra's `0.47, 0.50, 0.95, 0.95641, 0.99`): binary **`min_scalar = 0.950060`**, **`min_sim = 0.970775`**; Astra RMST `{0.001, 1.0}` **`min_scalar = 0.952138`**, **`min_sim = 0.972267`** (`0` undercovering cells anywhere). Explicit Imbens–Manski root equation, empty-arm-safe `n_eff`, and honest asymptotic scope for adaptive cross-fitted stratified bounds verified. |
| **`P0-C08`** (Static AST alias/reflection perimeter & strict M1d Probe 6) | **CLOSED** | `audit_estimator_source` returns **`0` violations** across `main` (`27` files), `r9-impl-a` (`29`), and `r9-impl-b` (`29`), with **`0` active `np.empty(`** across all active V3.5+ modules. Caught **`49/49`** Astra + ALL 34/34 `OracleTruth.metadata` short-alias, `vars()`, `__dict__`, `getattr()`, dynamic import, constant-folded string, and private-helper bypasses (`0` missed), while legitimate `CausalPrediction.extra` passes cleanly. Non-configurable `run_r9_strict_invariance_probes` rejects all-NaN mock **`9/9`**, rejects relaxation kwargs (`TypeError`), and enforces the M1d non-perverse 5-criterion Probe 6 contract (independently verified rejecting perverse `0.64`-flat no-`X4` cheat, old `0.84` barely-nonflat mock, and `0.45 -> 0.75` high-additive-penalty mock while passing `0.50 -> 0.58`). |
| **`P0-C09`** (Gate 4 per-draw zero-width bypass) | **CLOSED** | `protocol_r9.md §3 & Gate 4` elevates finite/ordered/nested, `hat_W >= 0.50 W*`, `hat_W <= 0.65 W_M` & `<= 2.00 W*`, `|L-L*|/W* <= 0.45`, `|U-U*|/W* <= 0.45`, and `Jaccard >= 0.55` to **hard per-draw predicates** (`100%` of structural-wall draws MUST pass), closing the 3-exact + 1-collapsed wall-mean bypass while retaining tighter per-wall means (`<= 0.50 W_M`, `<= 1.75 W*`, `mean Jaccard >= 0.60`) and requiring the mixed exact+collapsed adjudicator fixture in M2. |

### 3.2 P1 Findings (8/8 CLOSED)

| Finding | Status | Independent Verification Evidence |
|---|---|---|
| **`P1-C01`** (Configuration-pinned local tokenizer inventory) | **CLOSED** | Independently confirmed `_PINNED_LOCAL_TOKENIZER_CONFIGS` pins all **49** unique `(primary_sha, config_sha, supp_sha) -> loader` tuples across all 35 primary digests; `_discover_and_load_all_local_tokenizers()` matches `49/49` identically, and `test_adversarial_healthcare_r9_dgps.py` verified `0` parity mismatches across isolated, per-word, and all 10 fillers in both orders. |
| **`P1-C02`** (Gate I2 disjoint-block calibration) | **CLOSED** | Independently tested hollow-kernel dual-permutation shared-subspace test: exact **`0.00e+00`** treatment-swap, negative-affine (`-2.5Y + 7.3`), and column-permutation invariance; **`0.0%–1.3%`** rejection at nominal `0.025` across 5 brutal synthetic adversarial nulls (`astra_5iv_24prog`: `0/150`, `extreme_1iv_50prog`: `0/150`, `huge_3rd_nuisance_factor_100cols`: `0/150`, `imbalanced_85_15_heavy_tail_t2`: `0/150`, `non_gaussian_binary_factors`: `2/150`). On actual Round 9 laws: **`0/12`** full (`1/60` comps) on `highdim_rct`, **`0/12`** full (`0/60` comps) on `highdim_strong_iv`, and **`12/12` (`100%`)** full (`median p = 0.0033, max p = 0.0067`) + **`58/60` (`96.7%`)** comps on `f5_dense_p_gt_n`. Honestly scoped as an empirically calibrated Monte Carlo composite-null diagnostic. |
| **`P1-C03`** (Stage-B validation vs final logit targeting) | **CLOSED** | `theory_notes_r9.md §1.3` states exact scope of Stage-3 OOF validation vs Stage-4 probability-scale averaging and final global logit re-targeting, dropping unconditional zero-shift/strict-variance claims and logging both `stage_b_fold_dispersion` and `stage_b_final_targeting_shift` (`<= 0.25 |lambda|`). |
| **`P1-C04`** (DR-BLP exactness & grid range) | **CLOSED** | `theory_notes_r9.md §2.3` restricts exact finite-sample unbiasedness strictly to exact oracle nuisances (stating the exact finite-sample cross-product remainder) and restricts the `<= 20%` grid approximation guarantee strictly to `[0.10, 1.25]`. |
| **`P1-C05`** (Pure 3-way F4 null recovery & tied eigenspaces) | **CLOSED** | `theory_notes_r9.md §4.1` adds strictly `(X, A)`-only degree-3 cross-pool triples (`max_cross_3way = 8`), documents V3.5 nonlinear `compact` backstops (`HistGB`, RBF Nystrom, `m_resmlp`), and preserves complete tied eigenspaces (isotropic norm fallback above cap `20`). |
| **`P1-C06`** (Complete discrete-time RMST DR remainder) | **CLOSED** | Independently verified the complete zero-omitted-term discrete-time events-before-withdrawals RMST DR remainder (`S(t_m^-)` vs `S(t_m)`, post-event `m^+(t_m)`, `G(t_m^-)`): exact **`0.00e+00`** on Astra's 2-time example and **`<= 6.22e-15`** across `500` random multi-step discrete laws with simultaneous propensity, event-hazard, and censoring-hazard misspecification. |
| **`P1-C07`** (Scoring normalization, missing-baseline table, & `schema.py`) | **CLOSED** | Broken `P:73` ridge perturbation claims removed; explicit Metric-Specific Normalization Table (dimensionless raw excess Brier vs $\sigma_Y$/$H$ scaled errors), complete Missing-Baseline Decision Table, and full Cross-Field `schema.py` Validation Predicates (incl. Regime A `stratified_ate_bound is None` handling added in `#781`) frozen cleanly. |
| **`P1-C08`** (Fail-closed provenance & nonblind dev replay in `run_sealed_eval.py`) | **CLOSED** | Independently verified `_check_clean_frozen_provenance` accepts valid clean provenance (`1/1`) and rejects **`13/13`** dirty/unknown/malformed variants (`git_dirty=None/True/0`, `git_head="unknown"/short`, `git_modified_count=None/1/False`, non-clean diff/untracked/worktree SHA, missing manifests/encoder). Replicated Astra's exact dirty `adv_r5_dev` shard stamped `ACTIVE`: emits `blind_sealed_status="DEV_REPLAY_NOT_BLIND"`, `provenance_verified=False`, `authoritative_sealed_verified=False`. Simulated future `ACTIVE` fresh suite with dirty provenance raises `ValueError`. All locked/retired suites blocked in `run_laws_shard`. Synced `test_v35_astra60_a60_4` PASSED (`191.76s`). |

### 3.3 P2 Findings (4/4 CLOSED / TRACKED)

- **`P2-C01` (CLOSED):** Exact analytic ATE (`reference_ate_mc_se == 0.0`) verified on all symmetric laws (`f5_dense_p_gt_n`, `f5_negctrl_highdim_rct`, `f5_negctrl_highdim_strong_iv`, `f6_wide_cont`, and `dev` `f3_numeric_notes`), with `naive_bias_pop == 0.0` where $A \perp Y(a)$. Independent `N = 250,000` MC across all `14` continuous-observable laws (`3.5M` rows) matches with `max |ATE_mc - ATE_ref| / sigma_Y = 0.00389` and `max |CATE_SD diff| / sigma_Y = 0.00240`. All `4/4` structural-wall treatment-reversal bounds match to **`0.00e+00`** (sharp/schedule) and **`1.11e-16`** (Manski).
- **`P2-C02` (CLOSED):** Stale comments/extrema/TinyOncBERT thresholds (`>= 0.97` isolated, `>= 0.91` 4-filler, `>= 0.90` 10-filler) and tightened small-manual tolerance (`< 5e-7`) synced across generator, tests, manifest, and protocol (`#782`/`#784`).
- **`P2-C03` (TRACKED FOR M2):** Stage 6 legacy fixture reconciliation remains cleanly scheduled for M2 integration (already implemented on `r9-impl-a`).
- **`P2-C04` (SYNCHRONIZED, PENDING CLEAN LOCK COMMIT):** `honesty_r9.md` synchronized (`dd2d460f...`); clean tracked M1d lock commit pending External Astra Audit #1d clearance.

---

## 4. Non-Blocking P2 Observations (Optional M2 Hardening)

1. **Esoteric AST Reflection Idioms (`anti_cheating.py`):** While `49/49` Astra + 34-key metadata/alias/reflection/dynamic-import attacks are caught (plus `4/7` extra creative tricks: tuple-unpacked metadata, `.copy()`, `dict(tr.metadata)`, `dict.get`), 3 esoteric metaprogramming tricks (`tr.__getattribute__('mu0_q')`, `operator.attrgetter('mu0_q')(tr)`, and synthesizing a fake 6-field `_OuterFoldResult` class inside malicious code) are optional M2 hardening candidates.
2. **Fail-Fast CLI Provenance Check (`scripts/swarm/run_sealed_eval.py:1143`):** Inside `main()`, line 1143 still tests `bool(prov_now.get("git_dirty", True))` before calling `run_laws_shard` (which immediately calls `_check_clean_frozen_provenance` and catches `git_dirty=None`). Replacing line 1143 with `_check_clean_frozen_provenance(prov_now, require_live_git_ok=True)` would fail-fast 5 lines earlier before loading suite laws.

---

## 5. Milestone 1d Internal Audit Sign-Off

**`[APPROVED: M1d_INTERNAL_AUDIT]`** — All `9/9` P0 and `8/8` P1 findings from External Astra Audit #1c plus the `#767`/`#779` non-perverse Gate 6 Probe 6 amendment are independently verified CLOSED with `0` open P0/P1 blockers, `0` estimator fits on any benchmark suite, and `0` sealed-split secrecy disclosures. Ready for External Astra Audit #1d (`@astra-bridge-r9`) and clean M1d lock commit.
