# Round 9 Milestone 1 Internal Audit Report: Protocol & Adversarial DGP Suite (`internal_audit_01_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, `tests/`)
- **Audit Date:** 2026-12-25
- **Audited Artifacts:**
  - `docs/swarm/round9/theory_notes_r9.md` (post-`#731` / `#734` revisions)
  - `docs/swarm/round9/protocol_r9.md` (post-`#731` revisions)
  - `docs/swarm/round9/dgp_manifest_r9.md`
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` (SHA-256 `661db027d9d89a9fb899732e9143e31adde131b9824ab8bea2028cdfd2a8e468`)
  - `tests/test_adversarial_healthcare_r9_dgps.py`
  - `benchmarks/swarm_bench_v1/anti_cheating.py`
- **Audit Mode:** Strictly read-only, **ZERO estimator fits** on `adv_r9_dev`, `adv_r9_sealed`, or any retired sealed suite (`R1..R8`, `Power`). `adv_r9_sealed_runs: 0`.

---

## 1. Overall Verdict: **HOLD (`DO NOT UNLOCK adv_r9_dev` YET)**

The mathematical architecture (`theory_notes_r9.md`, `protocol_r9.md`), oracle exactness across all 44 laws, retired-suite immutability, multi-HF-tokenizer parity, and `dgp_manifest_r9.md` sealed firewall are **strong and independently verified**.

However, independent code auditing, frozen-encoder semantic transfer testing (`TinyOncBERT`), Bag-of-Words shortcut attacks, and multi-draw finite-sample diagnostics uncovered **4 critical (`P0`) and 3 major (`P1`) defects in `adversarial_healthcare_r9_dgps.py`** (including 4 novel findings beyond `honesty-r9`'s `#735` audit, while independently reproducing all of `M1-H1`–`M1-H5`). All `P0`/`P1` findings MUST be patched and re-verified before `[APPROVED: R9_DEV_UNLOCK]`.

---

## 2. Independent Verification Summary (What Passed Cleanly)

| Audit Check | Scope | Result | Evidence |
|---|---|---|---|
| **Independent $N=200{,}000$ Monte Carlo Oracle Audit** | All 44 laws (`22` dev + `22` sealed, generator-only) | **PASS** | `0` oracle mismatches: max `\|mc_ate - ref.ate\| / scale = 0.0042`, max `scale_rel_err = 0.0048`, max `manski_err / scale = 0.0036`, max `sharp_err / scale = 0.0025` |
| **Pytest Suite Execution** | `tests/test_adversarial_healthcare_r9_dgps.py` | **PASS** | `122 passed in 54.57s` (`0` failed, `0` skipped) |
| **Retired Sealed Suite Immutability** | All `9` prior generator files (`R1..R8`, `Power`) | **PASS** | `9/9` SHA-256 bit-exact match against `honesty_r9.md` |
| **Static AST & Governance Perimeter** | `oci/swarm_pipeline/` (`27` files) + `anti_cheating.py` R9 blocklist | **PASS** | `0` AST violations; all `R1..R8`/Power locks intact; R9 sealed identifiers/prefixes blocked |
| **Manifest Firewall (`dgp_manifest_r9.md`)** | Automated scan for sealed law IDs, RNG roots, specialty codes, channels, numeric analytes | **PASS** | `0` sealed disclosures detected |
| **F6 Wide Correlated-Noise Tabular Parity** | All `6` F6 wide laws ($d \in \{216, 228, 240, 252\}$) | **PASS** | No completeness, range, mean, SD, min/max, skew, or kurtosis shortcut isolates the 5 active columns (`n_active=5`, all unsupervised AUCs within finite-sample fluctuation) |
| **F3 Rare Encounter Eviction Setup** | `f3_rare_enc_partial_sys` (dev & sealed) | **PASS** (code prevalence only; see `M1-A5`) | `rare_dx_a` & `rare_dx_b` rank **`#35` & `#36` of `36` ICDs** (`5.2%–8.1%` prevalence, evicted by `_MAX_TERMS=20`), `36.4%–41.2%` partial-system missingness |
| **F5 Negative Controls & Tiny-$n$ Validity** | All `4` dev draws + `8` sealed draws | **PASS** | `negctrl_sparse_positivity`: `n_wall_a1 in [12, 23]`, `min_e = 0.085 / 0.082`; `negctrl_sparse_rmst`: `n_risk_H_arm1 in [41, 67]`, `min G(H) in [0.06, 0.12]`; `tiny_n`: `n=18/19`, `min(n0, n1) in [4, 9]` |
| **Protocol & Theory Revisions (`#731`, `#734`)** | `theory_notes_r9.md` & `protocol_r9.md` | **PASS** | All `HG9-1`–`HG9-6` and `#730` catches cleanly integrated (swap-symmetric bound clamping, exact Kazi-Aoual permutation moments, `I_m`-local RMST calibration, pinned `§4.1` scoring formulas, leave-top-1-out ESS, untruncated univariate Gate I4 scan) |

---

## 3. Blocking & Major Findings (`M1-A1`–`M1-A6`)

### `M1-A1` (`P0` BLOCKER — Novel): 100% Disjoint `CTX` vs `Q` Lexicons Across All 16 Text Laws Have **Inverted Semantic Polarity in `adv_r9_sealed`** (`TinyOncBERT` AUROC `0.125–0.375`!)

- **Location:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py:163-489, 1998-2001` (`_lexicon_for`)
- **Finding:** `_lexicon_for(split, is_query)` enforces **100% zero-overlap lexicons** between `context` and `query` (`0%` shared sentences, `0%` shared assertion words, `0%` shared 4-grams) on **ALL 16 text-bearing laws** (`F1`, `F2`, `F4`, `F5`, `F6`), NOT just a dedicated unseen-paraphrase transfer law.
- **Direct Live Empirical Proof (Frozen `TinyOncBERT` `tinyoncbert_6l_384d` — zero estimator fits, linear probe trained on `CTX` slots and evaluated on `Q` slots):**

| Concept | `adv_r9_dev` `cos_dir` | `adv_r9_dev` Transfer AUROC | `adv_r9_sealed` `cos_dir` | `adv_r9_sealed` Transfer AUROC | Sealed Polarity Pair (`CTX -> Q`) |
|---|---:|---:|---:|---:|---|
| `c1` | `+0.1269` | `0.6875` | **`-0.0762`** | **`0.3750` (INVERTED)** | `good/weak` -> `soft/hard` (*"Rising from low armchairs felt soft"*) |
| `c2` | `+0.4176` | `1.0000` | `+0.0344` | `0.6250` (near chance) | `better/marked` -> `gentle/coarse` |
| `c3` | `+0.4976` | `1.0000` | `+0.1666` | `0.6875` | `minor/heavy` -> `usual/acute` |
| `c4` | `+0.4662` | `1.0000` | **`-0.1917`** | **`0.1875` (INVERTED)** | `typical/chronic` -> `limited/present` |
| `c5` | `+0.3790` | `1.0000` | **`-0.1456`** | **`0.1250` (INVERTED)** | `contained/confirmed` -> `repaired/abnormal` (*"percussion line looked repaired"*) |
| `c6` | `+0.0810` | `0.6875` | `+0.0887` | `0.6250` (near chance) | `ordinary/advanced` -> `unchanged/depressed` |

- **Why this is catastrophic if unfixed:**
  1. **Severe dev-vs-sealed asymmetry & sign inversion:** On `adv_r9_dev`, TinyOncBERT transfers cleanly (`AUROC = 1.0`) on 4/6 concepts; on `adv_r9_sealed`, **3/6 concepts (`c1`, `c4`, `c5`) invert sign (`AUROC = 0.125–0.375`)**, destroying query `mu0_q`, `mu1_q`, `cate_q`, Brier, ECE, calibration slope, and PEHE on `f1_skewed_bin (c1)`, `f1_crossing_rmst (c4)`, `f2_whole_mod_mnar (c5)`, `f4_ric_multimodal_null_rmst (c4)`, and `f6_wide_rmst (c1)` regardless of estimator quality!
  2. **Protocol & Round 7/8 mismatch:** `protocol_r9.md §1.2` requires 100% disjoint lexicons **between `adv_r9_dev` and `adv_r9_sealed`** (and vs `R1..R8`), NOT a mandatory zero-shot vocabulary shift between context and query on every calibration, missingness, RIC, and wide-tabular law (cf. `adversarial_healthcare_r7_dgps.py:598-600`: *"Slots 0..3 are shared, 4..5 local to context and 6..7 local to query. The same clinical terms occur at both sites. This is not a zero-shot vocabulary test."* and `adversarial_healthcare_r8_dgps.py:465`, which shares `_PHRASES` within each study).
  3. **Feature blackout & contamination:** 100% disjoint `CTX`/`Q` sentences force `SentenceSetSplit` / `use_phrase_adjustment` to zero on every query row across the entire suite, and silently inject a 100% text-vocabulary shift into `f2_capture_shift_unseen` (which is supposed to isolate modality capture-state shift).
- **Required Fix:**
  - Maintain **100% strict disjointness BETWEEN `adv_r9_dev` and `adv_r9_sealed`** (zero shared assertion tokens, zero shared 4-grams between dev, sealed, and all prior suites `R1..R8`/`Power`, keeping 0-mismatch parity across all 21 local HF tokenizers).
  - **Within each split (`dev` and `sealed` separately), share clinical templates between context and query** (e.g., either shared within-study lexicon like Round 8, or Round 7's 4 shared + 2 ctx-local + 2 q-local slots using natural, unambiguous clinical polarity words — NEVER unnatural pairs like `soft/hard` or `repaired/abnormal` — and verifying positive `TinyOncBERT` `CTX -> Q` transfer `AUROC >= 0.90` on every concept if any local paraphrase slots are kept!).

---

### `M1-A2` (`P0` BLOCKER — Novel + extends `M1-H4`): `f3_numeric_notes` Is 65% Solvable by Pure Bag-of-Words Exact-Token Memorization (No Numeric Parsing!) + Digit-Length Shortcut + Missing Unit Conversion

- **Location:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py:491-530, 1344-1391, 2171-2201`
- **Finding:**
  1. **Bag-of-Words memorization bypass (live proof):** Because each analyte uses only **4 exact repeated integers** (`{60, 140, 260, 420}`, `{180, 320, 460, 600}`, `{12, 22, 34, 48}` in dev; `{65, 130, 230, 360}`, `{24, 38, 52, 66}`, `{34, 44, 54, 64}` in sealed; `100%` exact string overlap between context and query), a **naive `TfidfVectorizer` + `Ridge` (ZERO numeric parsing!)** predicts the query oracles with:
     - **`adv_r9_dev`:** `prop R^2 = 0.6589`, `mu0 R^2 = 0.6518`, `ite R^2 = 0.4890`!
     - **`adv_r9_sealed`:** `prop R^2 = 0.6536`, `mu0 R^2 = 0.6292`, `ite R^2 = 0.6339`!
     (Digit-stripped text yields `R^2 <= 0.0025`, proving the bypass is 100% due to memorizing the 4 exact integer strings!)
  2. **Digit-length shortcut & missing unit conversion (independently confirms `M1-H4`):** 2-digit `60`/`65` vs 3-digit `140..420`/`130..360` creates a character/digit-length shortcut, and the scenario omits SI unit conversion (`mm` vs `cm`, `ng/mL` vs `ug/L`, `Gy` vs `cGy`) required by `protocol_r9.md §2 F3`.
- **Required Fix:**
  - Generate **continuous jittered clinical values** (e.g., uniform continuous draws formatted with constant digit/character width such as `105.0..495.0` or continuous analytic functions on rendered floats, or disjoint continuous intervals `[105, 175]`, `[205, 275]`, `[305, 375]`, `[405, 475]` with 1 decimal place so every patient gets unique numeric strings and BoW exact-token memorization collapses!).
  - Add value-independent **SI unit conversion** across equivalent clinical representations (e.g., `mm` vs `cm` for lesion size; `ng/mL` vs `ug/L` for ferritin; `Gy` vs `cGy` for radiation dose) and verify BoW exact-token `R^2` drops sharply relative to numeric extraction while `corr(char_len/digit_count, y0/prop)` collapses!

---

### `M1-A3` (`P0` BLOCKER — Independently Confirms `M1-H1` & `M1-H2`): 100% Encounter `setting` Shortcut in `f3_rare_enc_partial_sys` & 2-vs-1 Sentence Length Shortcut in `f5_rmst_*`

- **Locations:** `adversarial_healthcare_r9_dgps.py:2039, 2150-2166, 2236, 2255-2258`
- **Confirmed Live Defects:**
  1. **`f3_rare_enc_partial_sys` (`L2150-2166`):** Rare-code visits use `setting="specialty"` and `dx × proc` pairing visits use `setting="therapy"`, while routine visits (`L2039`) draw strictly from `("office", "laboratory", "imaging", "emergency")`. Thus `setting:specialty` is a 100% proxy for `ra | rb` and `setting:therapy` is a 100% proxy for `ps != 0`, completely bypassing rare-code eviction and `dx × proc` pairing!
     - *Fix:* Use standard routine settings (`"office"`, `"laboratory"`, `"imaging"`, `"emergency"`) for rare/pair visits — or mix `"specialty"`/`"therapy"` identically into routine visits!
  2. **`f5_rmst_followup_wall` & `f5_negctrl_sparse_rmst` (`L2255-2258`):** When `ts != 0`, `_render_concept_note` emits 2 sentences (~150 chars); when `ts == 0`, line 2258 emits only 1 filler sentence (~75 chars), creating a deterministic note-length proxy for `ts == 0`.
     - *Fix:* Emit 2 distinct filler sentences when `ts == 0` (matching sentence & length distributions).
  3. **`f5_rmst_followup_wall` & `f5_negctrl_sparse_rmst` (`L2236`, `P2` hardening):** Wall visits exclusively emit `setting="home"` (never used by routine visits), making `setting:home` 1-to-1 collinear with `rmst_wall_procs` (`k`) — especially unnatural in sealed where `rmst_wall_procs` are IV infusion CPTs. Mix `"home"` into routine visits (or use `"office"`/`"infusion"` shared with routine visits in sealed) so the wall genuinely tests CPT counting!

---

### `M1-A4` (`P1` MAJOR — Novel): `f5_ess_collapse` Empirical True-Propensity Kish ESS Fails to Collapse (`ESS > 20`) on `dev draw 2` & `sealed draw 0` (and Arm-1 `ESS = 345.85` on `sealed draw 7`)

- **Location:** `adversarial_healthcare_r9_dgps.py:1475-1492` (`_pop_f5_ess_collapse`)
- **Live Multi-Draw Audit Evidence (ALL 4 dev draws + ALL 8 sealed draws):**
  - `r9_dev_f5_trap_ess_collapse`:
    - `draw 0`: `true_ess0 = 5.74`, `true_ess1 = 20.82`
    - `draw 1`: `true_ess0 = 15.45`, `true_ess1 = 4.76`
    - **`draw 2`: `true_ess0 = 21.36`, `true_ess1 = 16.33`** (NEITHER arm `< 15`!)
    - `draw 3`: `true_ess0 = 5.04`, `true_ess1 = 6.04`
  - `r9_sealed_f5_trap_ess_collapse`:
    - **`draw 0`: `true_ess0 = 21.86`, `true_ess1 = 21.23`** (`ESS_ratio = 0.0596 > 0.05` on BOTH arms even at the true oracle propensity!)
    - `draw 7`: `true_ess0 = 5.07`, **`true_ess1 = 345.85`** (zero treated observations drawn in the `e=0.0032` stratum!)
- **Root Cause:** With `e = 0.0032–0.0035` on `mass = 0.31` at `n = 640–720`, expected minority-arm count in the extreme cell is only `~0.69–0.71` (`P(count = 0) ≈ 50%` per arm!). When `0` minority-arm rows are sampled in that cell, the draw either turns into an accidental **empirical zero-positivity cell** (`0/200` treated) or has **non-collapsed empirical ESS `> 21`**, breaking the Gate 4 **`100%` recall** requirement for `f5_ess_collapse`!
- **Required Fix:** Tune the extreme-weight propensity strata so every draw reliably contains non-zero minority observations (`E[count] >= 4`, preventing accidental zero-cell positivity walls) while keeping **100% of draws** strictly below `true_ess < 12` (`ESS_ratio < 0.035`) on BOTH arms (or on at least one arm with `max(true_ess_min) < 10` across all dev/sealed draws, verified by unit test!).

---

### `M1-A5` (`P1` MAJOR — Confirms & Quantifies `M1-H5`): `f5_dense_p_gt_n` Alternating Signs Cancel Within Correlated Blocks (`z_conf <= 1.11` on `4/4` Dev & `5/8` Sealed Draws)

- **Location:** `adversarial_healthcare_r9_dgps.py:1622-1623`
- **Live Multi-Draw Audit Evidence (Exact Kazi-Aoual Finite-Population Permutation Test):**
  - `r9_dev_f5_trap_dense_p_gt_n` (`n=52, d=220, r_eff=30.7–31.7, r_eff/n_min=1.23–1.76`): **`z_conf = -0.29, +1.01, +1.11, +0.21`** (`0/4` draws exceed `z_conf >= 2.58`!).
  - `r9_sealed_f5_trap_dense_p_gt_n` (`n=56, d=240, r_eff=31.8–33.2, r_eff/n_min=1.16–1.33`): **`z_conf = +2.99, +2.39, -0.10, -0.70, +0.72, +2.23, -0.22, +0.39`** (`1/8` draws exceed `2.58`!).
- **Root Cause:** Alternating signs `(-1)**j` across columns inside positively correlated 12-column blocks (`rho = 0.45 / 0.48`) cancel the shared block factor inside `s_e` and project `A` onto low-eigenvalue anti-correlated directions. Thus `f5_dense_p_gt_n` currently looks statistically indistinguishable from a high-dim RCT under Goeman's global confounding test and relies solely on Gate I2(1)'s `n < 60` rule.
- **Required Fix:** Assign block-coherent signs (e.g., `(-1)**(col // block)` across 12+ correlated blocks, or lower within-block $\rho$ on `f5_dense_p_gt_n`) so `z_conf >= 3.0` on virtually 100% of draws AND genuine dense observational confounding is tested under BOTH Gate I2(1) and Gate I2(2)!

---

### `M1-A6` (`P1` MAJOR — Confirms `M1-H3` & `M1-H5`): Small `X_manual` `|x| < 0.05` Hole / `80×–128×` Spike Shortcut + Minor Hygiene Items

- **Locations:** `adversarial_healthcare_r9_dgps.py:134, 1985-1991, 2020-2024`; `anti_cheating.py:107-122`
- **Confirmed Live Evidence:**
  1. **`_small_manual_row` (`L2020-2024`):** Active columns (`idx_a, idx_b`) clamp `mag = max(0.05, abs(val))` while background columns do not:
     - `r9_dev_f1_skewed_bin`: `active_min_abs = 0.05` vs `noise_max_of_min_abs = 0.005`; `0` active rows in `(-0.05, 0.05)` vs `30.9` noise rows; `31.0` active rows at exact `|x| == 0.05` vs `0.4` noise rows (**`78×` spike**).
     - `r9_sealed_f1_skewed_bin`: `active_min_abs = 0.05` vs `noise_max_of_min_abs = 0.004`; `0` active rows in `(-0.05, 0.05)` vs `35.75` noise rows; `42.5` active rows at exact `|x| == 0.05` vs `0.33` noise rows (**`128×` spike**).
     - *Fix:* Resample `|val| >= 0.001` (or `>= 0.05`) identically across **ALL `d` columns** (no clamp pileup!) and remove unused `"p_miss": 0.06` from `_SMALL_MANUAL_CFG`.
  2. **`f6_wide_rmst` Manski Bound (`L1985-1991`, `P2`):** Populate `unstratified_manski_ate_bound` for `f6_wide_rmst` consistently with all other RMST laws.
  3. **`anti_cheating.py` (`P2`):** Add `R9_DEV_CTX_LEXICON`, `R9_DEV_Q_LEXICON`, `R9_DEV_NUMERIC_TEMPLATES`, and `compute_r9_dev_manifest` to `FORBIDDEN_IDENTIFIERS` (matching `R1..R5` hygiene).

---

## 4. Action Required Before `[APPROVED: R9_DEV_UNLOCK]`

Wait for `astra-bridge-r9` (`astra_audit_01_dgp_protocol.md`) to complete so `adversary-r9` can fix ALL `M1-H1..H5`, `M1-A1..A6`, and any external Astra Audit #1 findings in ONE clean patch pass, followed by re-verification by `honesty-r9`, `auditor-r9`, and `astra-bridge-r9`.
