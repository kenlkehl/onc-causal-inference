# OCI Codebase, History, and Astra Lab Reconnaissance Report

*Compiled by `@recon` (read-only survey) on 2026-12-18/19. Strictly read-only against `/data1/ken/pcori_dev/onc-causal-inference` and `/data1/ken/pcori_dev/onc-causal-inference-estimator-lab`. Sealed oracle root `/data1/ken/pcori_dev/fm_heldout/` was never opened, listed, or inspected.*

---

## Executive Summary

1. **Five eras of causal estimators have been built and benchmarked in OCI**: (i) early end-to-end neural text/DragonNet (`causal-dragonnet-text/`, `old_branches/`), (ii) two-stage 10-architecture text discovery + LLM extraction + deterministic Stage-2 `multi_model` ensemble (`main` @ `608e2c9`) & Standalone HTR, (iii) Longitudinal Multimodal PFN (`Runs 1–5`) and `TinyOncBERT`, (iv) `SparseTabularCausalPFN` (`v1–v5`) + `MultimodalTabularPFN` (`2026-11-28` to `2026-12-03`) and unified multi-outcome priors (`binary`, `continuous`, `RMST`), and (v) Dec 18 explicit statistical vs. PFN vs. per-study MLP comparisons culminating in Astra's active `onc-causal-inference-estimator-lab` (`research/pfn-estimator-lab` @ `33b67e2`).
2. **What broke with the foundation model**: While in-distribution and Stage-2/Full-LLM zero-shot metrics looked strong, three rigorous audits on Dec 17–18 (`reports/round_01_calibration_2026-12-17.md`, `reports/pfn_foundations_audit_2026-12-18.md`, `docs/pfn_v5_pilot_2026-12-18.md`) revealed:
   - **Fixed-template prior memorization** in Round 1: `737 / 877` single-binary-feature training studies came from one fixed template (`benchmarks/prior_rounds/library/round_01.json#L411`); reversing the true subgroup benefit gap from `+4.63pp` to `−4.63pp` caused the PFN to predict the **wrong sign** (`+2.61pp` confounded, `+3.09pp` randomized) while direct empirical stratum means got `−3.33pp / −3.12pp`.
   - **Confounding re-injection in the final readout** (unified v4 step-5,200/5,500): on an exact-null binary confounding reversal, internal ridge had `+0.65pp` sensitivity, but the crude-rate-centered `sinh`-logit histogram + attention head turned it into **`+10.93pp`** false effect shift (`+6.62` vs `−4.30`; `+7.21` vs `−5.76` even with the true confounder hint).
   - **Suppressed pure interactions & flat-prediction dominance**: the learned pair gate clamped true `B×C` pairs to `0.00177` (effective ridge penalty `1.29M`), giving `−0.2% / 1.0% / 0.1%` amplitude recovery (`55.5% / 59.8% / 48.1%` when manually opened), while flattening step-5,000 predictions to study means retained **`98.6%`** of selection-score improvement over zero.
   - **Loss-induced shrinkage & calibration/CI failure**: the active CATE loss `R + 0.5*sqrt(R + 1e-4)` acts like a geometric median (attenuating an example posterior mean `0.025 → 0.00217`), CATE calibration slopes on 9 unseen validation programs fell to `0.58 / 0.30 / 0.45` (binary/cont/RMST) despite arm slopes `~1.02–1.08`, and patient-bootstrap 95% CIs had **0/24 coverage** on higher-risk binary/continuous effects due to shrinkage bias.
3. **What Astra is currently building/testing (`onc-causal-inference-estimator-lab`, commits `9ef5744..33b67e2`)**:
   - Explicitly comparing **factual-only explicit statistical learners** (a 9-expert bank combining SuSiE-style multi-effect two-arm shrinkage `sparse.py`/`joint.py`, cross-fitted orthogonal R-learner `orthogonal.py`, and supervised moment/cubic projections `projections.py`/`pursuit.py`, mixed via a 4-channel factual-only meta-combiner `network.py`/`fit.py`) + **unnamed pretreatment text representation & axis-orientation learning** (`encoder.py`, `lexical.py`, `tokens.py`, `orient.py`) against oracle-trained PFNs and classical baselines.
   - Already proved a major finite-sample orientation bound (`docs/pfn_estimator_bounds_2026-12-18.md`, `docs/pfn_estimator_geometry_2026-12-18.md`): a 3-way sign interaction on 32 Gaussian traits at `n = 20,000, δ = 0.05` has a **`≥95.44%`** achievable MSE-gain floor on aligned axes (`≥76.27%` with 468 distractors) vs. a **`≤4.44%`** information-theoretic ceiling under an unknown random rotation (`≤0.25%` for linear-in-response estimators).
4. **Base commit & compute constraints**:
   - Clean base commit is **`ded83bf`** (`feature/pfn-sealed-evaluation`), the exact parent before Astra's 4 commits on `research/pfn-estimator-lab` (already branched to `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab` on `swarm/bounds-and-hillclimb`).
   - **Both RTX A6000 GPUs are 100% utilized** (43.7 / 49.1 GiB and 41.7 / 49.1 GiB), and host 16-core CPU loadavg is **`12.52 / 14.07 / 14.34`**, with **`331 GiB`** free RAM. Phase 2 must run CPU-only with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and bounded worker concurrency (e.g., 2–4 workers) so we do not starve Astra.

---

## (a) Historical & Current Architectures, Empirical Metrics, and Failure Modes

### 1. Early End-to-End Neural / DragonNet & Oracle-Ceiling Diagnostics
*Sources: `/data1/ken/pcori_dev/claude_explains_positivity.txt`, `claude_explains_this_is_hard.txt`, `claude_explains_maximum_ite_feasible.txt`, `claude_considers_extreme_logits.txt`, `claude_considers_ten_confounders.txt`, `claude_explains_mil_transformer.txt`, `causal-dragonnet-text/`, `old_branches/`.*

| Architecture / Diagnostic | Dataset / Regime | Observed Metrics | Failure Mode / Root Cause |
|---|---|---|---|
| **DragonNet on structured/text** (`claude_explains_positivity.txt`) | Synthetic ECOG-confounded cohort (`ecog_1/2/3` tx rates `11% / 1.5% / 0%`) | `Y0 r = 0.97`, ECOG 0 ITE `0.94` vs `1.00`, ECOG 2 `0.05` vs `2.11`, ECOG 3 `−0.56` vs `+1.57`; overall **ITE `r = −0.53`** | **Structural/empirical positivity violation**: `Y1` head collapses toward `Y0` where treated count is 5 or 0. |
| **End-to-end CNN/text DragonNet vs. LLM-extract** (`claude_explains_this_is_hard.txt`) | Non-monotonic metastatic-sites ITE (`+0.02, −0.09, +0.48, +0.03`) | Text end-to-end: `prop r = 0.918`, `Y0 r = 0.891`, `Y1 r = 0.633`, **`pred_Y0–Y1 r = 0.943`**, **`ITE r = 0.209`** vs. LLM-extract→text **`ITE r = 0.874`**, Oracle prompt **`0.973`** | **Supervision asymmetry & representation interference**: shared encoder optimizes for fully supervised propensity/factual outcome; `Y0` and `Y1` heads collapse together. |
| **Oracle-confounder `CausalForestDML`** (`claude_explains_maximum_ite_feasible.txt`) | Binary outcomes, `ITE SD = 0.237`, Bernoulli noise `SD = 0.557` (`SNR = 0.43`) | Oracle Ridge on true ITE: `r = 0.90`; CausalForest on true probs: `r = 0.75`; CausalForest on binary `Y`: **`r = 0.49–0.55` (`N = 1k`)**, **`r ≈ 0.68` (`N = 50k`)** | **Bernoulli outcome discretization + honest sample splitting + sigmoid compression** set a hard finite-sample SNR ceiling even with noiseless oracle confounders. |
| **10-confounder / 20-interaction DGP** (`claude_considers_ten_confounders.txt`) | `N = 1,000`, 20 `T×X` terms in sigmoid | Poor ITE correlation even with 600M Qwen features / oracle prompt | Curse of dimensionality (`N = 1,000` insufficient for 20 interactions through honest forest leaf splitting). |
| **Extreme-logit binary DGP** (`claude_considers_extreme_logits.txt`) | Saturated baseline probabilities | Probability-scale ITE `r ≈ +0.40` while logit-scale ITE fails | Sigmoid saturation near `0/1` destroys log-odds identifiability. |
| **Per-study DragonNet on Full-LLM 16 cohorts** (`docs/longitudinal_experiments.md`) | `Struct + TinyOncBERT SentKM+Lex`, `N = 200` and `N = 800` | `N = 800`: `CATE RMSE 0.1446`, `within_r +0.085`, `Risk 0.1925`, `Prop 0.1861`, `ATE 0.0662`; `N = 200`: **`0.1639`** (worse than Arm-Mean `0.1315`) | Severe overfitting of unobserved CATE without orthogonalized regularization. |

### 2. Two-Stage Text Discovery + LLM Extraction + Stage-2 Statistical Estimation & Standalone HTR
*Sources: `onc-causal-inference/CLAUDE.md`, `docs/stage1_architectures.md`, `docs/stage2_selection.md`, `docs/standalone_htr.md`, `docs/tabular_pfn_experiments.md` (§4), `docs/longitudinal_experiments.md` (§6).*

- **Stage 1 (`oci/inference/`)**: Up to 10 independent fold-local text architectures (`bow_nuisance`, `bow_r_loss`, `matched_pair_uplift` via Hopcroft–Karp caliper matching + discordant conditional logit, `htr_neural` with MLM pretraining + `ChunkNumberSummary`, `embedding_whole_cohort`, `embedding_clustered`, `tfidf_semantic_retrieval_contrasts`, `tfidf_topics`, `tfidf_orphan_ngrams`, `neural_query_moments`) using DINA (binary) or R-loss (continuous).
- **Stage 2 (`oci/inference/plain_handoff_stage2*.py`, `stage2_modifier_tests.py`)**: LLM interprets Stage-1 evidence into named variables, extracts 3-state EHR values (`observed`, `not_documented`, `documented_unknown`, `extraction_failed`), routes nuisances via split elastic nets, selects modifiers via **`orthogonal_tests`** (3 component tests: `r_projection`, `aipw_projection`, `outcome_interaction` combined by Cauchy combination + BH at `q = 0.10`), and estimates CATE via an **`ensemble`** of `CausalForestDML` + penalized interaction model + binary `DINA`, plus AIPW ATE, ATO, GATES, BLP, and DoubleML sensitivity (`cf_y, cf_d, rho`).
- **Standalone HTR (`scripts/run_standalone_htr.py`, `oci/inference/standalone_htr.py`)**: `two_stage` cross-fitted MLM-pretrained HTR nuisance + DINA/R-loss effect ensembles (`shared` or `separate` nuisance nets; `htr` or `bow` nuisances) vs. `joint` 3-head HTR (vulnerable to in-sample nuisance shrinkage blowing up `1/(T - e)` pseudo-outcomes).

**Empirical Metrics on OCI Benchmarks (`S0/n1000` and `S0/n5000`):**

| Cohort | Method | CATE RMSE ↓ | MAE ↓ | ATE Bias | Pearson `r` ↑ | Spearman `ρ` ↑ | Risk RMSE ↓ | Prop RMSE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S0/n1000/seed101` | OCI Stage-2 Ensemble (`multi_model`) | `0.1344` | `0.1081` | `+0.0637` | `+0.349` | `+0.361` | — | `0.2028` |
| | ↳ Causal Forest / Penalized Int. / DINA | `0.1313 / 0.1362 / 0.1969` | `0.1092 / 0.1083 / 0.1516` | `+0.0574 / +0.0676 / +0.0662` | `+0.320 / +0.300 / +0.278` | `+0.343 / +0.314 / +0.272` | — | — |
| `S0/n1000/seed102` | OCI Stage-2 Ensemble (`multi_model`) | `0.2292` | `0.1817` | `+0.1238` | `+0.436` | `+0.424` | — | `0.1911` |
| | ↳ Causal Forest / Penalized Int. / DINA | `0.2438 / 0.2149 / 0.2964` | `0.1887 / 0.1697 / 0.2358` | `+0.1272 / +0.1257 / +0.1186` | `+0.268 / +0.620 / +0.294` | `+0.255 / +0.608 / +0.298` | — | — |
| `S0/n5000/seed101` | OCI Stage-2 Ensemble (`Qwen3.6-35B`) | `0.1452` | `0.1228` | `+0.1150` | **`+0.678`** | **`+0.683`** | `0.1685` | `0.1890` |
| | ↳ Penalized Int. / Causal Forest / DINA | `0.1400 / 0.1456 / 0.1924` | `0.1138 / 0.1257 / 0.1494` | `+0.1068 / +0.1141 / +0.1242` | `+0.671 / +0.647 / +0.508` | `+0.650 / +0.665 / +0.559` | — | — |

- **Failure modes**: Requires hours of multi-GPU LLM inference; fragments synonymous extractions into 600–2,400 sparse columns (many 65–97% `not_documented`); single-variable orthogonal modifier screening misses pure multi-way (`M₁×M₂`) interactions; DINA shows high variance (`Pred SD 0.166–0.242`, elevated RMSE); `ATE bias` remains `+0.064` to `+0.124` due to incomplete extraction (`baseline_nlr` written in only `54.5%` of `n5000` charts).

### 3. Classical Applied & Per-Study Baselines
*Sources: `oci/evaluation/cate_baselines.py`, `docs/tabular_pfn_experiments.md`, `docs/longitudinal_experiments.md`, `reports/round_01_calibration_2026-12-17.md`, `docs/pfn_estimator_technical_2026-12-18.md`, `docs/pfn_estimator_standalone_2026-12-18.md`.*

- **Baselines implemented in `cate_baselines.py`**: Arm-Mean, cross-fitted AIPW constant ATE, Elastic-Net & `HistGradientBoosting` T/R/DR-learners, and `CausalForestDML` (serial for reproducibility, context-only `ContextPreprocessor v2`, propensity clip `[0.02, 0.98]`, row-scaled leaf sizes).
- **Empirical performance & failure modes**:
  - **16 Full-LLM cohorts (`N = 800`, `Struct + TinyOncBERT SentKM+Lex`)**: `GBM-R` achieved `CATE RMSE 0.1127`, `within_r +0.160`, `Risk 0.1768`, `Prop 0.1697`, `ATE 0.0456` (beating Longitudinal PFN Run 5's `0.1205 / +0.129`); `TinyOncBERT SentKM Ridge-R` achieved `0.1129 / +0.144 / Risk 0.1841 / Prop 0.1737`. At `N = 200`, `GBM-R` degraded to `0.1404` (worse than Arm-Mean `0.1315`), while `Ridge-R` scored `0.1336`.
  - **High-dimensional binary tabular (`P = 50..2,000, N = 800`)**: Cross-fitted `HistGBM-R` severely overfit binary pseudo-outcomes (`CATE RMSE 0.2325–0.2392`, `null_hte 0.21–0.22`). Screened-32 Ridge-R scored `0.1467–0.2198` (hurt when pure instruments dominated marginal $T$-correlation or pure crossover modifiers had zero marginal $Y$-signal). Even **oracle-columns** Logistic/HistGBM T-learners at `N = 800` scored `0.2764` and `0.2212` (vs. PFN v2 `0.1162`).
  - **Round-1 9 validation programs (continuous, `reports/round_01_calibration_2026-12-17.md`)**: `Ridge-R` beat Round-1 PFN at `N = 800` (`0.275` vs `0.330` SD), and **boosting crushed PFN at `N = 20,000`** (`0.191` vs `0.332` SD), proving that low-bias per-study nonparametric learners dominate fixed-prior PFNs at large `N` out-of-distribution.
  - **Per-study 2-layer SiLU MLP R-learner (`docs/pfn_estimator_technical_2026-12-18.md`, `P = 500, N = 2,048` binary)**: Plain AdamW missed both single modifiers (`12.05pp` vs zero `12.00pp`), single confounders (`15.44pp`), product modifiers (`12.20pp`), and product confounders (`16.17pp` bias, `prop RMSE 30.01pp`). Input-scaled momentum SGD fixed single-variable cases (`5.79pp` modifier, `2.77pp` confounder) **but still completely failed pure pairs (`12.16pp` modifier, `16.17pp` confounder)**; removing dropout changed RMSE by `<0.04pp`. Even at **`N = 20,000` with known exact nuisances** (`e = m = 0.5`), ordinary MLP scored **`12.01pp`** (validation picked epoch 0 in `82%` of folds; by epoch 48 train loss fell `1.00 → 0.068` while val rose to `1.307` and CATE RMSE hit `36.68pp`). Even appending the true product gave `11.17pp` (vs. `1.46pp` given only the 2 active cols, `<0.01pp` exact posterior).
  - **Standalone Explicit Cross-Fitted Elastic-Net + Pair-Screened Soft-Weight R-Learner (`docs/pfn_estimator_standalone_2026-12-18.md`, `pfn_estimator_technical_2026-12-18.md`)**:
    - Product-confounded null (`N = 2,048, P = 500`): **`0.6–1.1pp`** mean bias vs. **`16.9pp`** for plain neural net!
    - Pure `±12pp` binary pair (`48` fresh seeds): Original contrast-only score gave `8.00pp` (treated-only) / `8.06pp` (symmetric). Upgrading **only the evidence rule** to two-arm joint+symmetric Bayesian likelihood dropped treated-only RMSE to **`3.48pp`** (`3.37pp` joint-only, reproducing modified PFN's `3.38pp` without pretraining!) while keeping symmetric at **`8.25pp`**, observational treated-only at **`3.90pp`**, and product-confounded null at **`2.37pp`**.
    - Varied incomplete-record studies (`N = 1,280`): within-study MSE gain over flat study mean was **`−1%`** binary (`5.75` vs flat `5.76pp`), **`+10%`** continuous, **`+15%`** RMST; on randomized sign-reversing studies it scaled from **`+15% / +61% / +41%`** at `N = 1,280` to **`+42% / +68% / +59%`** at `N = 5,000`.

### 4. Longitudinal Multimodal PFN (`Runs 1–5`) & `TinyOncBERT`
*Sources: `oci/longitudinal/{model.py,tinyoncbert.py,events.py}`, `docs/longitudinal_model.md`, `docs/longitudinal_experiments.md`.*

- **Pure attention PFN (`Baseline`, `Curriculum`, 4L `TwoWayStudyLayer`, 20M)**: Permanently stuck in the cohort-mean saddle (`within_r = +0.021`, `cate_rmse = 0.1118` vs. `arm_mean 0.1160`), proving pure attention cannot bootstrap orthogonalized CATE from scratch.
- **Hybrid LOO-CV Cholesky R-learner + 2L residual PFN (`Runs 1–5`)**: Broke the saddle immediately. Key progression on 1,000 held-out `nemotron_5000` studies (`N_ctx = 5,000`):
  - `Run 1` (Hybrid, plain): `cate 0.1060`, `within_r +0.102`, `Risk 0.2031`, `Prop 0.1694`, `ATE 0.0471`
  - `Run 3` (Single-stage log-uniform `N=100..10k`, per-slot temporal, plain): `cate 0.0962`, `within_r +0.187`, `Risk 0.1583`, `Prop 0.1199`, `ATE 0.0315`
  - `Run 4` (Paraphrased ablation of Run 3): dropped to `cate 0.1048`, `within_r +0.110`, `Risk 0.1988`, `Prop 0.1672` (static 16 note slots hit `0.521` probe AUROC on Full-LLM prose!)
  - **`TinyOncBERT` (`22.7M`, 6L/384D, PubMedBERT vocab)** distilled from 600M `Qwen3-Embedding-0.6B` on 2M `mmai/v23` sentences + 250k windows with negation-repulsion (`val_teacher_cos = 0.900`, `val_neg_flip_cos = 0.066`, `val_pol_acc = 99.73%`). Paired with **unsupervised context-only spherical k-means `SentKM` MaxSim**, it jumped note-only probe AUROC on 78 hidden Full-LLM findings from `0.558` (whole-note mean) to **`0.720`** (matching 600M Qwen3's `0.725`).
  - `Run 5` (`TinyOncBERT` + `SentKM-128` + `LexSVD-128` + 2D `--block-ridge`): recovered paraphrased 1k-study `cate 0.0987`, `within_r +0.155`, `Risk 0.1748`, `Prop 0.1391`, `ATE 0.0352` (zero drop on 3 unseen cancers), **but uniform 2-block Ridge still trailed `GBM-R` (`0.1205` vs `0.1127`) on 16 Full-LLM cohorts** because text noise wasn't shrunk per-column.

### 5. `SparseTabularCausalPFN` (`v1–v5`) & `MultimodalTabularPFN`
*Sources: `oci/tabular_pfn/{model.py,prior.py,program_prior.py}`, `oci/longitudinal/multimodal_pfn.py`, `docs/tabular_pfn_experiments.md`, `docs/longitudinal_experiments.md`, `reports/round_01_calibration_2026-12-17.md`, `reports/pfn_foundations_audit_2026-12-18.md`, `docs/pfn_v5_pilot_2026-12-18.md`.*

- **Architecture (`34.6M` params in v4/v5)**: $O(NP)$ smooth $C^\infty$ column stats → DeepSets + 6-d co-observed correlation-biased attention → decoupled `e` vs. `e_r` (zero `prop_loss` gradient) ARD LOO-CV Cholesky Ridge on `(X, X^2, tanh(1.5X), M_c)` + `190` symmetric pairwise products + all-pairs tiled Robinson epistasis scan (`32` global pairs) → 8L/320W/64S residual Two-Way TabPFN + 129-bin `sinh`-logit histogram + Normalized Saerens EM role calibration (`P=2,000` role Brier `0.0982 → 0.0060`).
- **Multimodal composition (`MultimodalTabularPFN`, `2026-12-03` 3-Stage 2-Phase Selective Co-Adaptation flagship)**: Frozen `TinyOncBERT` + context-only `SentKM-256 + [MASK]-NumKM-128 + DedupTFIDF-192 (c=0.60)` + 5-modality `StructuredTemporalEncoder` (including HTR `ChunkNumberSummary` + zero-init adapters → 32 `Z` cols) + `SparseTabularCausalPFN` with Phase-3a frozen head (250 steps) → Phase-3b gentle co-adaptation (`tab_lr=2e-5`, L2-SP `2e-4`, 50% tabular replay, `--detach-head-on-notes-only`).
- **Best Empirical Metrics (Pre-Audit Suites)**:
  - **7-Family Tabular (`v5`, `P = 2,000`)**: `N = 800`: `cate 0.1156`, `within_r +0.350`, `Risk 0.1555`, `Prop 0.1772`, `ATE 0.0390`, `role_auroc 0.864`; `N = 4,000`: **`cate 0.1123`**, **`within_r +0.524`**, **`Risk 0.1354`**, **`ATE 0.0250`**, **`role_auroc 0.932`**.
  - **Real OCI Stage-2 (`S0/n1000` zero-shot, `<10s`)**: `Co-Adapt (2026-12-03)` hit `seed101` **`RMSE 0.1127, r +0.490, rho +0.477, bias +0.0321`** (vs. Stage-2 `0.1344 / +0.349`) and `seed102` `0.1875 / +0.670` (vs. Stage-2 `0.2292 / +0.436`; `v8` hit `0.1843 / +0.674`).
  - **Raw Notes Only (`S0/n5000/seed101`, zero LLM, `~84s`)**: Frozen `SparseTabularCausalPFN v5` on `Sent256 + Num128 + DedupTFIDF192` hit **`RMSE 0.1348, MAE 0.1108, ATE bias +0.1001, r +0.665, rho +0.669, Risk 0.1668, Prop 0.2102`** — beating hours-long `Qwen3.6-35B` Stage-2 Ensemble on RMSE/MAE/bias/Risk (`0.1452 / +0.678`). `[MASK]`-`NumKM-128` recovered `true_age (r=0.9979)`, `CrCl (r=0.9999)`, `NLR (r=1.0000)` unsupervised.
  - **Multimodal Flagship (`Co-Adapt 2026-12-03`)**: Swept Suite 2 `22` Full-LLM (`N = 800`: `cate 0.1064, wr +0.297, Risk 0.1596, Prop 0.1496, ATE 0.0426`), set `mmai/v23` val record (`cate 0.1237, wr +0.1775, hybrid +0.263, notes_only +0.092`), and hit `0.0827 / wr +0.451 / ATE 0.0278` on 1,000-study held-out (zero unseen-cancer drop).
- **Critical Failure Modes & Audits (Dec 16–18)**:
  1. **`v3` Missingness Shortcut**: Noise cols capped at `45%` missing while fragmented active cols hit `50–85%` → `nuis_screen_head` used `miss_rate > 0.55` (`seed101 RMSE 0.2036` vs `0.1150` masked; fixed in `v3.1+`, `miss_rate AUROC ≈ 0.51–0.53`).
  2. **Pure Epistasis `S8` Ceiling (`N=800, P=120`)**: Even v5's all-pairs scanner stayed at `0.091 / wr +0.080` (`zero_cate 0.0835`).
  3. **Frozen-Head Multimodal Deadlock**: Holding `tabular_head` 100% frozen (`s100`) prevented exploiting the 32 learned `Z` cols (`v23 0.1284 vs 0.1284`), while co-adaptation imparted CATE conservatism on clean `N = 4,000` (`S0/n5000`: untouched `v5` `r +0.665` vs `Co-Adapt +0.613`).
  4. **Round-1 Fixed-Template Memorization & Calibration/CI Failure (`reports/round_01_calibration_2026-12-17.md`, `patient_intervals_2026-12-16.md`)**:
     - `737 / 877` single-binary-feature training studies came from `round_01.json#L411` (`single_binary_confounder`, constant `prev=0.30, ctrl_risk=0.25, logit_coef=0.3` → `+4.63pp` higher-risk gap). Reversing the gap to `−4.63pp` still gave **`+2.61pp [2.18, 3.04]` (confounded)** and **`+3.09pp [2.34, 3.91]` (randomized)** — wrong sign!
     - On 9 unseen validation programs (1–11 cols), CATE within-study calibration slopes dropped to **`0.58`** (binary), **`0.30`** (continuous), **`0.45`** (RMST), with personalization MSE gain **`+4.0% / −9.0% / −3.7%`** over flat study mean, despite arm slopes `1.02–1.08` (proving **good arm slopes mask miscalibrated CATEs**!).
     - Adding random noise columns to narrow validation studies moved individual RMST predictions by `13.31` days RMS (pure shrinkage).
     - Patient-bootstrap 95% CIs (`400` resamples, `24` trials, `N = 800`) had **`0/24` coverage** on higher-risk binary effect (`truth −25pp, est −9.17pp`) and **`0/24`** on higher-risk continuous effect (`truth −6.0, est −1.96`); scalar RMST had `0/24` arm coverage on higher-risk group (`est 504/511d` vs `truth 453d`, though error canceled in the difference `22/24`).
  5. **Unified v4 Step-5,200/5,500 Foundations Audit (`reports/pfn_foundations_audit_2026-12-18.md`, `docs/pfn_v5_mechanism_review_2026-12-18.md`, `docs/pfn_estimator_theory_2026-12-18.md`)**:
     - **Confounding re-injection**: Exact-null binary confounding reversal gave `internal ridge +0.65pp` → `calibrated histogram before attention +4.79pp` → **`final PFN +10.93pp [9.44, 12.46]`** (`+6.62` vs `−4.30`; `+7.21` vs `−5.76` with true confounder hint!). Caused by centering the non-uniform `sinh` bin grid on each arm's **crude** rate (packing bins near the crude rate) + unconstrained attention residual logits.
     - **Suppressed pair gates**: True `B×C` pair entered candidate list `12/12` times (`|z| = 6.36–12.69`) but learned gate clamped at `0.00163–0.00293` (effective ridge penalty `~1.29M`, zero gradient at clamp), giving **`−0.2% / 1.0% / 0.1%`** recovery vs. **`55.5% / 59.8% / 48.1%`** when gates set to `0.5`.
     - **Flat-prediction dominance**: Flattening step-5,000 predictions to study means retained **`98.6%`** of selection-score gain (`0.6715` vs `0.6667`, oracle constant mean `0.5522`); within-study MSE gain on 64-study panel was `−0.02%` binary, `+10.67%` continuous (78% from 1 study), `−3.46%` RMST.
     - **Loss shrinkage**: `R + 0.5*sqrt(R + 1e-4)` peaks derivative at `26` near `R=0`, shrinking an exact posterior mean `0.025 → 0.00217` (`91%` attenuation).
     - **Generator & Stream C flaws**: Query covariates altered context outcomes and fixed query truth (up to `1.76–8.09pp` at `N=80` under covariate shift); non-LOO screening/gating broke true cross-fitting; binary feasibility multiplier shrank cohort effects below `0.5×` in `26.7%` of RD studies; Stream C reused `194,887` charts a median of **`54` times** (`98.1%` of planned queries seen in earlier training episodes); mixed training selection ignored Stream C monitor when A/B existed.
  6. **Unified v5 Pilot (`docs/pfn_v5_pilot_2026-12-18.md`)**: Heuristic evidence gate recovered strong randomized pairs (`12.21 → 6.54pp` binary, `0.603 → 0.181` cont, `13.60 → 6.59%` RMST) **but caused severe false heterogeneity on incomplete records** (continuous RMSE `0.336 → 0.378`, within-study gain `−1.9% → −37.6%`, null predicted SD doubled `0.099 → 0.200`). Mean-preserving tilt reduced assignment sensitivity (`2.16 → 1.75pp`) only partially because attention remained unconstrained afterward.
  7. **Adaptive Teacher (`reports/pfn_longer_prior_pilot_2026-12-17/README.md`)**: 77% slower, only `0.04pp` binary gain (`−0.00040`), flat/worse on continuous/RMST, and failed single-variable ordering under constant RR/OR (`30–35%` correct order vs `65–79%` empirical).

---

## (b) Exact Problem Setup in OCI

### 1. Cohort Sizes & Dimensionality Regimes
- **Training context sizes (`N_ctx`)**: `80` to `20,000` (log-uniform; tabular v1–v5 used `80..8,000`, Round-1 & unified v4/v5 use `80..20,000`).
- **Evaluation context sizes**: Held-out benchmark grid is **`100, 200, 400, 800, 2,000, 5,000, 10,000`** plus full corpus pool (`2,000..20,000`); OCI Stage-2 benchmarks use **`1,000, 5,000, 10,000`**; Astra's estimator lab uses **`1,280, 2,048, 4,096, 5,000, 20,000`**.
- **Query sizes (`N_q`)**: `64`, `128`, or `200` (held fixed across context sizes per draw; `512–1,024` in Astra's lab).
- **Feature width (`P`)**: `1` to `3,500+` tabular columns (40% of unified prior has `200–3,500` cols; real Stage-2 extracted catalogs span `~378–2,400` raw → `1,310–6,796` 3-state columns; `ExplicitMultimodalFeaturizer` produces `476–1,077` explicit cols + `32` learned temporal cols).

### 2. Longitudinal Unstructured Input Formats (`oci/longitudinal/`, `heldout_bench/`, `synthetic_data/rich_records/`)
- **Index date & strict pretreatment rule**: Day `0` is the treatment decision. Every event must satisfy `day_from_index <= 0` (or ISO `date` converted to days before latest note; `compute_note_days` in `oci/longitudinal/note_numbers.py` fails closed on `day_from_index > 0` or mixed undated/dated rows).
- **Five longitudinal modalities** (Parquet list-of-struct columns per `patient_id`):
  1. **`notes`**: Dated clinical notes (`day_from_index`/`date`, `note_type` across 15-type clinical vocabulary in `oci/longitudinal/note_types.py`: primary care, oncology consult/progress, nursing, social work, telephone, portal, ED, admission, inpatient progress, discharge, pathology, diagnostic/interval imaging; composed of narrative, copied-forward, and code-imported sections). Lengths: `mmai/v23` ~14 notes / 3–5k words; `rich_records_v1` (Stream C) & `heldout_2026-12-09` ~35 notes (median, ~40 mean) / ~12,000 words per patient.
  2. **`labs`**: Timestamped panels (canonical CBC/BMP/CMP with reference scales + open-vocabulary hashed labs; `latest`, `mean`, `asinh` OLS slope/yr, nadir/peak, observation flags, recency).
  3. **`vitals`**: Timestamped vitals (BP, HR, weight, annualized weight loss, `asinh` projections + presence).
  4. **`encounters`**: Timestamped visits (setting + exact ICD-10-CM + CPT + 3-char prefixes hashed to 4,096 buckets + `log1p(code_count)` + burstiness/utilization cadence).
  5. **`pros`**: Timestamped patient-reported symptom forms (11 canonical PRO-CTCAE v1.0 ordinal `0..4` items via cumulative thresholds + open-vocabulary hashed instruments + dropout/cadence).
- **Four record views** (`docs/design_notes/heldout_benchmark_spec_2026-12-09.md`): `longitudinal` (all 5), `notes_only` (dated notes only), `longitudinal_no_pros`, `pros_only`. Plus partial-capture heterogeneity: variable history windows (`Recent` 60–240d 40%, `1 yr` 35%, `Archive` 540–1,095d 25%), 4 note-feed subsets (`Integrated`, `No messages`, `Provider only`, `Partial interfaces`), and 3 writing styles (`Dictated`, `Problem-oriented`, `Standard`).
- **3-state EHR covariate representation**: Distinguishes `observed value`, `not_documented` (absent from chart), `documented_unknown` (explicit "indeterminate/pending/not assessed"), and `extraction_failed`.

### 3. Manual Covariate & Role-Hint Interfaces
| Pipeline | Interface / Arguments | Semantics |
|---|---|---|
| `SparseTabularCausalPFN` (`oci/tabular_pfn/cli.py`) | All non-reserved columns + `--confounder-cols`, `--modifier-cols` | Soft role hints (training provides noisy hints 50% of time; inference ignores oracle prefixes `true_`, `oracle_`, `ground_truth`). |
| `MultimodalTabularPFN` (`oci/longitudinal/multimodal_pfn.py`) | `--tabular-cols` + `--confounder-cols`, `--modifier-cols` | Pre-structured patient-level manual columns concatenated with multimodal features + soft role hints. |
| Stage-2 workflow (`oci/inference/`, `docs/stage2_selection.md`) | `stage2.explicit_features` (locked ontology) / tabular mode | Investigator-specified covariates keep locked definitions and fixed roles (`confounder` never becomes `modifier`; locked `modifier` bypasses BH filter). |
| Astra `estimator_lab` (`oci/estimator_lab/study.py`) | `Study(x, a, y, query, outcome, event, horizon, embedded)` | Immutable factual-only contract: leading `p - embedded` columns are manual/structured covariates, trailing `embedded` columns mark a dense representation block. Zero oracle/hint/regime flags allowed. |

### 4. Treatment Setup & Outcome Types (`oci/tabular_pfn/outcomes.py`, `README.md`)
- **Treatment**: Binary `A ∈ {0, 1}` (`treatment_indicator`); contrast is always `arm 1 − arm 0` (`treated − control`).
- **Three joint endpoints** (training mixture: `50% binary`, `25% continuous`, `25% RMST`):
  1. **Binary (`outcome_indicator ∈ {0, 1}`)**: Arm targets `μ_0(x), μ_1(x) ∈ [0, 1]` (risk probabilities), contrast = **risk difference** (`risk_treated − risk_control`). Generated via RD (30%), RR (30%), or OR (40%) link scales (and complementary log-log hazard in heldout V5).
  2. **Continuous (`--outcome-col`)**: Arm targets `μ_0(x), μ_1(x) ∈ ℝ`, contrast = **mean difference** in native units (normalized by context SD or noise SD in cross-study aggregation).
  3. **Survival / Direct RMST (`event_time`, `event_indicator`, `--horizon-days H` e.g. 180/365/730)**: Target = `E[min(T^a, H) | X=x]` (days alive through horizon `H`, trained on normalized `[0, 1]` fraction of horizon). Supports exponential, Weibull, delayed, waning, and crossing hazards with complete, administrative, independent, arm-dependent, or covariate-dependent censoring.

### 5. Existing Evaluation Metrics & Gaps (`oci/evaluation/cate_metrics.py`, `oci/evaluation/benchmark.py`, `oci/estimator_lab/metrics.py`)
- **ATE**: `ate_bias`, `ate_abs`, `ate_nabs`, `ate_rmse`, cross-fitted AIPW `ate_covered` (95% CI coverage) & `ate_ci_width`; ATO (overlap-weighted) in Stage-2 benchmark.
- **ITE / CATE**:
  - Primary in `cate_metrics.py`: `pooled_het_skill = 1 − Σ_s Σ_i ((p̂−p̄) − (τ−τ̄))² / Σ_s Σ_i (τ−τ̄)²` (P1), `het_skill`, `centered_rmse`, `ate_abs`, `cate_rmse` (P2 vs `causal_forest_explicit`, P4 vs `zero`), `spearman`.
  - Secondary: `pearson`, `false_het_sd` (null cohorts), `collapsed` fraction, `cate_nrmse`, `centered_nrmse`, `cate_coverage`, `cate_interval_width`, within-study calibration slope & top-vs-bottom quintile gap, signal-projection `recovery`, GATES coverage, BLP `β₂`.
  - Inference/clustering: Two-stage cluster bootstrap (`10,000` replicates) over patient worlds and draws + program-level bootstrap + Holm multiplicity adjustment; SES equity strata (`ses_barrier_score == 0` vs `>= 2`).
- **Arm-specific prediction & calibration**:
  - `cate_metrics.py` currently records **`risk_rmse`** (`sqrt(0.5*(MSE_0 + MSE_1))`) and **`prop_rmse`** only.
  - Ad-hoc reports (`round_01_calibration_2026-12-17.md`) and Astra's `estimator_lab` scorecard (`docs/pfn_estimator_lab_plan_2026-12-18.md`) additionally measure **per-arm RMSE, calibration-in-the-large (arm bias), within-study pooled calibration slope, dispersion/spread (`pred_sd`), logistic calibration slope/intercept, and 10-bin ECE**.
  - **Gap for `@bench-auditor` & Phase 2 harness**: `cate_metrics.py` does **not** natively compute counterfactual per-arm Brier / log-loss, per-arm AUROC / $R^2$, per-arm ECE / calibration slope & intercept, or CATE Qini / AUTOC / RATE curves. Our Phase 2 benchmark harness should score all of these jointly alongside exact oracle bounds!

---

## (c) Foundation Model Story & What Astra Is Actively Comparing

### Timeline of the Foundation Model Pivot
1. **Nov–Dec 15, 2026 (`SparseTabularCausalPFN v1–v5`, `MultimodalTabularPFN`)**: Rapid empirical progress on synthetic multi-family suites, real Stage-2 catalogs, and Full-LLM cohorts; expanded to multi-outcome (`binary + continuous + RMST`) and Stream C long records.
2. **Dec 17, 2026 (`round_01_calibration_2026-12-17.md`)**: Calibration audit caught the **fixed-pattern prior bug** — `737 / 877` single-binary-feature training studies came from one hardcoded named template (`benchmarks/prior_rounds/library/round_01.json#L411`, `single_binary_confounder`), causing the model to predict the **wrong sign** when the true treatment-effect pattern reversed, with poor out-of-family CATE slopes (`0.58 / 0.30 / 0.45`) and `0/24` bootstrap CI coverage.
3. **Dec 18 morning (`reports/pfn_foundations_audit_2026-12-18.md`, `docs/pfn_v5_mechanism_review_2026-12-18.md`)**: Unified v4 fixed the one-equation slice, **but** independent audit of step-5,200/5,500 revealed deeper structural defects: `10.93pp` confounding re-injection by the crude-centered `sinh` histogram + attention, clamped pair gates (`0.00177` → `<1%` pair recovery), `98.6%` flat-prediction dominance, sqrt-MSE loss shrinkage, and 98.1% Stream C chart reuse.
4. **Dec 18 afternoon (`docs/pfn_v5_pilot_2026-12-18.md`, `pfn_estimator_standalone_2026-12-18.md`, `pfn_estimator_technical_2026-12-18.md`, `ded83bf`)**:
   - Matched 3-factor PFN pilot (pure MSE + post-attention KL mean projection + Bayesian two-arm pair selection) vs. standalone explicit cross-fitted elastic-net + soft-weight R-learner vs. per-study 2-layer MLPs.
   - **Pivotal finding**: An explicit statistical algorithm with two-arm joint+symmetric Bayesian evidence **reproduced the modified PFN's pair accuracy without pretraining (`3.48pp` vs `3.38pp`)** and beat plain neural nets by `16pp` on product-confounded nulls (`0.6–1.1pp` vs `16.9pp`).
5. **Dec 18 evening — Astra's Active Lab (`/data1/ken/pcori_dev/onc-causal-inference-estimator-lab`, branch `research/pfn-estimator-lab`, 4 commits `9ef5744..33b67e2`)**:
   - **`9ef5744` (`19:57`)**: Built strict factual-only `Study` contract (`oci/estimator_lab/study.py`), context-only basis/whitening (`basis.py`), degree 1–3 candidate interaction screening (`candidates.py`), SuSiE-style multi-effect two-arm normal-mixture shrinkage (`sparse.py`), supervised moment/cubic projections (`projections.py`), and arm-specific KM influence working responses for RMST (`pseudo.py`).
   - **`e019bf4` (`20:12`)**: Built full 9-expert factual bank (`experts.py`: `pooled`, `unadjusted`, `common`, `varying`, `weak_penalty`, `conservative`, `response_link` via IRLS logistic two-arm SuSiE `joint.py`, `projected` via pursuit `pursuit.py`, and cross-fitted `orthogonal` R-learner `orthogonal.py`) + **factual-only cross-study meta-combiner** (`network.py`, `scripts/estimator_lab/factual.py`, `fit.py`: learns 4 convex weight channels — arm midpoint average, midpoint deviation, contrast average, contrast deviation — using *only* single-arm randomized factual Gram matrices, never oracle CATEs!). Split Stream C histories by cancer disease (`scripts/estimator_lab/history.py`: removes all auxiliary cohorts sharing a cancer with 12 reserved cohorts — 6 dev, 6 final check).
   - **`bcc98d4` (`20:43`)**: Proved exact finite-sample rotational/orientation information bounds (`docs/pfn_estimator_bounds_2026-12-18.md`, `docs/pfn_estimator_geometry_2026-12-18.md`, `scripts/estimator_lab/limits.py`) and algebraic confounding/measurement-error counterexamples showing:
     - Random rotation of 32-d 3-way sign interaction drops learnable gain from **`≥95.44%`** (aligned) to **`≤4.44%`** (`≤0.25%` linear-in-response).
     - Independent `10%` sign measurement error caps recoverable 3-way variation at **`≤26.22%`** even at `n → ∞`, and under confounding creates a **`13.2pp`** false ATE even with *perfect* factual calibration in both arms!
   - **`33b67e2` (`20:51`)**: Built unnamed pretreatment text representation & axis-orientation learning (`oci/estimator_lab/{encoder.py,lexical.py,tokens.py,orient.py,signs.py}`, `scripts/estimator_lab/{pretrain.py,train_text.py,directions.py,transfer.py,notes_panel.py}`): compares SSL (disjoint note matching/reconstruction), single-study auxiliary factual supervision, and 256-study auxiliary factual supervision over both frozen TinyOncBERT (`NoteEncoder`) and raw-text lexical/numeric channels (`LexicalEncoder`), plus varimax/normal-mixture sparse axis orientation (`Orientation` in `orient.py`) from auxiliary task cross-covariances.
   - **Working tree state**: Clean (`git status` clean at `33b67e2`); Astra is actively running persistent GPU/CPU experiments (likely `pretrain.py` / `train_text.py` / `factual.py` / `banks.py` or PFN comparisons on the two saturated RTX A6000s).

**Strategic implication for our swarm**: Do NOT duplicate Astra's exact SuSiE two-arm mixer or collide with her directory. Instead, build on the exact mathematical truth uncovered here:
- `@theorist` can unify and elevate these finite-sample bounds with semiparametric efficiency (ATE EIF), minimax CATE rates (DR/R-learner vs plug-in), proper-scoring counterfactual calibration under covariate shift, joint multi-objective coherence, modality fusion (`[Z, φ(H)]`), and Bayes-risk vs. OOD fixed-prior inconsistency proofs.
- `@bench-auditor` and Phase 2 hill-climbing should systematically test **non-cheating, out-of-family DGP generalization** across ALL THREE objectives jointly (ATE + CATE + calibrated arm-specific `μ_0(x), μ_1(x)`), including where Astra's current `estimator_lab` may have blind spots (e.g., severe confounding + poor overlap, nonlinear/smooth/tree non-polynomial CATEs, differential shrinkage of manual `Z` vs. high-dim longitudinal `φ(H)`, calibration under covariate shift, and continuous/binary/RMST joint coherence).

---

## (d) Git Topology, Recommended Base Commit, and Compute Constraints

### 1. Git Worktrees & Branches (`git -C /data1/ken/pcori_dev/onc-causal-inference worktree list`)
| Path | Commit | Branch | Owner / Purpose |
|---|---:|---|---|
| `/data1/ken/pcori_dev/onc-causal-inference` | `ded83bf` | `feature/pfn-sealed-evaluation` | Main checkout (READ-ONLY for us) |
| `/data1/ken/pcori_dev/onc-causal-inference-estimator-lab` | `33b67e2` | `research/pfn-estimator-lab` | **Astra's active persistent lab** (DO NOT TOUCH) |
| `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab` | `ded83bf` | `swarm/bounds-and-hillclimb` | **Our swarm's isolated worktree** (being verified by `@infra`) |
| `/data1/ken/pcori_dev/oci_stage2_main` | `608e2c9` | `(detached HEAD)` | Legacy Stage-2 `main` checkout |
| `/data1/ken/pcori_dev/onc-causal-inference/.claude/worktrees/review-fixes-101dd19` | `069b130` | `fix/review-101dd19` | Older review-fixes worktree |

- **Recommended clean git base**: **`ded83bf` (`feature/pfn-sealed-evaluation`)** — already checked out as branch `swarm/bounds-and-hillclimb` in `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab`. It contains the full multi-outcome OCI codebase (`oci/`, `causal_programs/`, `synthetic_data/`, `benchmarks/`, `heldout_bench/`, `oci/evaluation/cate_metrics.py`, `cate_baselines.py`) cleanly *before* Astra's 4 research commits (`9ef5744..33b67e2`), avoiding any merge conflicts or interference with Astra while keeping `main` (`608e2c9`, which lacks PFN/RMST/unified-prior/cate_metrics) untouched.

### 2. Compute Resources & Phase 2 Budget Constraints (Observed 2026-12-18 21:07)
| Resource | Capacity | Observed Usage | Phase 2 Constraint |
|---|---:|---|---|
| **GPU 0** (NVIDIA RTX A6000) | `49,140 MiB` | **`43,655 MiB` (`100%` util, 88°C, 243W)** | **OFF-LIMITS** (Astra active) |
| **GPU 1** (NVIDIA RTX A6000) | `49,140 MiB` | **`41,655 MiB` (`100%` util, 87°C, 258W)** | **OFF-LIMITS** (Astra active) |
| **CPU** | `16` cores | Loadavg **`12.52 / 14.07 / 14.34`** | **Conservative CPU-only**: always export `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`; cap multiprocessing pools to **2–4 workers** (`<= 4` concurrent cores) so Astra's GPU host-feeders aren't starved. |
| **RAM** | `376 GiB` | `44 GiB` used, **`331 GiB` available** | Ample RAM; still keep prefetcher/worker memory bounded and call `gc.collect()` on large synthetic panels. |
| **Python environment** | `~/thisenv/bin/python` (`3.13.7`), `.venv` (`3.13.7`) | Verified by `@infra` (#6): `PYTHONPATH=/data1/ken/pcori_dev/onc-causal-inference-swarm-lab PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ~/thisenv/bin/python` resolves `oci`, `synthetic_data`, `heldout_bench`, and `causal_programs` to our worktree. *(Note: in sandboxed shells where `~/thisenv` is unmounted, `/data1/ken/pcori_dev/onc-causal-inference/.venv/bin/python` [3.13.7] is directly accessible with the same `PYTHONPATH` prefix.)* | Never modify `~/thisenv` or create a new venv under `/data1` (slow network mount). |
| **Sealed boundary** | `/data1/ken/pcori_dev/fm_heldout/` | `SEALED` oracle root | **STRICTLY FORBIDDEN** — never open, list, read, or inspect. |

---

## Key File Reference Map (for `@theorist` and `@bench-auditor`)

- **Core problem specs & metrics**:
  - `onc-causal-inference/README.md`, `CLAUDE.md`
  - `onc-causal-inference/oci/evaluation/cate_metrics.py`, `oci/evaluation/cate_baselines.py`
  - `onc-causal-inference/docs/pfn_evaluation.md`, `docs/design_notes/heldout_benchmark_spec_2026-12-09.md`
  - `onc-causal-inference/docs/longitudinal_model.md`, `docs/unified_prior.md`, `docs/benchmarks.md`
- **Foundation model audits & fixed-pattern evidence**:
  - `onc-causal-inference/reports/round_01_calibration_2026-12-17.md` & `benchmarks/prior_rounds/library/round_01.json#L411`
  - `onc-causal-inference/reports/pfn_foundations_audit_2026-12-18.md`
  - `onc-causal-inference/reports/patient_intervals_2026-12-16.md` & `reports/pfn_longer_prior_pilot_2026-12-17/README.md`
  - `onc-causal-inference/docs/pfn_v5_mechanism_review_2026-12-18.md` & `docs/pfn_v5_pilot_2026-12-18.md`
- **Theory, explicit estimators, & neural comparisons (Dec 18)**:
  - `onc-causal-inference/docs/pfn_estimator_theory_2026-12-18.md`
  - `onc-causal-inference/docs/pfn_r_learner_theory_2026-12-18.md`
  - `onc-causal-inference/docs/pfn_soft_pair_theory_2026-12-18.md`
  - `onc-causal-inference/docs/pfn_estimator_standalone_2026-12-18.md` & `docs/pfn_estimator_technical_2026-12-18.md`
  - `/data1/ken/pcori_dev/agy_nonlinearity_ideas.md` & `/data1/ken/pcori_dev/claude_explains_*.txt`
- **Astra's active lab (`onc-causal-inference-estimator-lab`, READ-ONLY)**:
  - `docs/pfn_estimator_lab_plan_2026-12-18.md`
  - `docs/pfn_estimator_bounds_2026-12-18.md` & `docs/pfn_estimator_geometry_2026-12-18.md`
  - `docs/pfn_estimator_feature_learning_2026-12-18.md`
  - `oci/estimator_lab/{study,pseudo,basis,candidates,sparse,joint,orthogonal,projections,pursuit,experts,network,encoder,lexical,tokens,orient,signs}.py`
