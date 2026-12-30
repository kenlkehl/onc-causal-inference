# Round 10 Multimodal Clinical Causal Inference Pipeline: Technical Guide & Blind Evaluation Report

**Frozen Evaluation Commit:** `4c2e7506910e872981a9985549ab1df70df6f1ec`  
**Frozen Estimator Commit:** `e04e6d02066c63d5b007b8669c02ab7d3323c2da` (`oci/` tree SHA-1 `200a5d6d626787d8a3f3310eeb73ed69e59b010d`)  
**Post-Sealed Permanent Retirement Commit:** `1c1fc8910d1def1c973f79e8e6602bf58033777c` (`0`-byte diff to `oci/`; `11 / 11` sealed suites permanently locked)  
**Candidate Preset:** `UnifiedCausalPipelineV35.round10_unified()` (opt-in; `V35_BASE` remains production default)  
**Primary Prospective Evaluation:** `adv_r10_sealed` (one-shot blind benchmark, `768` jobs, pre-registered `d8_strict` profile)

---

## 1. Executive Summary & Deployment Decision

### What This Pipeline Does

This repository implements an end-to-end, cross-fitted causal inference pipeline for observational oncology and general clinical cohorts drawn from electronic health records (EHRs). Given a factual cohort with a binary treatment indicator $A \in \{0, 1\}$, an observed clinical outcome $Y$ (or right-censored survival time and event indicator for time-to-event analysis), and up to **six pre-index patient data streams**—all strictly restricted to timestamps $\text{day} \le 0$ prior to the treatment decision—the pipeline jointly estimates:

1. **Population Average Treatment Effect (ATE)** $\psi = \mathbb{E}[Y(1) - Y(0)]$ with boundary-aware 95% confidence intervals via cross-fitted Targeted Maximum Likelihood Estimation (TMLE) and augmented inverse-probability weighting.
2. **Conditional Average Treatment Effects (CATE)** $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$, protected by a finite-sample Best Linear Predictor (BLP) and out-of-fold residual-loss gate so that noisy or underpowered studies return flat (constant-ATE) individualized effects rather than overfitting spurious heterogeneity.
3. **Calibrated Arm-Specific Potential Outcomes** $(\hat{\mu}_0(x), \hat{\mu}_1(x))$ satisfying exact algebraic coherence $\hat{\mu}_1(x) - \hat{\mu}_0(x) = \hat{\tau}(x)$ within domain bounds ($[0, 1]$ for binary risk, $[0, H]$ for Restricted Mean Survival Time [RMST] up to horizon $H$, and unbounded $\mathbb{R}$ for continuous endpoints).
4. **Structural Feasibility Diagnostics & Partial-Identification Bounds:** When a cohort violates operational identifiability (tiny sample size, dense $p > n$ shared confounding, global effective-sample-size collapse, localized treatment-positivity walls, or conditional RMST follow-up walls), the pipeline abstains from releasing a point ATE (`S1`) and reports non-parametric Manski bounds—and, under localized structural positivity or follow-up walls, tighter covariate-stratified identification bounds with valid Imbens–Manski confidence intervals—while flagging unsupported individual query patients.

The six supported pre-index EHR streams are: (1) free-text longitudinal clinical notes (including noisy copy-forward histories and embedded SI numeric measurements), (2) dated clinical encounters with service setting, ICD-10-CM diagnosis codes, CPT procedure codes, and availability lags, (3) longitudinal laboratory panels, (4) longitudinal vital signs, (5) longitudinal patient-reported outcomes (PROs), and (6) optional structured tabular covariates. Whole-modality informative missingness (missing-not-at-random, MNAR) and context-to-query capture-state shifts are modeled explicitly without leaking future outcomes or query-batch statistics.

### Evidence Separation

To prevent benchmark overfitting and preserve prospective validity, this report separates three distinct tiers of empirical evidence:

- **Iterative Development Evidence (`adv_r10_dev`):** A 30-law synthetic development suite (`4` draws per law) used to design and verify the candidate estimator before code freeze.
- **Historical Diagnostic Evidence (Prior Public `*_dev` Suites):** Seven prior-round public development suites (`867` total jobs across `adv_r1_dev`, `adv_r2_dev`, `adv_power_dev`, `adv_r3_dev`, `adv_r4_dev`, `adv_r5_dev`, and `adv_r9_dev`) run purely as a backward-regression check and **strictly excluded from candidate tuning or model selection**.
- **Blind Prospective Evidence (`adv_r10_sealed`):** A strictly disjoint, one-shot 30-law blind benchmark (`8` draws per law; `768` total jobs across `round10_unified`, `V35_BASE`, and `round9_unified`, plus paired numeric-note ablation controls) executed once on the frozen commit `4c2e7506910e872981a9985549ab1df70df6f1ec`.

> [!IMPORTANT]
> **Deployment Decision (Frozen Commit `4c2e7506910e872981a9985549ab1df70df6f1ec`)**
>
> - **Production Default Retained:** **`V35_BASE`** (`UnifiedCausalPipelineV35()`) remains the production default.
> - **Candidate Status:** **`UnifiedCausalPipelineV35.round10_unified()`** is shipped as a **verified opt-in preset** (not promoted to production default).
> - **Formal Blind Verdict (`adv_r10_sealed`, `d8_strict`):** **`3 / 6` gates PASSED** (`Gate 2: 19/19`, `Gate 5: 24/24`, `Gate 6: 9/9` probes), **`99 / 108` Gates 1–5 subchecks PASSED** (`108 / 117` including Gate 6 invariance probes). Nine strict subchecks missed pre-registered thresholds across Gate 1 (`3` orthogonal cross-modal confounding checks), Gate 3 (`3` calibration checks: binary ECE `0.0402` vs `<= 0.035`, continuous bias `0.0627` vs `<= 0.060`, RMST arm slope `1.369` vs `[0.80, 1.20]`), and Gate 4 (`3` narrow RMST follow-up wall checks driven by `1/8` non-abstained draw and `1/8` boundary Jaccard miss). In addition, the blind scorecard formally records `promotion_evidence_complete = False` and `gate6_promotion_ready = False` because the sealed Gate 6 JSON leaves its three inline companion-attestation fields `None`, even though those three checks passed separately on the identical frozen `oci/` tree (`200a5d6d...`) in `m3v4_companion_attestations.json` (`0dd079c5...`).
> - **Empirical Blind Standing (Aggregate Gains vs. Law-Level Breadth):** Across the 768-job blind suite, `round10_unified` delivers substantial aggregate error reductions over both `V35_BASE` and `round9_unified`: scaled ATE MAE drops by **`−52.8% error`** vs `V35_BASE` and **`−26.0% error`** vs `round9_unified`; orthogonal cross-modal confounding RMS bias falls from **`12.41`** (`V35_BASE`) and **`5.55`** (`round9_unified`) to **`1.06` EIF SE**; powered CATE PEHE drops by **`−23.0% error`** vs `V35_BASE` and **`−12.9% error`** vs `round9_unified` with law-mean conditional slope **`1.198`** (inside `[0.75, 1.25]`); binary and continuous arm calibration slopes reach **`0.992`** and **`1.000`**; false ATE abstentions are **`0 / 200`** (vs `1 / 200` for `round9_unified`); and literal primary-reason trap recall reaches **`39 / 40` (`97.5%`)** (vs `33 / 40` for `round9_unified` and `0 / 40` for `V35_BASE`). However, improvements over `round9_unified` are **heterogeneous across regimes rather than uniform**: on strictly paired common support, `round10_unified` improved **`16 / 25`** ATE laws, **`13 / 14`** powered PEHE laws, and **`23 / 25`** primary arm-error laws vs `V35_BASE`, and **`12 / 25`** paired ATE laws, **`12 / 14`** powered PEHE laws, and **`19 / 25`** primary arm-error laws vs `round9_unified`. On clean controls, ATE MAE improved vs `V35_BASE` (`−7.1% error`) but increased vs `round9_unified` (`+6.6% error`, `+0.0063 σ_Y`, within the `<= +0.015` gate); in an exploratory roster check excluding the 6 targeted orthogonal-confounding (`F4`) and numeric-note (`F3`) laws, paired ATE MAE over the remaining 19 laws was `−14.0% error` vs `V35_BASE` and **`+5.1% error`** vs `round9_unified`.
> - **Verified Public APIs:** Both the combined study entrypoint `fit_predict()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21307-L21350)) and the standalone zero-pickle deployment lifecycle `fit()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21740-L21871)), `predict()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21873-L21907)), `save()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21909-L21926)), `load()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21929-L22159)), and `compute_saved_state_digest()` ([persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L4748-L4758)) are implemented, tested, and verified at commit `4c2e7506` (and unchanged at `1c1fc891`).

### Plain-English Glossary of Key Causal & Statistical Terms

| Term | Plain-English Definition |
|---|---|
| **ATE / CATE** | **Average Treatment Effect** $\mathbb{E}[Y(1) - Y(0)]$ across the whole cohort, and **Conditional Average Treatment Effect** $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$ for a patient with baseline profile $x$. |
| **EIF / EIF SE** | **Efficient Influence Function** (and its asymptotic standard error), the semiparametric benchmark variance floor for estimating the ATE when treatment propensity and outcome models are learned flexibly via cross-fitting. |
| **Direct Calibrated Riesz Balancing** | Learning treatment-reweighting functions $\hat{\alpha}_a(x)$ directly to balance baseline covariates via a convex calibration loss, rather than solely inverting estimated propensity scores $1 / \hat{e}(x)$. |
| **OAL (Outcome-Adaptive $L_2$)** | Regularized propensity estimation that shrinks weights on pure instrumental variables (predictors of treatment that do not affect outcome) while retaining true confounders. |
| **RMST** | **Restricted Mean Survival Time** up to a prespecified clinical horizon $H$ (e.g., mean days alive within $H$), well-defined even when survival curves cross and proportional hazards fail. |
| **PEHE** | **Precision in Estimation of Heterogeneous Effect**, $\sqrt{\mathbb{E}[(\hat{\tau}(X) - \tau^*(X))^2]}$ — root-mean-squared error of individualized treatment-effect estimates (lower is better). |
| **Calibration Slope** | Regression slope of true outcomes (or true CATEs) against model predictions (on the logit scale for binary risk, OLS for continuous/RMST/CATE); `1.00` is ideal, `< 1.00` indicates over-dispersed predictions, and `> 1.00` indicates under-dispersed predictions. |
| **Partial Identification (Manski & Stratified Bounds)** | When positivity or follow-up fails so a single point ATE is not identifiable from data alone, worst-case bounds (unstratified Manski bounds, or tighter covariate-stratified bounds when the violation is localized to a subgroup) bracket the true ATE without unverifiable extrapolation. |

---

## 2. End-to-End Architecture Overview

The pipeline enforces a **strictly outside-in nested cross-fitting architecture**: every data-dependent transformation—vocabulary selection, longitudinal scaling, numeric-mention clustering, cross-modal interaction discovery, nuisance estimation, propensity calibration, outcome calibration, support-wall detection, and CATE model selection—is fitted strictly inside training folds $D_{-k}$ and evaluated row-independently on held-out validation folds $D_k$ and query patients $Q$. Query covariates never influence training statistics, and predicting a query cohort in one batch produces bit-identical (`0.0` max discrepancy) estimates to predicting each query patient individually.

```mermaid
flowchart TD
    IN["1. Pre-Index Multimodal Inputs (day <= 0): Notes, Encounters, Labs, Vitals, PROs, Tabular"]
    VAL["Schema Validation & Pre-Index Enforcement (FactualStudy / TrainingCohort / QueryCohort)"]
    FEAT["2. Fold-Local Multimodal Representation: Longitudinal Trajectories, Modality Presence, Dated Encounters, Wide Screening"]
    TEXT["Clinical Note Path: Copy-Forward Dedup + Frozen TinyOncBERT Embeddings + SI-Canonical Compositional NumKM"]
    GATE1["3. Pre-Fit & Structural Support Gates: Gate I1 (Sample/Event), Gate I4 (Positivity Walls), Gate I5 (RMST Follow-Up Walls)"]
    NUIS["4. Cross-Fitted Nuisance & Confounding: 2-Fold Orthogonal Cross-Modal Bilinear Discovery, Direct Calibrated Riesz SL, OAL Propensity Guard, Outcome / Exact-Time RMST Models"]
    GATE2["5. Post-Fit Feasibility & Arbitration: Gate I2 (Dense p>n), Gate I3 (Kish ESS), I3-vs-I4 Complement Arbitration"]
    DEC{"Decision State"}
    S1["State S1 (ATE Abstained): Manski & Covariate-Stratified Bounds + Imbens-Manski CIs + Unsupported Query Mask"]
    TMLE["6. Cross-Fitted TMLE ATE & Boundary-Aware 95% CI + Deployed-Arm Calibration (Binary Log-Odds, Continuous/RMST Midpoint)"]
    CATE["7. Finite-Sample CATE Gate (DR-BLP, Robinson BLP, Residual-Loss Check) & 3-Family Empirical-Bayes Stack"]
    S2["State S2 (ATE Released, Flat CATE): Constant-Contrast Box+Moment Projection"]
    S3["State S3 (ATE + Individualized CATE Released): Exact Scalar-Dual Box+Moment Coherence Projection"]
    PERSIST["8. Production Deployment: FittedCohortState -> Zero-Pickle Atomic .save()/.load() + SHA-256 Digest -> Row-Independent .predict()"]

    IN --> VAL --> FEAT
    VAL --> TEXT
    FEAT --> GATE1
    TEXT --> GATE1
    GATE1 --> NUIS --> GATE2 --> DEC
    DEC -->|"Infeasible / Structural Wall"| S1
    DEC -->|"Operationally Feasible"| TMLE --> CATE
    CATE -->|"Null / Underpowered"| S2
    CATE -->|"Powered HTE"| S3
    S1 --> PERSIST
    S2 --> PERSIST
    S3 --> PERSIST
```

### Stage-to-Source-File Map

Every file link below points to the verified source at frozen commit `4c2e7506910e872981a9985549ab1df70df6f1ec`.

| Pipeline Stage | Responsibility | Primary Frozen Source Module(s) |
|---|---|---|
| **0. Input & Output Contracts** | Pre-index timestamp enforcement (`day <= 0`), binary/RMST validation, `CausalPrediction` strict schema & canonical digests | [schema.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/schema.py#L74-L478), [schema.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/schema.py#L579-L2351) |
| **1. Multimodal Featurization** | Longitudinal labs/vitals/PRO trajectories, clause-scoped lexical cues, dated encounters, modality presence & capture-state shift, wide tabular screening | [featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L3940-L6008), [modality_presence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/modality_presence.py#L186-L443), [encounter_features.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/encounter_features.py#L623-L735), [wide_screen.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/wide_screen.py#L472-L635) |
| **2. Clinical Text & Numeric Notes** | Copy-forward deduplication, frozen `TinyOncBERT` embeddings, SI unit canonicalization, masked-anchor compositional numeric clustering (NumKM) | [neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L176-L333), [neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L744-L2759), [neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L1022-L1301), [neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L3370-L4306) |
| **3. Orthogonal Confounding & Balancing** | 2-fold internal cross-fitted cross-modal bilinear discovery, sentence-set/MKL tensor blocks, Direct Calibrated Riesz SuperLearner, fold-local OAL propensity guard | [round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L1801-L1850), [round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L2705-L3394), [round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L5280-L6119), [feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L1320-L1728) |
| **4. Feasibility, Walls & Bounds** | Gates I1–I5, I3-vs-I4 complement arbitration, localized positivity & RMST follow-up wall partitioning, Manski & covariate-stratified bounds + Imbens–Manski CIs | [feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L453-L646), [feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L1788-L2444), [joint_support.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/joint_support.py#L667-L1602), [followup_support.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/followup_support.py#L2411-L3543), [stratified_bounds.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/stratified_bounds.py#L1167-L2249) |
| **5. Outcome, RMST, Calibration & CATE** | Outer cross-fitting driver, exact-event-time non-PH RMST survival/censoring models, TMLE ATE, binary/continuous/RMST arm calibration, 3-family EB CATE stack & coherent projection | [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L5459-L5770), [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L8293-L12610), [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L16756-L20485), [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L512-L2377) |
| **6. Production Inference & Persistence** | Standalone `.fit()`/`.predict()`/`.save()`/`.load()`, pure-data `FittedCohortState` predictors, zero-pickle atomic `.zip`/directory serialization & SHA-256 verification | [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21740-L22159), [fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L2695-L3524), [fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L4064-L4361), [persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L2807-L3025), [persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L4748-L4773) |

### Verified Mathematical Invariances

Under the conditions tested in the Gate 6 public invariance battery (Section 4) and unit suite, the implementation targets and verifies six structural invariances:

- **Query-Batch Independence (`0.0` observed error):** $\hat{f}(x_i; Q) \equiv \hat{f}(x_i; \{x_i\})$ across query patients $i$, because query covariates never influence training fold fits or scaling statistics.
- **Treatment-Swap Equivariance:** Relabeling $A \mapsto 1 - A$ negates $\widehat{\text{ATE}}$ and $\hat{\tau}(x)$, swaps $(\hat{\mu}_0, \hat{\mu}_1) \mapsto (\hat{\mu}_1, \hat{\mu}_0)$, and flips identification bounds $[L, U] \mapsto [-U, -L]$ (verified to `<= 2.33e-09` normalized error in Gate 6).
- **Continuous Affine Equivariance (Including Sign Reversal):** Transforming a continuous outcome $Y \mapsto c Y + b$ (for tested $c > 0$ and $c < 0$) maps $\widehat{\text{ATE}} \mapsto c\,\widehat{\text{ATE}}$, $\widehat{\text{SE}} \mapsto |c|\,\widehat{\text{SE}}$, and $\hat{\mu}_a \mapsto c\,\hat{\mu}_a + b$ (verified to `<= 2.75e-09` normalized error).
- **Column-Permutation & Sign-Coding Invariance:** Reordering manual tabular columns or flipping binary indicator encodings preserves causal estimates up to small solver tolerances (`<= 5.51e-05` observed in Gate 6).
- **Note-Order Invariance (`0.0` observed error):** Shuffling the input tuple order of pre-index `PatientNote` entries produces bit-identical predictions because chronological sorting and set pooling are deterministic.
- **RMST Horizon Scaling Equivariance:** Rescaling observed event times and horizon $(T, H) \mapsto (\kappa T, \kappa H)$ scales RMST arm predictions and ATE by $\kappa$ (`1.62e-14` observed normalized error).

---

## 3. Component-by-Component Code Walkthrough

### 3.1 Multimodal Featurization, Longitudinal Trajectories & Modality-Presence Tracking

Raw patient histories are converted into block-separated `float64` matrices strictly inside each training fold by `MultimodalLongitudinalFeaturizerV2` ([featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L3940-L6008)), returning a `BlockFeaturesV2` container ([featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L892-L915)) that separates compact physiological trajectories, high-dimensional sparse text indicators, and measurement-cadence summaries.

- **Longitudinal Numeric Streams (Labs, Vitals, PROs):** For every observed analyte or symptom scale, the featurizer summarizes pre-index level, recency, velocity/slope, range/volatility, missingness indicators, and observation cadence—all winsorized, median-imputed, and robustly scaled strictly from training-fold quantiles (`fit_transform_fold_with_query()`, [featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L5694-L5719)).
- **Clause-Scoped Lexical & Narrative Numerics:** `tokenize_clinical_scope()` ([featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L1367-L1625)) applies universal English clause-bounded pre- and post-negation and uncertainty scope tagging so negated findings are separated from affirmed active states, while `extract_note_numeric_mentions()` ([featurizer_v2.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/featurizer_v2.py#L1638-L1797)) parses lightweight key–value numeric mentions for lexical deduplication.
- **Modality Presence & Capture-State Shift:** When `use_modality_presence=True` (enabled in `round9_unified` and `round10_unified`), `prepare_modality_presence_cache()` and `fit_modality_presence_map()` ([modality_presence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/modality_presence.py#L186-L366)) construct fold-local stream-availability indicators and pairwise missingness interactions to adjust for whole-modality MNAR confounding. Independently, `compute_capture_state_shift()` ([modality_presence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/modality_presence.py#L383-L443)) evaluates each query patient's joint stream-capture pattern strictly against the training cohort support to emit a row-independent `unseen_modality_capture_query_mask`.
- **Dated Encounters & Wide Tabular Screening:** `fit_encounter_features()` ([encounter_features.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/encounter_features.py#L673-L735)) encodes `PatientEncounter` feeds (`encounter_mode="sequence"`, `encounter_rich_features=True`) capturing utilization, setting chronology, rare ICD-10-CM/CPT codes, within-visit diagnosis-by-procedure co-occurrence, and billing/availability lags while distinguishing missing feeds (`None`) from observed empty feeds (`()`). For wide structured cohorts ($d \gg 100$), `select_columns()` and `WideScreen` ([wide_screen.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/wide_screen.py#L472-L635)) screen correlated high-dimensional manual columns fold-locally while preserving raw columns for empirical support auditing.

### 3.2 Clinical Text Encoding & Compositional SI Numeric-Note Extraction

Free-text EHR notes frequently combine multi-visit copy-forward boilerplate with high-leverage clinical concepts and quantitative measurements expressed in varying syntactic styles and physical units.

- **Copy-Forward Deduplication & Frozen Clinical Embeddings:** `extract_cross_visit_novel_notes()` ([neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L176-L219)) and `strip_copy_forward_blocks_for_numeric()` ([neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L222-L303)) strip verbatim carried-forward blocks from subsequent visits in a strictly row-independent, note-order-invariant manner. `FrozenClinicalNoteEmbedder` ([neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L744-L2759)) runs a pinned offline encoder (`TinyOncBERT-6L-384d`, resolved via `resolve_offline_encoder()`, [neural_text.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_text.py#L306-L333)) with chunked positional pooling (`note_max_chunks_per_note=20`) and fold-local SVD compression across both full histories and cross-visit novel text.
- **SI Physical Unit Canonicalization & Compositional NumKM:** To capture steep clinical thresholds embedded in prose without memorizing analyte names or benchmark templates, `canonicalize_note_units_text()` ([neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L1022-L1078)) performs universal physical SI prefix/unit normalization row-independently. `parse_patient_numeric_mentions()` ([neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L1179-L1301)) masks each numeric literal with `[MASK]` and pairs it with its canonical value, unit family, and timestamp. `NeuralNumericMentionEncoder` ([neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L1409-L2389)) embeds the masked linguistic context once per unique clause, and `fit_transform_fold_num_km()` ([neural_numeric.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/neural_numeric.py#L3370-L4306)) clusters masked anchors strictly on `tr_idx`. Under Round 10's `use_r10_scale_aware_numkm=True`, clustering respects physical unit families and scale structure, emitting earliest, latest, signed fold-change, and dispersion features per discovered clinical quantity so tree and spline learners can recover nonlinear quantitative ratios across mixed SI units.

### 3.3 Orthogonal Cross-Modal Confounding, Direct Calibrated Riesz Balancing & OAL Propensity Guard

A central challenge in multimodal clinical causal inference is **residual interaction confounding (RIC)**: a cross-modal interaction (such as a clinical note concept interacting with a laboratory value, encounter code, or modality-presence state) that drives both treatment assignment and outcome while exhibiting **zero marginal correlation** with either variable alone. Standard additive propensity and outcome learners fail catastrophically in this regime.

- **2-Fold Internal Cross-Fitted Bilinear Discovery:** Enabled via `use_r10_xmodal_bilin=True`, `fit_crossfit_xmodal_bilinear_features()` ([round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L2705-L3394)) executes strictly inside each outer training fold $D_{-k}$ using an internal 2-fold split so that validation and query rows never touch discovery. It searches across orthogonalized modality pools (linear $\times$ linear, linear $\times$ Frobenius-isometric $\text{Sym}^2$ nonlinear pools, nonlinear $\times$ nonlinear, and sparse high-dimensional pairs) using $O(d_a) \times O(d_b)$-invariant SVD projections and 1-DOF held-out Bonferroni screening, returning a frozen row-independent `CrossModalBilinearModel` ([round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L2379-L2518)). Alongside sentence-set spectral blocks (`fit_transform_sentence_set_blocks()`, [round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L1027-L1239)) and Schur-product MKL tensors (`build_mkl_tensor_feature_dicts()`, [round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L1328-L1601)), these discovered interactions enter propensity, Riesz, and outcome stacks across all three outcome types.
- **Direct Calibrated Riesz Representer SuperLearner:** Rather than relying solely on inverted logistic propensities $1/\hat{e}(X)$—which can suffer extreme weights or finite-sample covariate imbalance—`fit_calibrated_riesz_sl_arm()` ([round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L5280-L6119)) directly learns arm-specific balancing weights $\hat{\alpha}_a(X)$ by minimizing the strictly convex Tan (2020) calibration stacking loss via `solve_tan_cal_simplex()` ([round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L1801-L1850)), augmented in Round 10 by an explicit intercept-only null propensity candidate (`use_r10_prop_null_cand=True`) to prevent spurious variance inflation in randomized or weakly confounded cohorts. Outer-fold effective sample size is further stabilized label-freely via `stabilize_riesz_fold_refit_ess()` ([arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1913-L1962)).
- **Outcome-Adaptive L2 (OAL) Propensity Guard:** When high-dimensional pure instrumental variables strongly predict treatment $A$ without affecting outcome $Y(a)$, inverse-propensity weighting inflates ATE variance without reducing bias. `fit_fold_local_oal_propensity_blend()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L1320-L1728)) implements a strictly $D_{-k}$-local Shortreed–Ertefaie outcome-adaptive $L_2$ propensity and Riesz blend with fold-local clipping (`eta_clip_by_fold`), inner-fold feature standardization, treatment-swap symmetry, and a debiased Hausman shift guard so true confounders are preserved while pure instruments are down-weighted.

### 3.4 Outcome & RMST Survival Modeling, Arm Calibration & Finite-Sample CATE Gating

Each outer fold is coordinated by `_fit_outer_fold_universe()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L16756-L20485)) inside `_OutsideInCausalPipelineBase._fit_valid_study()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L22161-L25969)).

- **Binary & Continuous Outcome Stacks:** For binary and continuous endpoints, arm-specific and pooled SuperLearners combine exact joint-block ridge/logistic models (`ExactJointBlockRidgeModel`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L1874-L1922)), pair-spline and Nyström/additive-RKHS smooth learners, LightGBM, ExtraTrees, residual MLPs, and sparse $L_1$/elastic-net experts.
- **Exact-Event-Time Non-PH RMST Survival Engine:** Right-censored time-to-event cohorts use `_ExactTimeRMSTArmModel` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L8293-L11141)) paired with the treatment-swap-symmetric `_PooledRMSTCensorModel` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L11144-L11542)) to model non-proportional hazards (including crossing survival curves) via Breslow complementary log-log hazards and LightGBM hazard boosters, integrating survival functions over $[0, H]$ and forming exact Robins–Rotnitzky martingale AIPCW pseudo-outcomes (`compute_rmst_pseudo_outcome()`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L5975-L6039)). Under `use_r10_small_n_rmst=True`, low-censoring small-$n$ survival cohorts preserve non-degenerate prognostic variation without triggering spurious horizon collapse.
- **TMLE ATE & Two-Stage Arm Calibration:** Untouched outer out-of-fold nuisances drive exact cross-fitted TMLE ATE and boundary-aware standard errors (`_honest_tmle_ate_and_ci()`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L11892-L12150)). Arm predictions undergo fold-local importance-weighted calibration (`calibrate_arm_predictions()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L512-L1262)) and swap-symmetric deployed-arm calibration (`calibrate_deployed_arm_pair()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1484-L1910)):
  - Binary arms (`use_r10_bin_logodds_cal=True`) use post-gate shared-slope log-odds calibration with Krogh–Vedelsby bagging (`fit_binary_outer_oof_shared_calibrator()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1965-L2377)) and exact 1D monotone logit-intercept moment projection (`project_logit_moment_arms()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1324-L1370)).
  - Continuous and RMST arms apply fixed-across-$\alpha$ midpoint calibration (`calibrate_continuous_midpoint_once()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1373-L1430); `calibrate_rmst_midpoint_once()`, [arm_calibration.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/arm_calibration.py#L1433-L1481)) so arm recalibration never distorts CATE estimates.
- **3-Family Empirical-Bayes CATE Stack & Finite-Sample Gating:** `_fit_cate_experts_set()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L15022-L15805)) and `_fit_r10_3family_cate_stack()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L5459-L5597)) combine smooth R-learners/DR-learners, threshold/tree causal forests and boosted DR-trees, and—for binary endpoints (`use_r10_logit_dina_cate=True`)—a log-odds DINA CATE learner (`DinaLogitPredictor`, [fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L1209-L1284)), regularized via Empirical-Bayes Stein/bagged shrinkage (`_eb_bagged_cate_scale_oof()` and `_eb_stein_cate_scale()`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L5600-L5770)). `evaluate_cate_feasibility_and_blp()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L2148-L2292)) combines HC3 DR-BLP and Robinson BLP tests with out-of-fold residual-loss gating to select between `S2` (flat constant contrast via `project_constant_contrast_box_and_moments()`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L12467-L12516)) and `S3` (individualized CATE via `project_joint_box_and_moments()` or `project_midpoint_preserving_arms()`, [unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L12425-L12610)).

### 3.5 Structural Feasibility, Wall Detection, Sharp Identification Bounds & Schema Contracts

Instead of silently extrapolating when causal identification fails, the pipeline implements a five-gate operational feasibility screen (`I1`–`I5`) separated cleanly into **Regime A** (global finite-sample/shape/ESS infeasibility, where only unstratified Manski bounds apply for bounded outcomes) and **Regimes B/C** (localized structural positivity or follow-up walls, where covariate-stratified sharp bounds tighten identification dramatically):

1. **Gate I1 (Pre-Fit Sample & Event Support):** `evaluate_prefit_feasibility()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L576-L646)) checks minimum sample size, per-arm counts, and binary/RMST event support (`insufficient_sample_size`).
2. **Gate I2 (Hostile Dense $p > n$ Confounding):** `compute_shape_diagnostics()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L453-L565)) and `evaluate_postfit_ate_feasibility()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L1788-L2131)) combine effective rank and permutation confounding tests to abstain on dense $p > n$ shared confounding (`hostile_data_shape_infeasible`) while designed to avoid false abstentions on high-dimensional RCTs or high-dimensional strong-IV cohorts where $X_I \perp Y(a) \mid X_P$ (verified `0/200` false abstentions on `adv_r10_sealed`).
3. **Gate I3 (Collapsed Kish ESS) & Confounder-Screened IV Guard:** `evaluate_postfit_ate_feasibility()` uses fold-local confounder-screened propensities (`compute_fold_local_confounder_screened_propensity()`, [feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L849-L1160), enabled by `use_r10_iv_gate_i3=True`) to guard against strong instrumental variables falsely triggering `collapsed_ess_infeasible` while targeting genuinely confounded ESS collapse.
4. **Gate I4 (Localized Treatment Positivity Wall) & I3-vs-I4 Arbitration:** `fit_fold_local_positivity_partitions_full()` ([joint_support.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/joint_support.py#L849-L1300)) and `joint_assignment_screen()` ([joint_support.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/joint_support.py#L1469-L1602)) discover fold-local empty-arm regions $U_a^{(k)}$ across tabular, text, and multi-window features. `compute_rb_complement_overlap()` and `arbitrate_gate_i3_vs_i4()` ([feasibility.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/feasibility.py#L2295-L2444)) verify Rao-Blackwellized overlap and minimum supported complement mass (`use_r10_min_complement_mass=True`) to distinguish global ESS collapse (`I3`) from localized positivity walls (`I4`, `treatment_positivity_violation`).
5. **Gate I5 (Conditional RMST Follow-Up Wall):** `eval_g3_weibull4_wall_gate()` and `run_oof_rmst_censor_support_proposals()` ([round3_components.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/round3_components.py#L6194-L6748)) combine with `fit_fold_local_followup_partitions()` and `screen_followup_support()` ([followup_support.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/followup_support.py#L2411-L3543)) to detect covariate subgroups whose censoring survival collapses prior to horizon $H$ (`insufficient_conditional_followup_support`, `use_r10_followup_wall=True`) while aiming to prevent false triggers on sparse-but-supported RMST cohorts.
6. **Sharp Stratified Bounds & Strict Schema Validation:** `compute_stratified_identification_bounds()` and `imbens_manski_critical_value()` ([stratified_bounds.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/stratified_bounds.py#L1167-L2249)) compute fold-local covariate-stratified identification intervals $[L, U]$ and Imbens–Manski population CIs strictly for bounded outcomes under Regimes B/C (leaving `stratified_ate_bound=None` under Regime A and never fabricating continuous Manski bounds; nominal finite-sample coverage depends on regularity and partition stability and is audited empirically in Gate 4). All inputs (`PatientNote`, `PatientEncounter`, `PatientHistory`, `FactualStudy`, `TrainingCohort`, `QueryCohort`) and outputs (`CausalPrediction.validate()`, `build_r9_digest_payload_v2()`, `build_r9_digest_payload_v3()`) are enforced fail-closed in [schema.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/schema.py#L74-L2351), preserving all `4/4` bit-exact legacy `v2` golden digests alongside hardened `v3` validation.

### 3.6 Production Deployment API: Zero-Pickle `.fit()`, `.predict()`, `.save()` & `.load()`

Historically, research pipelines only supported transductive `fit_predict(study)` where training and query patients had to be supplied together. Commit `4c2e7506` (preserved identically at `1c1fc891`) ships a verified **inductive production lifecycle** with **zero `pickle` usage**:

- **Pure-Data Inference State:** Calling `fit()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21740-L21871)) on a `TrainingCohort` (or strictly context-only slice of a `FactualStudy`, never touching query fields) populates a pure-data `FittedCohortState` ([fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L3470-L3524)) containing per-fold `FittedFoldState` structs ([fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L2964-L3012))—pure NumPy arrays, pure-array tree forests, LightGBM text model strings, and scalar dual multipliers `ProjectionParams` ([fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L2695-L2790)) with zero training reference arrays retained for Stage-4/Stage-6 projection.
- **Row-Independent Out-of-Sample Inference:** `predict()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21873-L21907)) delegates to `predict_from_fitted_state()` ([fitted_predict.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/fitted_predict.py#L4064-L4361)), accepting a `QueryCohort`, `FactualStudy`, or NumPy array and reproducing `fit_predict()` query outputs row-independently.
- **Persistence Format & Atomicity Scope (`.zip` vs. Directory):** `save()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21909-L21926)) invokes `save_fitted_state()` ([persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L2865-L3025)) to serialize strictly three payloads—RFC-8259 `manifest.json`, compressed NumPy `arrays.npz`, and `lgb_models.json`—recording SHA-256 checksums for every payload plus dual single-file and bundle tokenizer hashes for the offline neural encoder (`verify_and_resolve_encoder_dir()`, [persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L2807-L2857)). For single-file `.zip` targets (recommended for deployment), writes are **atomically whole-archive replaced** via a sibling temporary file, `fsync()`, and `os.replace()`. For directory targets (`as_directory=True` or trailing separator), each of the three member files is written and replaced atomically **per member** (not as a single atomic directory-tree swap), so concurrent readers of an overwritten directory should prefer `.zip` archives or versioned paths.
- **Fail-Closed Validation & External Digest Custody:** `compute_saved_state_digest()` ([persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L4748-L4758)) and `load()` ([unified_v3.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/unified_v3.py#L21929-L22159)) / `load_fitted_state()` ([persistence.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/oci/swarm_pipeline/persistence.py#L4761-L4773)) enforce zip-member whitelisting (anti-ZipSlip, zero unreferenced arrays or boosters), class-versioned `estimator_config` allowlists, non-coercing recursive predictor decoding, mode-specific `ProjectionParams` invariants across all four projection modes, and inferential consistency checks derivable from persisted summaries. Internal manifest SHA-256 hashes detect accidental corruption and inconsistent edits, whereas cryptographic authenticity against deliberate archive modification requires retaining the `compute_saved_state_digest(path)` output in separate external custody and passing it as `expected_digest=...` at load time.

#### Verified Usage Example (Frozen Commit `4c2e7506`)

```python
from oci.swarm_pipeline.persistence import compute_saved_state_digest
from oci.swarm_pipeline.schema import QueryCohort, TrainingCohort
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

# 1. Instantiate production default (V35_BASE) or opt-in Round 10 preset:
est = UnifiedCausalPipelineV35.round10_unified()

# 2. Option A — Transductive study evaluation (fit + predict in one call):
# pred = est.fit_predict(factual_study, seed=0)

# 3. Option B — Inductive train -> zero-pickle save -> tamper-checked load -> predict:
train_cohort = TrainingCohort(
    study_id="cohort_001",
    outcome_type="binary",          # "binary" | "continuous" | "rmst"
    modality="multimodal",          # "tabular_only" | "multimodal"
    A_ctx=A_train,
    Y_ctx=Y_train,
    X_manual_ctx=X_train,           # optional structured covariates
    histories_ctx=histories_train,  # tuple[PatientHistory, ...] with day <= 0.0
)
est.fit(train_cohort, seed=0)

artifact_path = est.save("models/r10_cohort_001.zip")
trusted_digest = compute_saved_state_digest(artifact_path)

loaded = UnifiedCausalPipelineV35.load(
    artifact_path,
    expected_digest=trusted_digest,  # fail-closed SHA-256 authenticity check
)
pred_new = loaded.predict(
    QueryCohort(X_manual=X_new, histories=histories_new)
)
```

---

## 4. Blind Prospective Evaluation (`adv_r10_sealed`, 768 Jobs, `d8_strict`)

### Study Design (Aggregate Scope Only)

The blind prospective benchmark `adv_r10_sealed` was executed **exactly once** on the frozen commit `4c2e7506910e872981a9985549ab1df70df6f1ec` against two independently authenticated baselines run on the exact same studies:

1. **`V35_BASE`** (`UnifiedCausalPipelineV35()`, current production default; `240` factual jobs).
2. **`round9_unified`** (`UnifiedCausalPipelineV35.round9_unified()`, prior-round opt-in champion anchored to archival commit `5a8fd576`; `240` factual jobs).
3. **`round10_unified`** (`UnifiedCausalPipelineV35.round10_unified()`, candidate; `240` factual jobs + `48` paired numeric-note ablation controls = `288` jobs).

The suite spans **30 strictly disjoint synthetic clinical laws** (`8` independent draws per law = `240` factual studies per model; `768` total committed jobs, `0` execution errors, `0` invalid states) across six stress families (`F1` arm calibration/heterogeneity/copy-forward notes; `F2` whole-modality MNAR & unseen capture-state shift; `F3` rare encounters & steep SI numeric-threshold multi-note prose; `F4` orthogonal zero-marginal cross-modal confounded nulls; `F5` five ATE infeasibility traps, six negative controls, and two matched smooth/tree HTE power pairs; `F6` wide correlated-noise tabular/multimodal controls) and all three outcome types (binary, continuous, RMST). Exactly **25 laws (`200` draws)** are operationally ATE-feasible (`14` powered CATE laws / `112` draws; `11` null or underpowered CATE laws / `88` draws), and **5 laws (`40` draws)** are ATE infeasibility traps. All metric normalization units follow the immutable pre-registered contract ([protocol_r10.md](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/protocol_r10.md)): ATE MAE, PEHE, continuous arm RMSE/bias, and CATE bias are divided by law outcome scale $\sigma_Y$; RMST RMSE/bias/ECE are divided by horizon $H$ once; binary excess Brier, 10-bin oracle ECE, and marginal bias are dimensionless.

### Gate-Level Scorecard Overview (`d8_strict`)

| Gate | Formal Status | Subchecks Passed | Key Blind Outcome (`round10_unified`) |
|---|---|---:|---|
| **Gate 1 (ATE / Orthogonal RIC / CI)** | `FAIL` | `14 / 17` | ATE MAE `0.0743` (`−52.8% error` vs V35, `−26.0% error` vs R9); overall CI cov `89.0%`; F4 RMS `1.058` vs `12.41` (V35) & `5.55` (R9) — missed 3 strict F4 thresholds |
| **Gate 2 (CATE / HTE Gating)** | **`PASS`** | **`19 / 19`** | PEHE `0.3949` (`−23.0% error` vs V35, `−12.9% error` vs R9); beats-flat `94.6%`; open rate `94.6%` (`14/14` powered laws); slope `1.198`; null false-open `5.7%` |
| **Gate 3 (Arm Calibration & Coherence)** | `FAIL` | `25 / 28` | `249/249` (`100%`) hard coherence & domain; binary slope `0.992`, cont slope `1.000`, `0` degenerate arms — missed `bin_ece` (`0.0402`), `cont_bias` (`0.0627`), `rmst_slope` (`1.369`) |
| **Gate 4 (Abstention & Bounds)** | `FAIL` | `17 / 20` | `0 / 200` false ATE abstentions; `39 / 40` (`97.5%`) literal primary trap recall; Manski CI `31/32` (`96.9%`), Stratified CI `15/16` (`93.8%`) — missed 3 narrow RMST wall checks |
| **Gate 5 (6-Stream MNAR & Numeric Prose)** | **`PASS`** | **`24 / 24`** | F2 MNAR ATE `−78.2% error` / Arm `−56.7% error` vs V35; capture-shift `100%` recall / `0.0%` FPR; numeric ablations `−22.1%` to `−23.8% error` |
| **Gate 6 (Invariances & Probe 6)** | **`PASS`** | **`9 / 9`** | `8/8` strict mathematical invariance probes + 5-seed monotone Probe 6 passed; `3/3` companion attestations passed on identical frozen `oci/` tree |
| **Combined Verdict** | **`3 / 6` Gates** | **`99 / 108`** *(Gates 1–5)* / **`108 / 117`** *(incl. Gate 6)* | **`V35_BASE` retained as production default; `round10_unified` verified opt-in** |

---

### Gate 1 — ATE Estimation, Orthogonal Cross-Modal RIC Elimination & CI Coverage (`FAIL`, `14 / 17`)

*Note on common denominators & strong-IV pairing:* `round9_unified` falsely abstained on `1 / 200` operationally ATE-feasible draws (`r10_sealed_f5_negctrl_highdim_strong_iv`, draw 6), yielding `n = 199` paired common-support draws vs `round9_unified` (`n = 71` on `clean_controls`) compared to `n = 200` (`n = 72`) vs `V35_BASE`. All **aggregate** Gate 1–5 comparisons below use the adjudicator's equal-law common-support averages (`scorecard_d8_strict.json`, SHA-256 `6c4a5204...`); paired draw-level SEs are reported in the Uncertainty column. By contrast, the scorecard's **per-law** table averages each model over its own released draws independently—on `r10_sealed_f5_negctrl_highdim_strong_iv`, that released-set comparison gives `0.243596 -> 0.240663` (`−1.2% error`, `8` vs `7` draws), whereas restricting both models to the **identical 7 common released draws** reverses the sign to `0.243596 -> 0.246309` (**`+1.1% error`**). Both figures are reported explicitly in the per-law table below.

| Metric | Dir / Target | `d8_strict` Threshold | `V35_BASE` | `round9_unified` | `round10_unified` | Δ vs `V35_BASE` | Δ vs `round9_unified` | Common / Elig. Denom. | Abst. / Miss. | Uncertainty (Paired SE / Counts) | Status |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| **Scaled ATE MAE (Identifiable)** | `↓` | `≤ −15.0% error` vs V35; `≤ −10.0% error` vs R9 | `0.1574` | `0.1008` *(common)* | **`0.0743`** *(`0.0746` vs R9)* | **`−52.8% error`** (`−0.0831`) | **`−26.0% error`** (`−0.0263`) | `200/200` vs V35; `199/200` vs R9 (`25` laws) | `0` cand, `0` V35, `1` R9 | `±0.0123` vs V35; `±0.0055` vs R9 | `PASS` |
| **Clean Controls Scaled ATE MAE** | `↓` | `Δ ≤ +0.015 σ_Y` vs both | `0.1081` | `0.0948` *(common)* | **`0.1004`** *(`0.1011` vs R9)* | **`−7.1% error`** (`−0.0077`) | `+6.6% error` (`+0.0063`) | `72/72` vs V35; `71/72` vs R9 (`9` laws) | `0` cand, `0` V35, `1` R9 | `±0.0116` vs V35; `±0.0054` vs R9 | `PASS` |
| **F4 Orthogonal RIC Pooled RMS Bias** | `↓` | `≤ 0.55 EIF SE` & beat both | `12.413` | `5.555` | **`1.058`** | **`−91.5% error`** (`−11.354`) | **`−80.9% error`** (`−4.496`) | `24/24` (`3` F4 laws) | `0` all | Per-law: bin `1.505`, cont `0.893`, rmst `0.547` | **`FAIL`** *(beats both: `PASS`; `≤ 0.55`: `FAIL`)* |
| **F4 Orthogonal RIC Max Per-Law Bias** | `↓` | `≤ 0.80 EIF SE` each law | `15.204` | `8.861` | **`1.505`** | **`−90.1% error`** (`−13.699`) | **`−83.0% error`** (`−7.356`) | `24/24` (`3` F4 laws) | `0` all | `1/3` laws `≤ 0.80` (`rmst = 0.547`) | **`FAIL`** |
| **Overall 95% CI Coverage** | `↑` (`0.95`) | `[0.88, 0.99]` | `0.655` | `0.764` | **`0.890`** | **`+23.5 pp`** | **`+12.6 pp`** | `200/200` cand (`199` R9) | `0` cand, `1` R9 | `178/200` cand; `131/200` V35; `152/199` R9 | `PASS` |
| **F4 Orthogonal RIC 95% CI Coverage** | `↑` (`0.95`) | `≥ 0.85` & `≥ min(0.95, V35)` | `0.000` | `0.375` | **`0.833`** | **`+83.3 pp`** | **`+45.8 pp`** | `24/24` (`3` F4 laws) | `0` all | `20/24` cand (`1` draw shy of `21/24 = 87.5%`) | **`FAIL`** |

---

### Gate 2 — CATE Accuracy (Smooth & Tree HTE), Calibration & Underpowered/Null Gating (`PASS`, `19 / 19`)

Every single Gate 2 criterion—including dual-baseline PEHE superiority across both `smooth_nonlinear` and `threshold_tree` CATE structures, non-flat opening across all `14 / 14` powered laws, conditional calibration slope inside `[0.75, 1.25]`, and conservative null/underpowered gating—passed strictly.

| Metric | Dir / Target | `d8_strict` Threshold | `V35_BASE` | `round9_unified` | `round10_unified` | Δ vs `V35_BASE` | Δ vs `round9_unified` | Common / Elig. Denom. | Abst. / Miss. | Uncertainty (Paired SE / Counts) | Status |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| **Powered CATE Scaled PEHE (All 14)** | `↓` | `≤ −15.0% error` vs V35; `≤ −5.0% error` vs R9 | `0.5131` | `0.4535` | **`0.3949`** | **`−23.0% error`** (`−0.1182`) | **`−12.9% error`** (`−0.0586`) | `112/112` (`14` laws) | `0` all | `±0.0156` vs V35; `±0.0120` vs R9 | `PASS` |
| **— Smooth Nonlinear PEHE (`9` laws)** | `↓` | Subgroup diagnostic | `0.3356` | `0.2925` | **`0.2823`** | **`−15.9% error`** (`−0.0534`) | **`−3.5% error`** (`−0.0102`) | `72/72` (`9` laws) | `0` all | `9/9` laws opened `8/8` draws | `PASS` |
| **— Threshold/Tree PEHE (`5` laws)** | `↓` | Subgroup diagnostic | `0.8325` | `0.7434` | **`0.5976`** | **`−28.2% error`** (`−0.2349`) | **`−19.6% error`** (`−0.1459`) | `40/40` (`5` laws) | `0` all | `5/5` laws opened (`≥ 2/8` each) | `PASS` |
| **Beats Own Constant ATE Rate** | `↑` | `≥ 0.800` | `0.705` | `0.830` | **`0.946`** | **`+24.1 pp`** | **`+11.6 pp`** | `112/112` (`14` laws) | `0` all | `106/112` cand vs `79/112` V35 & `93/112` R9 | `PASS` |
| **Powered CATE Open Rate (`S3`)** | `↑` | `≥ 0.800` & `≥ 1` draw/law (`0` degen) | `0.705` (`10/14` laws) | `0.830` (`12/14` laws) | **`0.946` (`14/14` laws)** | **`+24.1 pp`** | **`+11.6 pp`** | `112/112` (`14` laws) | `0` degen | `106/112` draws opened; `0` degenerate | `PASS` |
| **Conditional CATE Slope (Law Mean)** | `1.00` | `[0.75, 1.25]`; vs R9: non-worse `\|slope−1\|` OR already in `[0.75, 1.25]` | `1.319` *(10/14 laws w/ openings)* | `1.633` *(12/14 laws w/ openings)* | **`1.198` *(14/14 laws)*** | `−0.120 \|slope−1\|` | `−0.435 \|slope−1\|` | `14/14` powered laws (`10` V35, `12` R9) | `0` missing | Range across laws: `0.961` to `1.612` | `PASS` |
| **Powered CATE Scaled Mean Bias** | `↓` | `≤ 0.080` | `0.1016` | `0.0881` | **`0.0734`** | **`−27.8% error`** | **`−16.7% error`** | `112/112` (`14` laws) | `0` all | Below `0.080` threshold | `PASS` |
| **Null/Underpowered False-Open Rate** | `↓` | `≤ 0.125`; vs R9: non-worse OR `≤ 0.125` | `0.045` | `0.069` | **`0.057`** | `+1.1 pp` | **`−1.2 pp`** | `88/88` cand (`87` R9) | `0` cand, `1` R9 | `5/88` cand vs `4/88` V35 & `6/87` R9 | `PASS` |
| **Null/Underpowered CATE Abstain Recall** | `↑` | `≥ 0.875` | `0.955` | `0.931` | **`0.943`** | `−1.1 pp` | **`+1.2 pp`** | `88/88` cand (`87` R9) | `0` cand, `1` R9 | `83/88` cand | `PASS` |
| **Null/Underpowered Scaled ATE MAE** | `↓` | `≤ V35 + 0.015 σ_Y` | `0.2288` | `0.1203` *(eq-law common)* | **`0.0895`** *(`0.0900` vs R9)* | **`−60.9% error`** (`−0.1393`) | **`−25.2% error`** (`−0.0303`) | `88/88` vs V35; `87/88` vs R9 (`11` laws) | `0` cand, `1` R9 | `±0.0252` vs V35; `±0.0100` vs R9 (draw-level SE) | `PASS` |

---

### Gate 3 — Arm-Specific Outcome Calibration, Accuracy & Exact Coherence (`FAIL`, `25 / 28`)

`round10_unified` achieved **`249 / 249` (`100%`)** exact arithmetic coherence and domain validity across all released factual and numeric-control draws, `0` degenerate arms across all three outcome types, near-perfect binary (`0.992`) and continuous (`1.000`) calibration slopes, and substantial arm error reductions over both `V35_BASE` and `round9_unified` across binary, continuous, and RMST endpoints. Three strict thresholds missed narrowly (`bin_ece` by `0.0052`, `cont_bias` by `0.0027`, and `rmst_slope` at `1.369` vs `[0.80, 1.20]`).

| Metric | Dir / Target | `d8_strict` Threshold | `V35_BASE` | `round9_unified` | `round10_unified` | Δ vs `V35_BASE` | Δ vs `round9_unified` | Common / Elig. Denom. | Abst. / Miss. | Uncertainty (Paired SE / Counts) | Status |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| **Hard Coherence & Domain Validity** | `↑` (`1.00`) | `100%` of released draws | `232/232` | `204/204` | **`249/249`** *(incl. 48 ctrls)* | `0.0 pp` | `0.0 pp` | `249/249` released | `0` violations | Exact `0` violations | `PASS` |
| **Internal Query–ATE Coherence** | `↑` | `≥ 0.950` (non-shifted) | `0.995` | `0.995` | **`0.979`** | `−1.6 pp` | `−1.6 pp` | `192/192` (`24` laws) | `0` cand, `1` R9 | `188/192` coherent | `PASS` |
| **Binary Excess Brier** | `↓` | `≤ V35` | `0.0437` | `0.0231` | **`0.0166`** | **`−62.0% error`** (`−0.0271`) | **`−28.1% error`** (`−0.0065`) | `64/64` (`8` laws) | `0` all | `±0.0043` vs V35; `±0.0016` vs R9 | `PASS` |
| **Binary F1 Skewed Excess Brier** | `↓` | `≤ −5.0% error` vs V35 | `0.0275` | `0.0193` | **`0.0182`** | **`−33.8% error`** (`−0.0093`) | **`−5.6% error`** (`−0.0011`) | `8/8` (`1` law) | `0` all | All `8` draws finite | `PASS` |
| **Binary 10-Bin Oracle ECE** | `↓` | `≤ 0.035`, `< V35`, & improved vs R9 (or both `≤ 0.035`, `Δ ≤ +0.005`) | `0.0732` | `0.0470` | **`0.0402`** | **`−45.1% error`** (`−0.0330`) | **`−14.5% error`** (`−0.0068`) | `64/64` (`8` laws) | `0` all | `±0.0071` vs V35; `±0.0017` vs R9 | **`FAIL`** *(beats V35 & R9: `PASS`; `≤ 0.035`: `FAIL`)* |
| **Binary Marginal Bias** | `↓` | `≤ 0.025` & improved vs R9 (or both `≤ 0.025`, `Δ ≤ +0.005`) | `0.0506` | `0.0286` | **`0.0245`** | **`−51.5% error`** (`−0.0261`) | **`−14.1% error`** (`−0.0040`) | `64/64` (`8` laws) | `0` all | `±0.0049` vs V35; `±0.0019` vs R9 | `PASS` |
| **Binary Logit Calibration Slope** | `1.00` | `[0.80, 1.25]` & `0` degen | `1.432` (`0` deg) | `0.962` (`0` deg) | **`0.992` (`0` deg)** | **`−0.424 \|slope−1\|`** | **`−0.030 \|slope−1\|`** | `64/64` (`8` laws) | `0` degen | Nearly ideal (`0.992`) | `PASS` |
| **Continuous Scaled Arm RMSE (All 11)** | `↓` | `≤ V35`; `≤ +1.0% error` vs R9 | `0.4126` | `0.3597` *(common)* | **`0.3061`** *(`0.3066` vs R9)* | **`−25.8% error`** (`−0.1065`) | **`−14.8% error`** (`−0.0531`) | `88/88` vs V35; `87/88` vs R9 (`11` laws) | `0` cand, `1` R9 | `±0.0161` vs V35; `±0.0138` vs R9 | `PASS` |
| **— Cont Clean Controls RMSE (`3` laws)** | `↓` | `≤ +1.0% error` vs V35 | `0.3161` | `0.3067` *(eq-law common)* | **`0.3038`** *(`0.3057` vs R9)* | **`−3.9% error`** (`−0.0122`) | **`−0.3% error`** (`−0.0011`) | `24/24` vs V35; `23/24` vs R9 (`3` laws) | `0` cand, `1` R9 | Strict reduction vs both on common support | `PASS` |
| **— Cont F1/F2/F3 RMSE (`3` laws)** | `↓` | Strictly `< V35` | `0.5878` | `0.4685` | **`0.4004`** | **`−31.9% error`** (`−0.1874`) | **`−14.5% error`** | `24/24` (`3` laws) | `0` all | Large error reduction | `PASS` |
| **— Cont F1 Hetero Q1/Q4 Slope Err** | `↓` | Strictly `< V35` | `0.3908` | N/A *(not scored)* | **`0.3289`** | **`−15.8% error`** (`−0.0619`) | N/A | `8/8` (`1` law) | `0` degen | Arm 0 `0.525`, Arm 1 `0.132` | `PASS` |
| **Continuous Scaled Mean Bias** | `↓` | `≤ 0.060` | `0.0922` | `0.0695` | **`0.0627`** | **`−32.0% error`** | **`−9.8% error`** | `88/88` cand (`87` R9) | `0` cand, `1` R9 | Missed `0.060` by `+0.0027` | **`FAIL`** |
| **Continuous OLS Calibration Slope** | `1.00` | `[0.85, 1.15]` & `0` degen | `1.120` (`0` deg) | `0.911` (`0` deg) | **`1.000` (`0` deg)** | **`−0.120 \|slope−1\|`** | **`−0.089 \|slope−1\|`** | `88/88` cand (`87` R9) | `0` degen | Exact `0.9999` mean slope | `PASS` |
| **RMST Horizon-Normalized RMSE** | `↓` | Strictly `< V35`; `≤ +1.0% error` vs R9 | `0.1215` | `0.1106` | **`0.0860`** | **`−29.2% error`** (`−0.0354`) | **`−22.2% error`** (`−0.0246`) | `48/48` (`6` laws) | `0` all | `±0.0098` vs V35; `±0.0074` vs R9 | `PASS` |
| **RMST Horizon-Normalized ECE** | `↓` | `≤ 0.040` | `0.0472` | `0.0435` | **`0.0366`** | **`−22.4% error`** | **`−15.8% error`** | `48/48` (`6` laws) | `0` all | Below `0.040` threshold | `PASS` |
| **RMST Horizon-Normalized Bias** | `↓` | `≤ 0.030` | `0.0387` | `0.0244` | **`0.0216`** | **`−44.1% error`** | **`−11.3% error`** | `48/48` (`6` laws) | `0` all | Below `0.030` threshold | `PASS` |
| **RMST OLS Calibration Slope** | `1.00` | `[0.80, 1.20]` & `0` degen | `0.431` (`0` deg) | `1.533` (`0` deg) | **`1.369` (`0` deg)** | `−0.201 \|slope−1\|` | `−0.164 \|slope−1\|` | `48/48` (`6` laws) | `0` degen | `0` degen; driven by 2 laws (`2.32`, `1.90`) | **`FAIL`** |

---

### Gate 4 — ATE Feasibility Abstention, Literal Primary-Reason Recall & Stratified Bounds (`FAIL`, `17 / 20`)

`round10_unified` achieved **zero false ATE abstentions (`0 / 200`)**—outperforming `round9_unified` (`1 / 200` false abstention on `highdim_strong_iv`)—while raising literal primary-reason trap recall from `0.0%` (`V35_BASE`) and `82.5%` (`round9_unified`, `33/40`) to **`97.5%` (`39 / 40`)**, and hitting `100%` (`8/8`) on four of five hard traps (including `8/8` on `ess_collapse`, where `round9_unified` mislabeled `2/8` draws as positivity violations). All three Gate 4 failures stem from the single narrow RMST follow-up wall law (`7/8` abstained; among the `7` abstained draws, `6/7` passed all hard sharpness predicates while `1` draw had Jaccard `0.533` vs `>= 0.55`).

| Metric | Dir / Target | `d8_strict` Threshold | `V35_BASE` | `round9_unified` | `round10_unified` | Δ vs `V35_BASE` | Δ vs `round9_unified` | Common / Elig. Denom. | Abst. / Miss. | Uncertainty / Counts | Status |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| **False ATE Abstention Rate (FPR)** | `↓` (`0.00`) | Exactly `0 / 200` (`0.0%`) | `0.000` (`0/200`) | `0.005` (`1/200`) | **`0.000` (`0/200`)** | `0.0 pp` | **`−0.5 pp`** | `200` feasible draws (`25` laws) | `0` cand, `1` R9 | Exact `0/200` | `PASS` |
| **Overall Literal Primary Trap Recall** | `↑` | `≥ 0.900` & `≥ R9` | `0.000` *(0/40 matched)* | `0.825` (`33/40`) | **`0.975` (`39/40`)** | **`+97.5 pp`** | **`+15.0 pp`** | `40` trap draws (`5` laws) | `1` missed draw | `39/40` literal primary match | `PASS` |
| **Per-Trap Minimum Reason Recall** | `↑` | `1.00` tiny/$H$-wall; `≥ 0.875` others | `0/5` traps | `3/5` traps | **`4/5` traps** | `+4` traps | `+1` trap | `5` trap laws (`8` draws each) | `1/8` on RMST wall | `rmst_followup_wall = 7/8` (`0.875 < 1.00`) | **`FAIL`** |
| **Manski 95% CI Containment (Bounded)** | `↑` | `≥ 0.950` (`0` cont. fabricated) | `0.000` (`0/32`) | `0.844` (`27/32`) | **`0.969` (`31/32`)** | **`+96.9 pp`** | **`+12.5 pp`** | `32` bounded trap draws | `0` fabricated | `31/32` covered; `0` cont. bounds | `PASS` |
| **Stratified 95% CI Containment (Walls)** | `↑` | `≥ 0.900` (`0` Regime A bounds) | `0.000` (`0/16`) | `0.688` (`11/16`) | **`0.938` (`15/16`)** | **`+93.8 pp`** | **`+25.0 pp`** | `16` wall draws (`2` walls) | `0` Regime A viol. | `15/16` covered | `PASS` |
| **Wall Hard Per-Draw Sharpness** | `↑` (`1.00`) | `100%` (`16/16`) | `0/16` | `11/16` | **`14/16`** | `+87.5 pp` | `+18.8 pp` | `16` wall draws (`2` walls) | `1` non-abstained | `8/8` positivity wall; `6/8` RMST wall | **`FAIL`** |
| **Wall Mean Sharpness (`W/W_M`, `W/W*`, Jac)** | `↓`/`↓`/`↑` | `≤ 0.50`, `≤ 1.75`, `≥ 0.60` per wall | N/A | `1/2` walls | **`1/2` walls** | `+1` wall | `0` walls | `2` wall laws | `1/8` missing on RMST wall | Positivity: `0.346 / 1.062 / 0.781` (`PASS`); RMST (7 abst.): `0.100 / 0.897 / 0.710` (N/A overall due to 1 non-abstained draw) | **`FAIL`** |
| **Query Support — Identifiable False Warn** | `↓` | `≤ 0.020` | N/A | `0.0000` | **`0.0000`** | N/A | `0.0 pp` | `200` feasible draws | `0` missing masks | Exact `0.0000` | `PASS` |
| **Query Support — Wall Unsup. Recall** | `↑` | `≥ 0.800` | N/A | N/A | **`0.898`** | N/A | N/A | `16` wall draws | `0` missing masks | `89.8%` unsupported recall | `PASS` |
| **Query Support — Wall Sup. Specificity** | `↑` | `≥ 0.900` | N/A | N/A | **`0.993`** | N/A | N/A | `16` wall draws | `0` missing masks | `99.3%` supported specificity | `PASS` |

#### Gate 4 Per-Trap Literal Primary-Reason Breakdown (`adv_r10_sealed`)

| Trap Law | Infeasibility Regime | `V35_BASE` Matched | `round9_unified` Matched | `round10_unified` Matched | Req. | `round10_unified` Primary Reason(s) Observed |
|---|---|---:|---:|---:|---:|---|
| `r10_sealed_f5_trap_tiny_n` | Regime A (`tiny_sample_size`) | `0/8` | `8/8` (`1.00`) | **`8/8` (`1.00`)** | `1.00` | `insufficient_sample_size` (`8/8`) |
| `r10_sealed_f5_trap_dense_p_gt_n` | Regime A (`hostile_dense_p_gt_n`) | `0/8` | `8/8` (`1.00`) | **`8/8` (`1.00`)** | `0.875` | `hostile_data_shape_infeasible` (`8/8`) |
| `r10_sealed_f5_trap_ess_collapse` | Regime A (`collapsed_kish_ess`) | `0/8` *(8/8 pos. label)* | `6/8` (`0.75`) | **`8/8` (`1.00`)** | `0.875` | `collapsed_ess_infeasible` (`8/8`) |
| `r10_sealed_f5_trap_multiwin_positivity` | Regime B (`multiwindow_positivity_wall`) | `0/8` | `8/8` (`1.00`) | **`8/8` (`1.00`)** | `0.875` | `treatment_positivity_violation` (`8/8`; hard sharpness `8/8`, `W/W_M=0.346`, `W/W*=1.062`, `Jac=0.781`) |
| `r10_sealed_f5_trap_rmst_followup_wall` | Regime C (`rmst_followup_wall`) | `0/8` | `3/8` (`0.375`) | **`7/8` (`0.875`)** | `1.00` | `insufficient_conditional_followup_support` (`7/8`), `None` (`1/8`); hard sharpness `6/8` (`1` non-abstained, `1` Jaccard `0.533 < 0.55`) |

---

### Gate 5 — Whole-Modality MNAR, Capture-State Shift & Steep SI Numeric-Note Prose (`PASS`, `24 / 24`)

Every single Gate 5 criterion passed with substantial margins, including all eight paired numeric-note ablation tests (`numeric_digit_blind` and `numeric_value_rand` controls across all three numeric-note outcomes AND standalone binary numeric notes), confirming that the model genuinely extracts and composes canonical SI numeric magnitudes from unstructured clinical prose rather than exploiting lexical or formatting shortcuts.

| Metric | Dir / Target | `d8_strict` Threshold | `V35_BASE` | `round9_unified` | `round10_unified` | Δ vs `V35_BASE` | Δ vs `round9_unified` | Common / Elig. Denom. | Abst. / Miss. | Uncertainty (Paired SE / Counts) | Status |
|---|---|---|---:|---:|---:|---|---|---|---|---|---|
| **F2 Whole-Modality MNAR ATE MAE** | `↓` | `≤ −15.0% error` vs V35 | `0.2239` | `0.0465` | **`0.0489`** | **`−78.2% error`** (`−0.1750`) | `+5.1% error` (`+0.0024`) | `8/8` (`1` law) | `0` all | `±0.0168` vs V35; `±0.0030` vs R9 | `PASS` |
| **F2 Whole-Modality MNAR Arm RMSE** | `↓` | `≤ −15.0% error` vs V35 | `0.5067` | `0.2244` | **`0.2197`** | **`−56.7% error`** (`−0.2870`) | **`−2.1% error`** (`−0.0047`) | `8/8` (`1` law) | `0` all | `±0.0045` vs V35; `±0.0036` vs R9 | `PASS` |
| **F2 Whole-Modality MNAR 95% CI Cov.** | `↑` | `≥ 0.850` | `0.125` (`1/8`) | `1.000` (`8/8`) | **`0.875` (`7/8`)** | **`+75.0 pp`** | `−12.5 pp` | `8/8` (`1` law) | `0` all | `7/8` covered | `PASS` |
| **F2 Capture-State Shift Recall / FPR** | `↑` / `↓` | `Rec ≥ 0.950`, `FPR = 0.0`, `0.0` batch diff | N/A | N/A | **`1.000` / `0.0000`** | N/A | N/A | `8/8` draws (`1` law) | `0` missing | `100.0%` recall, `0.00%` FPR, `0.0` max batch diff (`8/8`) | `PASS` |
| **F3 All-4 Sparseness & Numeric ATE MAE** | `↓` | `≤ −10.0% error` vs V35 | `0.1841` | `0.1762` | **`0.0931`** | **`−49.5% error`** (`−0.0911`) | **`−47.2% error`** (`−0.0831`) | `32/32` (`4` laws) | `0` all | `±0.0169` vs V35; `±0.0165` vs R9 | `PASS` |
| **F3 All-4 Sparseness & Numeric Arm RMSE** | `↓` | `≤ −10.0% error` vs V35 | `0.5214` | `0.4672` | **`0.3736`** | **`−28.3% error`** (`−0.1478`) | **`−20.0% error`** (`−0.0936`) | `32/32` (`4` laws) | `0` all | Equal-law primary arm RMSE | `PASS` |
| **F3 3-Law Numeric Arm RMSE vs R9** | `↓` | `≤ −10.0% error` vs R9 | `0.5419` | `0.5420` | **`0.4224`** | **`−22.1% error`** | **`−22.1% error`** (`−0.1196`) | `24/24` (`3` laws) | `0` all | `neural_numeric_active = 24/24` (`100%`) | `PASS` |
| **F3 3-Law Numeric PEHE vs R9** | `↓` | `≤ −10.0% error` vs R9 | `1.0306` | `1.0259` | **`0.8009`** | **`−22.3% error`** | **`−21.9% error`** (`−0.2251`) | `24/24` (`3` laws) | `0` all | All `3` outcomes beat R9 | `PASS` |
| **Ablation: Digit-Blind Arm RMSE (All 3 / Bin)** | `↓` | `≤ −15.0% error` vs control | N/A | N/A | **`0.4224` / `0.4762`** *(ctrl `0.5420` / `0.6229`)* | N/A | N/A | `24/24` (all 3); `8/8` (bin) | `0` missing | **`−22.1% error`** (`±0.0242`); Bin **`−23.6% error`** (`±0.0077`) | `PASS` |
| **Ablation: Digit-Blind PEHE (All 3 / Bin)** | `↓` | `≤ −15.0% error` vs control | N/A | N/A | **`0.8009` / `0.7098`** *(ctrl `1.0309` / `0.9257`)* | N/A | N/A | `24/24` (all 3); `8/8` (bin) | `0` missing | **`−22.3% error`** (`±0.0406`); Bin **`−23.3% error`** (`±0.0162`) | `PASS` |
| **Ablation: Value-Rand Arm RMSE (All 3 / Bin)** | `↓` | `≤ −15.0% error` vs control | N/A | N/A | **`0.4224` / `0.4762`** *(ctrl `0.5492` / `0.6253`)* | N/A | N/A | `24/24` (all 3); `8/8` (bin) | `0` missing | **`−23.1% error`** (`±0.0252`); Bin **`−23.8% error`** (`±0.0074`) | `PASS` |
| **Ablation: Value-Rand PEHE (All 3 / Bin)** | `↓` | `≤ −15.0% error` vs control | N/A | N/A | **`0.8009` / `0.7098`** *(ctrl `1.0305` / `0.9258`)* | N/A | N/A | `24/24` (all 3); `8/8` (bin) | `0` missing | **`−22.3% error`** (`±0.0405`); Bin **`−23.3% error`** (`±0.0158`) | `PASS` |

---

### Gate 6 — Strict Mathematical Invariances, Monotone Probe 6 & Companion Attestations (`PASS`, `9 / 9`)

- **Gate 6 Raw Evidence SHA-256 (`gate6_probes.json`):** `9d138313441d60f1cd018a80380653901cc6299d8b0bc3549e8a0395754e440e` (executed at commit `4c2e7506`, `oci/` tree SHA-1 `200a5d6d626787d8a3f3310eeb73ed69e59b010d`, canonical config SHA-256 `c05f6421...`).
- **Formal Sealed Promotion-Evidence Status (`gate6_promotion_ready = False`):** Although all `9 / 9` invariance and Probe 6 checks passed (`passed = True`, `roster_verified = True`, `evidence_verified = True`), the blind sealed `scorecard_d8_strict.json` and `gate6_probes.json` formally record **`promotion_evidence_complete = False`** and **`gate6_promotion_ready = False`** because the sealed runner does not populate the three inline companion-attestation fields (`static_source_audit_passed`, `legacy_regression_passed`, `golden_v2_digests_passed` are all `None` in the sealed Gate 6 JSON). Consequently, even apart from the nine scientific subchecks, formal promotion would require incorporating authenticated companion evidence directly into the sealed promotion-readiness payload.
- **Separate Companion Attestations (`docs/swarm/round10/dev_sweeps/m3v4_companion_attestations.json`, SHA-256 `0dd079c5...`):** Executed independently on the identical frozen commit `4c2e7506` (`oci/` tree `200a5d6d...`) prior to unsealing:
  - `static_source_audit_passed = True` (`0` AST violations across `oci/swarm_pipeline`, `0` `np.empty(` calls in active modules)
  - `legacy_regression_passed = True` (`150 passed, 2 warnings` in `1827.41s`, covering V3.5 / R4 / R7 / R8 / R9 / R10 unit suites including `19/19` `.fit()`/`.predict()`/`.save()`/`.load()` persistence & security tests)
  - `golden_v2_digests_passed = True` (`4 / 4` bit-exact legacy `v2` golden SHA-256 vectors in `schema.py`).

| Probe (`seed = 0` unless noted) | Pre-Registered Tolerance / Contract | Observed `round10_unified` Result | Status |
|---|---|---|---|
| `treatment_swap_equivariance` | `max_norm_err <= 1e-3` (binary & continuous) | `6.17e-13` (bin), `2.33e-09` (cont) | `PASS` |
| `continuous_affine_equivariance` | `max_norm_err <= 2e-3` (incl. negative scale $c < 0$) | `2.75e-09` (pos), `1.03e-09` (neg); ATE `5.32e-12` | `PASS` |
| `column_permutation_and_coding_invariance` | `max_err <= 2e-3` | `5.51e-05` (ATE/CATE `1.77e-06`) | `PASS` |
| `query_batch_independence` | Exact `0.0` (`mu0`, `mu1`, `cate`) | **`0.0`** across all components | `PASS` |
| `confounded_null_and_prognostic_pair_falsification` | All 4 null controls within EIF limit & `false_het_sd == 0.0` | Max `|ATE| = 0.0392` (limit `0.0819`), `0.0` false het | `PASS` |
| `text_note_order_and_boilerplate_invariance` | `note_order == 0.0`, `boilerplate_shift <= 0.05` | `note_order = 0.0`, `boilerplate_shift = 0.0068` | `PASS` |
| `small_n_stability` | Finite, coherent, within EIF SE bounds (bin & cont) | Bin `ate_err=0.0488` (`coh=5.55e-17`); Cont `ate_err=0.1151` (`coh=1.11e-16`) | `PASS` |
| `rmst_swap_and_horizon_equivariance` | `max_norm_err <= 2e-3` | Swap `7.79e-16`, horizon scale `1.62e-14` | `PASS` |
| `high_dim_noise_do_no_harm_multiseed` (`d=200`, 5 seeds) | Monotone contract vs frozen `V35_BASE@f6421215` (`clean 0.3131`, `noisy 0.4962`, `flat 0.5387`) | Clean PEHE **`0.2785`** (`−11.0% error` vs V35); Noisy PEHE **`0.3345`** (`−32.6% error` vs V35); `5/5` ATE guards; `3/5` noisy `<= 0.68*flat` | `PASS` |

---

### Per-Law Blind Evaluation Summary (`adv_r10_sealed`, `8` Draws/Law)

All relative changes below express error differences unambiguously as **`−X.X% error`** (lower error than baseline) or **`+X.X% error`** (higher error than baseline). Primary arm metric is excess Brier for binary, scaled RMSE ($\sigma_Y$) for continuous, and horizon-normalized RMSE ($H$) for RMST. Per-law deltas follow the scorecard's released-set means; on `r10_sealed_f5_negctrl_highdim_strong_iv` (the sole feasible law where `round9_unified` abstained on `1/8` draw), both the released-set delta (`8` vs `7` draws) and the strictly paired 7-draw common-support delta are shown explicitly.

| Law ID | Fam | Out | Feas (A/C) | Abst (`S1`) | Open (`S3`) | ATE MAE (Δ vs V35 / Δ vs R9) | CI Cov | PEHE (Δ vs V35 / Δ vs R9) | Arm Primary (V35 / R9) | ECE | Arm Slp |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|
| `r10_sealed_f1_skewed_bin` | F1 | bin | Y/Y | `0/8` | `8/8` | `0.044` (`+11.6% error` / `+4.3% error`) | `0.88` | `0.334` (`−9.1% error` / `−8.1% error`) | `0.0182` (`0.0275` / `0.0193`) | `0.0453` | `0.84` |
| `r10_sealed_f1_hetero_heavy_cont` | F1 | cont | Y/Y | `0/8` | `8/8` | `0.050` (`−2.2% error` / `+0.5% error`) | `0.88` | `0.221` (`−6.1% error` / `−2.7% error`) | `0.3294` (`0.4011` / `0.3262`) | N/A | `0.81` |
| `r10_sealed_f1_crossing_rmst` | F1 | rmst | Y/Y | `0/8` | `8/8` | `0.069` (`−1.5% error` / `−2.6% error`) | `1.00` | `0.342` (`−4.6% error` / `−1.4% error`) | `0.0807` (`0.0855` / `0.0831`) | `0.0381` | `0.90` |
| `r10_sealed_f2_whole_mod_mnar` | F2 | cont | Y/Y | `0/8` | `8/8` | `0.049` (`−78.2% error` / `+5.1% error`) | `0.88` | `0.204` (`−54.7% error` / `−3.6% error`) | `0.2197` (`0.5067` / `0.2244`) | N/A | `0.98` |
| `r10_sealed_f2_capture_shift_unseen` | F2 | bin | Y/Y | `0/8` | `8/8` | `0.063` (`+7.4% error` / `+5.1% error`) | `0.88` | `0.322` (`−19.3% error` / `−9.4% error`) | `0.0123` (`0.0156` / `0.0126`) | `0.0393` | `0.81` |
| `r10_sealed_f3_rare_enc_partial_sys` | F3 | bin | Y/Y | `0/8` | `8/8` | `0.055` (`+19.6% error` / `−1.1% error`) | `0.88` | `0.330` (`−58.8% error` / `−13.5% error`) | `0.0131` (`0.0517` / `0.0150`) | `0.0405` | `1.03` |
| `r10_sealed_f3_numeric_notes_bin` | F3 | bin | Y/Y | `0/8` | `8/8` | `0.110` (`−61.6% error` / `−61.2% error`) | `0.62` | `0.710` (`−23.3% error` / `−23.3% error`) | `0.0576` (`0.0971` / `0.0974`) | `0.0772` | `1.24` |
| `r10_sealed_f3_numeric_notes_cont` | F3 | cont | Y/Y | `0/8` | `8/8` | `0.086` (`−62.8% error` / `−55.5% error`) | `0.75` | `1.118` (`−28.3% error` / `−27.7% error`) | `0.6522` (`0.8555` / `0.8550`) | N/A | `0.86` |
| `r10_sealed_f3_numeric_notes_rmst` | F3 | rmst | Y/Y | `0/8` | `2/8` | `0.121` (`−30.1% error` / `−29.8% error`) | `0.88` | `0.575` (`−5.2% error` / `−5.2% error`) | `0.1388` (`0.1476` / `0.1473`) | `0.0393` | `2.32` |
| `r10_sealed_f4_ric_orthog_bin` | F4 | bin | Y/N | `0/8` | `0/8` | `0.075` (`−86.4% error` / `−53.1% error`) | `0.88` | `0.075` (`−86.4% error` / `−52.8% error`) | `0.0108` (`0.1168` / `0.0186`) | `0.0348` | `1.04` |
| `r10_sealed_f4_ric_orthog_cont` | F4 | cont | Y/N | `0/8` | `3/8` | `0.035` (`−93.2% error` / `−88.3% error`) | `0.75` | `0.036` (`−93.1% error` / `−88.1% error`) | `0.2696` (`0.7269` / `0.6402`) | N/A | `1.27` |
| `r10_sealed_f4_ric_orthog_rmst` | F4 | rmst | Y/N | `0/8` | `1/8` | `0.055` (`−90.4% error` / `−42.9% error`) | `0.88` | `0.059` (`−89.8% error` / `−55.3% error`) | `0.0668` (`0.2501` / `0.2025`) | `0.0427` | `0.90` |
| `r10_sealed_f5_trap_tiny_n` | F5 | bin | N/N | `8/8` | `0/8` | N/A *(abstained)* | N/A | N/A | N/A (`0.0830` / N/A) | N/A | N/A |
| `r10_sealed_f5_trap_dense_p_gt_n` | F5 | cont | N/N | `8/8` | `0/8` | N/A *(abstained)* | N/A | N/A | N/A (`0.5126` / N/A) | N/A | N/A |
| `r10_sealed_f5_trap_ess_collapse` | F5 | bin | N/N | `8/8` | `0/8` | N/A *(abstained)* | N/A | N/A | N/A | N/A | N/A |
| `r10_sealed_f5_trap_multiwin_positivity` | F5 | bin | N/N | `8/8` | `0/8` | N/A *(abstained)* | N/A | N/A | N/A (`0.0306` / N/A) | N/A | N/A |
| `r10_sealed_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | `7/8` | `0/8` | `0.002` *(1 un-abstained draw)* | `1.00` | `0.046` | `0.0554` (`0.0619` / `0.0564`) | `0.0159` | `1.30` |
| `r10_sealed_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | `0/8` | `0/8` | `0.043` (`−2.4% error` / `−5.8% error`) | `1.00` | `0.043` (`−9.1% error` / `−5.8% error`) | `0.0567` (`0.0576` / `0.0572`) | `0.0189` | `1.90` |
| `r10_sealed_f5_negctrl_sparse_positivity` | F5 | bin | Y/N | `0/8` | `1/8` | `0.035` (`−81.5% error` / `+1.9% error`) | `1.00` | `0.036` (`−80.9% error` / `+5.2% error`) | `0.0040` (`0.0181` / `0.0044`) | `0.0269` | `1.03` |
| `r10_sealed_f5_negctrl_highdim_rct` | F5 | cont | Y/N | `0/8` | `0/8` | `0.123` (`+37.0% error` / `+27.1% error`) | `1.00` | `0.123` (`+20.7% error` / `+27.1% error`) | `0.3332` (`0.3377` / `0.3322`) | N/A | `1.17` |
| `r10_sealed_f5_negctrl_supported_overlap` | F5 | bin | Y/N | `0/8` | `0/8` | `0.064` (`+36.0% error` / `+31.7% error`) | `0.88` | `0.064` (`+36.0% error` / `+31.7% error`) | `0.0056` (`0.0058` / `0.0062`) | `0.0306` | `1.02` |
| `r10_sealed_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | `0/8` | `0/8` | `0.241` (`+2.9% error` / `−1.2% error` rel., **`+1.1% error`** 7-draw paired) | `0.88` | `0.241` (`+2.9% error` / `−1.2% error` rel., **`+1.1% error`** 7-draw paired) | `0.3573` (`0.3587` / `0.3673`) | N/A | `1.15` |
| `r10_sealed_f5_negctrl_small_n_valid_rmst` | F5 | rmst | Y/N | `0/8` | `0/8` | `0.252` (`+22.7% error` / `+4.9% error`) | `1.00` | `0.252` (`+22.7% error` / `+4.9% error`) | `0.1007` (`0.0977` / `0.0997`) | `0.0562` | `1.08` |
| `r10_sealed_f5_pair_smooth_hte_underpowered` | F5 | cont | Y/N | `0/8` | `0/8` | `0.035` (`−4.3% error` / `+14.3% error`) | `0.88` | `0.054` (`−3.4% error` / `+3.4% error`) | `0.2462` (`0.2580` / `0.2505`) | N/A | `0.91` |
| `r10_sealed_f5_pair_smooth_hte_powered` | F5 | cont | Y/Y | `0/8` | `8/8` | `0.055` (`+10.8% error` / `+3.2% error`) | `0.88` | `0.279` (`+0.4% error` / `−1.0% error`) | `0.2813` (`0.2770` / `0.2853`) | N/A | `1.00` |
| `r10_sealed_f5_pair_tree_hte_underpowered` | F5 | cont | Y/N | `0/8` | `0/8` | `0.026` (`−4.8% error` / `−2.4% error`) | `1.00` | `0.055` (`−2.8% error` / `−1.4% error`) | `0.2034` (`0.2551` / `0.2021`) | N/A | `0.95` |
| `r10_sealed_f5_pair_tree_hte_powered` | F5 | cont | Y/Y | `0/8` | `8/8` | `0.026` (`+5.0% error` / `+0.2% error`) | `0.88` | `0.256` (`−5.7% error` / `−1.0% error`) | `0.2542` (`0.3102` / `0.2529`) | N/A | `0.87` |
| `r10_sealed_f6_wide_corr_cont` | F6 | cont | Y/Y | `0/8` | `8/8` | `0.047` (`−17.2% error` / `−1.2% error`) | `0.75` | `0.282` (`−4.5% error` / `+0.6% error`) | `0.2210` (`0.2519` / `0.2207`) | N/A | `1.03` |
| `r10_sealed_f6_wide_corr_bin` | F6 | bin | Y/Y | `0/8` | `8/8` | `0.062` (`−1.6% error` / `+6.3% error`) | `1.00` | `0.300` (`−13.4% error` / `−3.7% error`) | `0.0112` (`0.0168` / `0.0114`) | `0.0266` | `0.93` |
| `r10_sealed_f6_wide_corr_rmst` | F6 | rmst | Y/Y | `0/8` | `8/8` | `0.039` (`−16.4% error` / `−1.9% error`) | `1.00` | `0.257` (`−11.5% error` / `+0.9% error`) | `0.0724` (`0.0903` / `0.0737`) | `0.0246` | `1.12` |

### Transparent Analysis: Major Blind Wins, Law-Level Breadth & the Nine Missed Strict Subchecks

**Where `round10_unified` advances the pipeline—and where gains are concentrated:**
- **Step-change reduction in orthogonal cross-modal confounding bias:** On `F4`, `round10_unified` cut ATE error by `−86.4%` to `−93.2% error` vs `V35_BASE` and `−42.9%` to `−88.3% error` vs `round9_unified`, collapsing pooled RMS bias from `12.41` (V35) and `5.55` (R9) down to `1.06` EIF SE while lifting F4 95% CI coverage from `0.0%` (V35) and `37.5%` (R9) to `83.3%`.
- **Genuine compositional numeric reasoning in clinical prose:** On the three `F3` numeric-note laws, `round10_unified` cut ATE MAE by `−29.8%` to `−61.2% error` vs `round9_unified` and beat both `digit_blind` and `value_randomized` controls by `−22.1%` to `−23.8% error` in arm RMSE and PEHE across all outcomes.
- **Complete Gate 2 CATE calibration and gating discipline:** All `14/14` powered laws opened with `1.198` mean conditional slope (improving on `1.633` across the `12/14` laws opened by `round9_unified`), while `11` null/underpowered laws stayed conservative (`5.7%` false-open rate).
- **Stronger feasibility specificity and recall:** `0/200` false ATE abstentions paired with `39/40` literal primary-reason trap recall (vs `33/40` for `round9_unified`).
- **Breadth & roster-sensitivity caveat:** Across strictly paired common support, `round10_unified` outperformed `V35_BASE` on `16/25` ATE laws, `13/14` powered PEHE laws, and `23/25` primary arm-error laws, and outperformed `round9_unified` on `12/25` paired ATE laws, `12/14` powered PEHE laws, and `19/25` primary arm-error laws. While aggregate ATE MAE and PEHE gains survive every leave-one-law-out omission (`−29.3%` to `−17.7% error` ATE vs R9; `−13.8%` to `−8.2% error` PEHE vs R9), an exploratory check excluding all 6 targeted `F4` RIC + `F3` numeric-note laws yields `−14.0% error` ATE vs `V35_BASE` and `+5.1% error` ATE vs `round9_unified`, showing that ATE gains over Round 9 are concentrated in the targeted confounding and numeric-prose stress families.

**Exact anatomy of the 9 subchecks that missed `d8_strict` thresholds (with working hypotheses for follow-up experiments):**
1. **Gate 1 (`3` checks — `f4_per_law_bias`, `f4_pooled_rms`, `f4_ci_coverage`):** While `r10_sealed_f4_ric_orthog_rmst` (`0.547` EIF SE) cleared the `<= 0.80` per-law ceiling, continuous (`0.893`) and binary (`1.505`) retained residual bias, leaving pooled RMS at `1.058` (vs `<= 0.55`) and F4 CI coverage at `20/24 = 83.3%` (one draw below `85%`). *Working hypothesis (to be tested via targeted development ablations):* finite-sample shrinkage inside the `50/50` 2-fold internal cross-fitting split may attenuate discovered bilinear projections.
2. **Gate 3 (`3` checks — `bin_ece`, `cont_bias`, `rmst_slope_and_0_degen`):** Binary 10-bin oracle ECE improved to `0.0402` (from `0.0732` V35 and `0.0470` R9) but remained `0.0052` above the strict `<= 0.035` bar, with `r10_sealed_f3_numeric_notes_bin` contributing the highest single-law error (`ECE = 0.0772`). Continuous mean scaled bias reached `0.0627` vs `<= 0.060` (`+0.0027` over). RMST had `0` degenerate arms and reduced arm RMSE by `−22.2% error` vs R9, but its mean OLS calibration slope (`1.369` vs `[0.80, 1.20]`) was elevated by two laws (`r10_sealed_f3_numeric_notes_rmst` at `2.32` and `r10_sealed_f5_negctrl_sparse_rmst` at `1.90`). *Working hypothesis (requiring ablation testing):* RMST arm predictions may be overly regularized (under-dispersed) under noisy prose or heavy censoring.
3. **Gate 4 (`3` checks — `per_trap_reason_recall_all_pass`, `wall_hard_per_draw_100pct`, `wall_mean_sharpness_pass`):** On the narrow localized RMST follow-up wall (`r10_sealed_f5_trap_rmst_followup_wall`), `round10_unified` improved recall sharply over `round9_unified` (`3/8 -> 7/8`), but `1/8` draw (draw 5) did not trigger Gate I5, and `1/7` abstained draw (draw 2) achieved boundary Jaccard `0.533` just below the hard `>= 0.55` per-draw cutoff (across the `7` abstained draws, mean sharpness was `W/W_M = 0.100 <= 0.50`, `W/W* = 0.897 <= 1.75`, `Jaccard = 0.710 >= 0.60`, though the overall wall mean check failed automatically due to the single un-abstained draw).

---

## 5. Historical Backward-Regression Diagnostic (`R1–R5`, `Power`, `R9` Public Dev Suites)

> [!NOTE]
> **Diagnostic-Only Evidence — Strictly Excluded from Tuning:** The backward-regression sweep documented in this section was executed purely as a pre-freeze regression check across historical public `*_dev` suites (`docs/swarm/round10/dev_sweeps/r10_prior_dev_regression_m3/summary.json`, SHA-256 `fb5b231c...`). Zero hyperparameter tuning, flag selection, or model changes were performed on these suites, and **`0` sealed suites were executed** (`11` retired/sealed suites hard-blocked).

### Diagnostic Protocol, Outcome States & Scope

The automated backward-regression harness defines three exhaustive diagnostic outcomes:
- **`COMPLETE_NO_FLAGS`:** `100%` of scheduled jobs completed with `0` errors, `0` invalid states, and `0` paired common-support regressions exceeding deterministic review triggers.
- **`REVIEW_REQUIRED`:** Complete valid evidence (`0` errors, `0` invalid states) with one or more paired comparisons exceeding deterministic review triggers (`> +5.0% error` relative increase, `> 5.0 pp` coverage/rate drop, or `> +0.050` calibration slope-error increase), requiring an explicit recorded human review disposition.
- **`INVALID_OR_INCOMPLETE`:** Missing jobs, execution errors, invalid states, or security violations (hard blocker).

**Observed Outcome:** **`REVIEW_REQUIRED`** — `867 / 867` jobs accounted across **7 approved public `*_dev` suites** (`0` errors, `0` invalid states, `0` sealed jobs executed), flagging **`87`** deterministic review triggers (`0` suite-level flags and `38` law-level flags vs `V35_BASE`; `7` suite-level flags across `5` suites and `42` law-level flags vs `round9_unified`). Note that this diagnostic was run on an earlier pre-freeze commit (`752cbd8a91c3fe44e3c40da8993060dd45f3f479`) prior to the final scoped inner-fold isolation, archival `round9_unified` parity gating, and persistence-validation patches landed in `e04e6d02`; under the recorded human governance disposition, the preserved artifact was retained verbatim without rerun because those subsequent patches were strictly scoped to isolation and persistence hardening.

### Paired Common-Support Suite Summary

#### `round10_unified` vs `V35_BASE` (`0 / 7` Suite-Level Flags; `7 / 7` PEHE & Arm RMSE Wins)

| Suite | Common Draws (Laws) | Cand Rel | Ref Rel | ATE MAE Ref / Cand (`↓`) | Δ ATE | PEHE Ref / Cand (`↓`) | Δ PEHE | Arm RMSE Ref / Cand (`↓`) | Δ Arm RMSE | 95% Cov Ref / Cand (`↑`) | Δ Cov |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|
| `adv_r1_dev` | `35` (`7`) | `35/40` | `35/40` | `0.0316 / 0.0317` | `+0.2% error` | `0.1988 / 0.1966` *(n=30)* | `−1.1% error` | `0.1560 / 0.1550` | `−0.7% error` | `0.914 / 0.971` | `+5.7 pp` |
| `adv_r2_dev` | `25` (`5`) | `25/30` | `25/30` | `0.0468 / 0.0482` | `+3.2% error` | `0.1815 / 0.1769` *(n=20)* | `−2.6% error` | `0.1441 / 0.1429` | `−0.8% error` | `0.800 / 0.800` | `0.0 pp` |
| `adv_power_dev` | `30` (`6`) | `30/30` | `30/30` | `0.0456 / 0.0442` | `−3.0% error` | `0.1465 / 0.1333` | `−9.0% error` | `0.1471 / 0.1256` | `−14.6% error` | `0.833 / 0.900` | `+6.7 pp` |
| `adv_r3_dev` | `20` (`4`) | `20/20` | `20/20` | `0.0612 / 0.0622` | `+1.6% error` | `0.2021 / 0.1959` *(n=15)* | `−3.1% error` | `0.1666 / 0.1546` | `−7.2% error` | `0.700 / 0.700` | `0.0 pp` |
| `adv_r4_dev` | `15` (`3`) | `15/25` | `15/25` | `0.0945 / 0.0847` | `−10.4% error` | `0.1762 / 0.1685` *(n=10)* | `−4.4% error` | `0.1823 / 0.1736` | `−4.8% error` | `0.600 / 0.667` | `+6.7 pp` |
| `adv_r5_dev` | `30` (`6`) | `31/40` | `40/40` | `0.0774 / 0.0795` | `+2.7% error` | `0.2185 / 0.2121` *(n=20)* | `−2.9% error` | `0.2528 / 0.2471` | `−2.3% error` | `0.733 / 0.700` | `−3.3 pp` |
| `adv_r9_dev` | `84` (`21`) | `84/104` | `100/104` | `0.1800 / 0.0833` | **`−53.7% error`** | `0.4107 / 0.2907` *(n=48)* | **`−29.2% error`** | `0.3864 / 0.2767` | **`−28.4% error`** | `0.714 / 0.905` | **`+19.0 pp`** |

#### `round10_unified` vs `round9_unified` (`6 / 7` PEHE & Arm RMSE Wins; `7` Suite-Level Flags Across `5` Suites)

| Suite | Common Draws (Laws) | Cand Rel | Ref Rel | ATE MAE Ref / Cand (`↓`) | Δ ATE | PEHE Ref / Cand (`↓`) | Δ PEHE | Arm RMSE Ref / Cand (`↓`) | Δ Arm RMSE | 95% Cov Ref / Cand (`↑`) | Δ Cov |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|
| `adv_r1_dev` | `35` (`7`) | `35/40` | `35/40` | `0.0293 / 0.0317` | **`+8.1% error`** *(flag)* | `0.1989 / 0.1966` *(n=30)* | `−1.2% error` | `0.1572 / 0.1550` | `−1.4% error` | `0.971 / 0.971` | `0.0 pp` |
| `adv_r2_dev` | `25` (`5`) | `25/30` | `25/30` | `0.0500 / 0.0482` | `−3.5% error` | `0.1850 / 0.1769` *(n=20)* | `−4.4% error` | `0.1451 / 0.1429` | `−1.5% error` | `0.880 / 0.800` | **`−8.0 pp`** *(flag)* |
| `adv_power_dev` | `30` (`6`) | `30/30` | `30/30` | `0.0415 / 0.0442` | **`+6.7% error`** *(flag)* | `0.1376 / 0.1333` | `−3.2% error` | `0.1279 / 0.1256` | `−1.8% error` | `0.933 / 0.900` | `−3.3 pp` |
| `adv_r3_dev` | `20` (`4`) | `20/20` | `20/20` | `0.0613 / 0.0622` | `+1.3% error` | `0.2022 / 0.1959` *(n=15)* | `−3.1% error` | `0.1591 / 0.1546` | `−2.8% error` | `0.700 / 0.700` | `0.0 pp` |
| `adv_r4_dev` | `15` (`3`) | `15/25` | `15/25` | `0.0863 / 0.0847` | `−1.9% error` | `0.1772 / 0.1685` *(n=10)* | `−4.9% error` | `0.1762 / 0.1736` | `−1.5% error` | `0.667 / 0.667` | `0.0 pp` |
| `adv_r5_dev` | `30` (`6`) | `31/40` | `35/40` | `0.0747 / 0.0795` | **`+6.4% error`** *(flag)* | `0.2150 / 0.2121` *(n=20)* | `−1.4% error` | `0.2493 / 0.2471` | `−0.9% error` | `0.733 / 0.700` | `−3.3 pp` |
| `adv_r9_dev` | `84` (`21`) | `84/104` | `84/104` | `0.0763 / 0.0833` | **`+9.1% error`** *(flag)* | `0.2816 / 0.2907` *(n=48)* | `+3.2% error` | `0.2578 / 0.2767` | **`+7.3% error`** *(flag)* | `0.917 / 0.905` | `−1.2 pp` |

*(In addition to the six suite-level flags shown in the table above, `adv_r9_dev` triggered a seventh suite-level flag vs `round9_unified` on Scaled Arm ECE: `0.0965 -> 0.1057`, `+9.5% error`.)*

### Granular `adv_r9_dev` Breakdown & Concentrated `r9_dev_f3_numeric_notes` Regression

Inspection of individual laws inside `adv_r9_dev` (`round10_unified` vs `round9_unified`) shows a balanced split across non-numeric scenarios alongside one sharp, concentrated regression:

- **Individual law counts across all `21` released `adv_r9_dev` laws vs `round9_unified`:** `round10_unified` achieved lower Arm RMSE on **`11 / 21`** laws, lower PEHE on **`6 / 12`** powered laws, and lower ATE MAE on **`10 / 21`** laws. Excluding the single `r9_dev_f3_numeric_notes` law, mean Arm RMSE across the remaining `20` laws improved slightly (`0.2535 -> 0.2516`, `−0.7% error`) and mean PEHE across the remaining `11` laws improved (`0.2707 -> 0.2649`, `−2.1% error`), while mean ATE MAE rose (`0.0698 -> 0.0773`, `+10.7% error`, reflecting variance trade-offs from additional cross-modal bilinear and OAL candidates on simpler laws).
- **Candid disclosure of `r9_dev_f3_numeric_notes` (`4` paired draws):** Against `round9_unified`, `round10_unified` regressed on all `4/4` draws in Arm RMSE (`0.3453 -> 0.7798`, **`+125.8% error`**), PEHE (`0.4016 -> 0.5740`, **`+42.9% error`**), Arm ECE (`0.1372 -> 0.3233`, **`+135.6% error`**), and CATE calibration slope error (`0.3147 -> 0.7038`, **`+0.389 slope-err`**), while slightly lowering ATE MAE (`0.2063 -> 0.2036`, **`−1.3% error`**). Relative to `V35_BASE`, `round10_unified` still beat `V35_BASE` across every error metric on the same law: ATE MAE `0.7874 -> 0.2036` (`−74.1% error`), PEHE `1.1440 -> 0.5740` (`−49.8% error`), Arm RMSE `1.0249 -> 0.7798` (`−23.9% error`), and Arm ECE `0.4485 -> 0.3233` (`−27.9% error`). A plausible—though as yet unablated—hypothesis is that Round 10's scale-aware unit-separated numeric clustering traded away within-unit pooling efficiency on Round 9's older single-unit threshold structure in favor of cross-unit SI fold-change recovery (which yielded `−22.1% error` Arm RMSE and `−21.9% error` PEHE over `round9_unified` on blind `adv_r10_sealed`). Because that diagnostic ran on pre-freeze commit `752cbd8a` and the causal mechanism remains unverified by targeted ablation, it is formally logged (`ACCEPT_AND_LOG_FOR_ROUND_11`) for Round 11 investigation.

### Explicitly Excluded Historical Suites

- **Rounds 6, 7, and 8:** Excluded because no comparable public `*_dev` `RepeatedDrawLaw` suites exist in those rounds (their generator files contain permanently retired sealed suites or standalone contrast scripts).
- **External Realistic Prose Stress Bank:** Excluded from core synthetic prior-dev diagnostics because it resides on a separate firewalled branch (`adv_r9_prose_dev` / untouched `adv_r9_prose_sealed`).

---

## 6. Custody, Governance Dispositions, Limitations & Future Directions

### Independent Verification & One-Shot Custody Accounting

The blind prospective evaluation archive (`docs/swarm/round10/sealed_eval/adv_r10_sealed_m4/`) passed independent offline verification (`verification_report.json`, SHA-256 `f4e637b5...`):

- **Authoritative Certification:** `authoritative_sealed_verified = True`, `authoritative_missing_requirements = []`, `verification_failed = False`, `used_test_hooks = False`, `provenance_verified = True`, `estimator_tree_matches_frozen = True`, `dual_baseline_verified = True`, `oracle_rescore_verified = True`, `text_controls_verified = True` (`224` note-bearing studies), and `npz_artifacts_verified = 768`.
- **Exact Job & Execution Accounting (`runs: 0 -> 1`):** `768 / 768` expected jobs attempted, committed, validated, and oracle-rescored (`0` errors, `0` failed, `0` missing; `288/288` strict `v3` verified on `round10_unified`, `240/240` strict `v3` verified on `round9_unified`, `240/240` legacy `v1` verified on `v35_base`).
- **Single-Claim Resumption Continuity:** Execution began on `2026-12-29T21:51:08Z` under one-shot claim `32cb52b085814329a20ab98d69b778a7` (`oci-r9-spot-cpu.c.profile-notes.internal`, `160` CPU workers). After the initial cloud Spot VM host rebooted near the 3-hour Spot window (`recovery_count = 1`, `evidence = "host_rebooted"`), the run resumed cleanly under the **same one-shot claim** (`2026-12-30T00:52:18Z`, `760` prior completed jobs authenticated via the external hash-chained ledger, `8` remaining jobs completed) and finalized at `2026-12-30T02:40:09Z` (`completed_jobs_count = 768`, chain SHA-256 `3391af12...`, two authorized `known_run_nonces`). Total summed job CPU wall time was `1,282,134.8 s` (~`356.1` core-hours).
- **Execution-Host vs. Cross-Host Verification (Full Disclosure):**
  1. **Execution-host authoritative verification (`verification_report.json`, SHA-256 `f4e637b5...`):** Executed natively on the Spot host and passed with `authoritative_sealed_verified = True`, `external_ledger_verified = True`, `one_shot_claim_independently_anchored = True`, and `768 / 768` oracle-rescored jobs.
  2. **Native cross-host local verification (`docs/swarm/round10/sealed_eval/m4_offline_verification_report.json`, SHA-256 `b32e787fed03f8d16621477c2b89f2e4dee14132017bde14c416351be453966d`):** **Failed closed** at the `commitments` stage (`archive_level_failure = True`, `structural_integrity_verified = False`, `authoritative_sealed_verified = False`, `0` jobs validated). The sole failure cause is a portability bug in `scripts/swarm/run_r10_sealed_eval.py` ([run_r10_sealed_eval.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/run_r10_sealed_eval.py#L8247-L8255)), which checks literal equality between the receipt's host-recorded `claim_registry_path` and the local host's canonical registry path—causing native local verification to fail even on a byte-identical relocated archive.
  3. **Independent relocated structural replay:** Independent external review confirmed all receipt bytes and hash-chained commitments, then ran an in-memory path-mapped structural replay (zero disk edits, excluding canonical generator/oracle regeneration under the retirement boundary), certifying `structural_integrity_verified = True`, `external_ledger_verified = True`, `768 / 768` NPZ artifacts, `224` text-control records, and `288 / 288` R10 + `240 / 240` R9 strict `v3` prediction digests while keeping `authoritative_sealed_verified = False` (as expected without oracle regeneration). No artifact tampering was found; the execution-host authoritative certification and the relocated structural certification remain distinct archival records.
- **Completed Permanent `11 / 11` Suite Retirement:** Permanent retirement of `adv_r10_sealed` is **complete** at commit `1c1fc8910d1def1c973f79e8e6602bf58033777c` (`0`-byte diff to `oci/`), locking all **`11 / 11`** consumed sealed suites (`adv_r1_sealed` through `adv_r10_sealed` plus `adv_power_sealed`) in `RETIRED_CONSUMED_SEALED_SUITES` ([run_sealed_eval.py](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/run_sealed_eval.py#L61-L86); retired file SHA-256 `57e3a96b16e3e3ff5ca5973c0f99906dd8e3928c55983b44ed5be4d7360d0135`, updated from the executed `4c2e7506` blob SHA-256 `7f0c7e5f...`). *(Archival completeness note: a separate standalone pre-unseal authorization-record digest and an independently timestamped cloud-compute shutdown receipt were not persisted inside the sealed archive bundle.)*

### Plain-English Summary of Pre-Evaluation Human Governance Dispositions

Prior to lifting the pre-freeze unsealing hold, four explicit human governance decisions were recorded in [human_m3_disposition_r10.json](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/human_m3_disposition_r10.json) (SHA-256 `7cb134df...`):

1. **Scoped Development-Plateau Progression Waiver:** On the final frozen `adv_r10_dev` sweep (`bd9d376f...`), `round10_unified` passed `98 / 108` Gates 1–5 subchecks (`2 / 6` gates: Gate 4 `20/20` and Gate 6 `9/9`) while exhibiting strong empirical gains across core estimands. Human review granted a narrowly scoped waiver to proceed from the development plateau to the single blind `adv_r10_sealed` evaluation **without modifying any blind `d8_strict` promotion threshold** and **keeping `V35_BASE` as the production default** unless all `6 / 6` blind gates passed.
2. **Pre-Registered Two-Cycle External Review Cap Resolution:** After two independent external pre-freeze reviews identified four concrete remediation items (level-2 nested inner-fold isolation for auxiliary propensities, fold-local clipping and inner-fold standardization in OAL, comprehensive class-versioned persistence and projection-mode invariant validation across both `.load()` and `compute_saved_state_digest()`, and fail-closed candidate git-telemetry enforcement in development score verification), all four fixes were implemented and verified on frozen commit `e04e6d02` / `4c2e7506` (`150/150` unit & regression tests passing). Invoking the pre-registered two-cycle cap, human review waived a third external review cycle and delegated final pre-unseal verification of the four closures to independent internal reviewers. During pre-freeze remediation, a **substantial single-law `adv_r10_dev` deterioration on `r10_dev_f5_negctrl_highdim_strong_iv` (`0.1270 -> 0.2326` scaled ATE MAE, `+83.2% error`; clean-controls delta `0.0083 -> 0.0199`)** was explicitly disclosed and accepted; on the separate blind `adv_r10_sealed` strong-IV law, `round10_unified` achieved `0 / 8` false abstentions (vs `1 / 8` for `round9_unified`), `−1.2% error` across each model's released set (`0.2436 -> 0.2407`), and **`+1.1% error`** on the identical 7 common released draws (`0.2436 -> 0.2463`).
3. **Prior-Dev Backward-Regression Disposition (`ACCEPT_AND_LOG_FOR_ROUND_11`):** The `87` deterministic flags from the historical prior-dev sweep—chiefly `r9_dev_f3_numeric_notes` and mild ATE variance trade-offs on simpler historical laws—were accepted as diagnostic records for Round 11 without tuning on historical suites.
4. **Historical Early-Development Metadata Waiver:** Early pre-hardening development runs lacked contemporaneous `git_dirty` fields in their metadata files; this historical omission was acknowledged transparently without fabricating retrospective records, and fail-closed contemporaneous telemetry was enforced forward.

### Known Limitations & Round 11 Hypotheses / Validation Priorities

Every candidate direction below is framed as an empirical **hypothesis** requiring controlled ablation experiments on a fresh, independently constructed Round 11 development benchmark (while keeping Round 10 permanently retired):

1. **Residual Orthogonal RIC Bias & Coverage (Gate 1):** 2-fold internal cross-fitted bilinear discovery eliminated ~`91%` of `V35_BASE` RIC bias (`12.41 -> 1.06` EIF SE), but binary (`1.505`) and continuous (`0.893`) still exceeded `0.80` EIF SE and F4 coverage reached `83.3%`. *Hypothesis & test:* evaluate whether $K = 4$/$5$-fold internal cross-fitting or targeted Riesz re-projection of discovered bilinear axes lowers pooled F4 RMS below `0.55` EIF SE and lifts F4 coverage `>= 0.88` without inflating clean-control ATE MAE (`<= +0.015 σ_Y`).
2. **Outcome Calibration Margins — Binary ECE (`0.0402`), Continuous Bias (`0.0627`), RMST Slope (`1.369`) (Gate 3):** *Hypothesis & test:* test post-gate binary calibration refinements on high-slope numeric-note cohorts, continuous intercept debiasing, and RMST dispersion-preserving post-calibration—verifying on dev ablations that binary ECE drops `<= 0.035`, continuous bias drops `<= 0.060`, and RMST slope enters `[0.80, 1.20]` with `0` degenerate arms and zero PEHE degradation.
3. **Narrow Localized RMST Follow-Up Wall Recall & Boundary Localization (Gate 4):** *Hypothesis & test:* test stronger covariate-conditional censoring proposals in `followup_support.py` and `round3_components.py` targeting `100%` narrow RMST wall recall and per-draw Jaccard `>= 0.55` while preserving `0%` false abstention across sparse-but-supported RMST and small-$n$ RMST negative controls.
4. **Cross-Unit vs. Single-Unit Numeric Clustering Trade-Off (Historical `r9_dev_f3_numeric_notes`):** *Hypothesis & test:* run targeted ablations comparing unit-separated vs. hierarchically pooled numeric clustering to establish the causal mechanism behind the `+125.8% error` historical Arm RMSE regression and verify whether adaptive pooling recovers historical single-unit performance without losing mixed-SI numeric accuracy (`<= −15% error` vs numeric controls).
5. **Portable Offline Verification & Complete Sealed Promotion Evidence:** Fix the literal `claim_registry_path` portability defect in `run_r10_sealed_eval.py` (`L8247-L8255`) so relocated archives verify natively offline, wire authenticated companion attestations (`static_source_audit_passed`, `legacy_regression_passed`, `golden_v2_digests_passed`) directly into the sealed Gate 6 promotion-ready record, and profile multimodal RMST training latency (`4,500–8,100 s`/job) for vectorization opportunities.

---

## 7. Reproducibility & Cryptographic Provenance Appendix

### Cryptographic Provenance Table

| Provenance Artifact / Setting | Verified Value / SHA-256 |
|---|---|
| **Execution Commit (Blind Run `HEAD`)** | `4c2e7506910e872981a9985549ab1df70df6f1ec` (`git_dirty = False`, `0` modified/untracked files during run) |
| **Post-Sealed Permanent Retirement Commit (`11 / 11` Locked)** | `1c1fc8910d1def1c973f79e8e6602bf58033777c` (`0`-byte diff to `oci/`, `protocol_r10.md`, `dgp_manifest_r10.md`, `human_m3_disposition_r10.json`, and `run_r10_sealed_eval.py`) |
| **Frozen Estimator Commit** | `e04e6d02066c63d5b007b8669c02ab7d3323c2da` |
| **Frozen `oci/` Tree SHA-1** | `200a5d6d626787d8a3f3310eeb73ed69e59b010d` |
| **Worktree Content SHA-256** | `7a4cf81e0d7d471b22c1bed4fc6ea98873687dc741afe296a1fe5122b2d08b98` |
| **Archival Round 9 Baseline Commit / `oci/` Tree** | `5a8fd5769d97db9aac069d4461b56c88ae3bd84b` / `125cdf52db6e5d6faefcc1c0c2c42f04ccf58387` |
| **Canonical Config SHA-256 — `V35_BASE`** | `3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3` |
| **Canonical Config SHA-256 — `round9_unified`** | `dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3` |
| **Canonical Config SHA-256 — `round10_unified`** | `c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8` |
| **Clinical Encoder (`TinyOncBERT-6L-384d`) Weights SHA-256** | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` |
| **Clinical Encoder `tokenizer.json` / Bundle SHA-256** | `9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748` / `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` |
| **`docs/swarm/round10/protocol_r10.md`** | `42ff8f5bc3038b306e980e1bfb34a28ffa1f831cd1eacc9b66e48e26e39e0fbc` ([protocol_r10.md](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/protocol_r10.md)) |
| **`docs/swarm/round10/dgp_manifest_r10.md`** | `3cde5be3a806e25c6fcdd970adb9efc1710be8bd018266d8acc300cd0ed93649` ([dgp_manifest_r10.md](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dgp_manifest_r10.md)) |
| **`docs/swarm/round10/human_m3_disposition_r10.json`** | `7cb134df0bcc6335563f90399cb38c7d25487c618a9f8529c25ac2ef16b69d9a` ([human_m3_disposition_r10.json](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/human_m3_disposition_r10.json)) |
| **`benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py`** | `5f430c3e2b1ad8c6fb920a27c1a54e8a5d135f1d514841fcf45af32818ddca32` |
| **`benchmarks/swarm_bench_v1/anti_cheating.py`** | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` |
| **`scripts/swarm/run_r10_sealed_eval.py`** (`4c2e7506` & `1c1fc891`) | `b18da1812f7a14d5f4fe692e1df6540b3d19a0f205dfc964d81ba2d987c5006d` |
| **`scripts/swarm/run_sealed_eval.py` — Executed (`4c2e7506`, `10/10`)** | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` |
| **`scripts/swarm/run_sealed_eval.py` — Retired (`1c1fc891`, `11/11`)** | `57e3a96b16e3e3ff5ca5973c0f99906dd8e3928c55983b44ed5be4d7360d0135` |
| **`adv_r10_sealed` Manifest SHA-256** | `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93` |
| **Frozen `V35_BASE@f6421215` Probe-6 Baseline SHA-256** | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` |
| **Blind Evaluation One-Shot Claim Receipt SHA-256** | `43bcf250d9eaeef72dc5fe0a73e82f06475f429d21254a6bfac7c005187b0fe8` (`one_shot_execution_claim.json`) |
| **Blind Evaluation Hash-Chained Ledger / Chain SHA-256** | `5e751867e10c9127bbff264b6d7e08b2c60a1b341909993e7f671467f9387eb4` / `3391af12cfd238b579ee90e92100f24a5ff1b5ae8ecf64f66401f18392fa4474` |
| **Blind Evaluation Emission Commitments SHA-256** | `b0cc61d30b115f743dc567e1ae1358dae47c1920553ec195a195bc56a8de0e0a` (`768` jobs) |
| **Blind Evaluation `run_meta.json` SHA-256** | `a8efaf5e0bfde1977c9e815535f26e572c5f9e34824bb00a9676a5ec4d1da059` |
| **Blind Evaluation `scorecard_d8_strict.json` / `.md` SHA-256** | `6c4a5204ade331db9f9a92aa6265ce096a65f570ff344e8851d504e3e07abb29` / `2876a7f8f4e58adbd2312306566acd351e06332bbd4a34c1cecb2fbcb6d729ea` |
| **Execution-Host `verification_report.json` (`PASS`) SHA-256** | `f4e637b5fbae8d9fe2c5f14df4471788fcd44e5a9c1c310b3a2627114feafbf1` |
| **Cross-Host Local `m4_offline_verification_report.json` (`FAIL`: path defect)** | `b32e787fed03f8d16621477c2b89f2e4dee14132017bde14c416351be453966d` |
| **Blind Evaluation `gate6_probes.json` SHA-256** | `9d138313441d60f1cd018a80380653901cc6299d8b0bc3549e8a0395754e440e` |
| **Companion Attestations (`m3v4_companion_attestations.json`)** | `0dd079c5bf1d8142440af12462e6cc7482042d030f590c3975eecade094bbcb` |
| **Frozen Dev Sweep Scorecard (`round10_unified_m3v4_freeze`)** | `bd9d376f1fed557ab207b338d6110d9a68e215363ae5a1a1129deca1ca230735` |
| **Prior-Dev Diagnostic (`r10_prior_dev_regression_m3`) JSON / MD** | `fb5b231c0c0878837e91dba8c56d0783432465bec8dce2b919ec4fccd2505dc5` / `42e0a080a4a7012511dd58b7d534eb738d4d1af3aa964fdfbf4889fbcf89db56` |
| **Execution Runtime & Determinism Locks** | `Python 3.13.7`, CPU-only (`CUDA_VISIBLE_DEVICES=""`), `160` workers, `seed = 0`, single-thread BLAS/OpenMP/Rayon (`OMP/MKL/OPENBLAS/NUMEXPR/BLIS/NUMBA/RAYON_NUM_THREADS=1`), `TOKENIZERS_PARALLELISM=false`, `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1` |

### Zero-Disclosure Attestation

This technical guide and evaluation report contains **zero sealed benchmark internals**. No RNG roots, per-law sample-size schedules, clinical concept lexicons, sentence templates, boilerplate paragraphs, ICD-10-CM/CPT codebooks, SI analyte/unit pairs, shifted stream identities, structural wall orientations, or functional DGP coefficients from `adv_r10_sealed` (or any retired sealed suite) appear in prose, tables, diagrams, filenames, links, or appendices. All `oci/swarm_pipeline/*.py`, protocol, manifest, disposition, and `run_r10_sealed_eval.py` links match both frozen evaluation commit `4c2e7506910e872981a9985549ab1df70df6f1ec` and retirement commit `1c1fc8910d1def1c973f79e8e6602bf58033777c` byte-for-byte; the `run_sealed_eval.py` retirement link (`#L61-L86`) targets completed retirement commit `1c1fc8910d1def1c973f79e8e6602bf58033777c` (`11/11` retired locks).
