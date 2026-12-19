# Phase 2 Toolbox, Reusable `oci/` Components, and Compute Inventory

Verified against `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab` (`swarm/bounds-and-hillclimb`, base `ded83bf`) and `/home/klkehl/thisenv` (Python 3.13.7, read-only/unmodified). Blindness observed: `/data1/ken/pcori_dev/fm_heldout/` and `/data1/ken/pcori_dev/onc-causal-inference-estimator-lab/` untouched.

---

## 1. Verified CPU-Only Execution Prefix

Always invoke Python with:

```bash
PYTHONPATH=/data1/ken/pcori_dev/onc-causal-inference-swarm-lab \
PYTHONSAFEPATH=1 \
CUDA_VISIBLE_DEVICES= \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
~/thisenv/bin/python ...
```

Verified behavior:
- `oci`, `synthetic_data`, `heldout_bench`, and `causal_programs` resolve to `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/` (overriding the `thisenv` editable finder for `onc-causal-inference/`).
- `torch.cuda.is_available() == False`, `torch.get_num_threads() == 1`.

---

## 2. Installed Packages in `~/thisenv` (CPU-Import Verified)

### Available Core Stack

| Category | Installed Packages & Versions | Notes for Phase 2 |
|---|---|---|
| **Core Array / Sparse / Math** | `numpy==2.3.5`, `scipy==1.15.3`, `pandas==3.0.5`, `pyarrow==25.0.0`, `duckdb==1.5.6`, `numba==0.65.0`, `sparse==0.19.0`, `sympy==1.14.0`, `networkx==3.6.1`, `joblib==1.5.3`, `threadpoolctl==3.6.0` | `scipy.sparse` + `scipy.optimize` + `scipy.linalg` ready for fast ridge/GLM/simplex stacking & exact LOO solvers. |
| **ML / Boosting / Tuning** | `scikit-learn==1.6.1`, `lightgbm==4.7.0`, `torch==2.13.0`, `optuna==5.0.0`, `shap==0.48.0`, `autograd==1.9.1`, `onnxruntime==1.28.0` | All verified to import cleanly with `CUDA_VISIBLE_DEVICES=`. Always pass `n_jobs=1` / `n_jobs=1` in LightGBM & sklearn ensembles. |
| **Causal / Stats / Survival** | `econml==0.16.0`, `DoubleML==0.11.4`, `statsmodels==0.14.6`, `lifelines==0.30.0`, `formulaic==1.2.2`, `patsy==1.0.2` | `econml` (`CausalForestDML`, `DRLearner`, `NonParamDML`, `LinearDML`, `SparseLinearDML`, `OrthoForest`), `DoubleML`, `statsmodels` GLMs/GAMs/splines, `lifelines` survival. |
| **NLP / Encoders** | `transformers==5.19.0`, `sentence-transformers==6.1.0`, `tokenizers==0.23.2`, `tiktoken==0.13.0`, `sentencepiece==0.2.2`, `datasets==5.0.1`, `accelerate==1.14.0`, `peft==0.20.0` | CPU inference viable only for small encoders (e.g., `TinyOncBERT`, `bert-tiny`, `bge-small`, `TinyBERT`); prefer TF-IDF/char-ngram/SVD/lexical/regex/numeric featurizers for fast dev loops. |
| **Dev / Verification** | `pytest==9.1.1`, `ruff==0.16.5`, `mypy==2.4.0`, `z3-solver==4.15.4.0` | Fast unit & invariance testing. |

### Explicitly **NOT** Installed (Do Not Import)

- **Boosting**: `xgboost`, `catboost` -> use `lightgbm==4.7.0` and `sklearn.ensemble.HistGradientBoosting*` / `ExtraTrees*` / `RandomForest*`.
- **Convex Optimization**: `cvxpy`, `osqp`, `clarabel` -> use `scipy.optimize.minimize` (L-BFGS-B / SLSQP / trust-constr), `scipy.optimize.nnls`, `scipy.optimize.lsq_linear`, or PyTorch CPU autograd.
- **GAM / Survival / Other Causal**: `pygam` -> use `sklearn.preprocessing.SplineTransformer` + regularized GLM / `statsmodels.gam`; `scikit-survival` -> use `lifelines==0.30.0`; `causalml`, `dowhy`, `tabpfn`, `jax`, `spacy`, `nltk`, `gensim`, `umap-learn` are absent.

---

## 3. Reusable Components Inside `oci/` (Worktree)

### A. Calibration & Nuisance Diagnostics
- `oci/utils/calibration.py`:
  - `PlattRecalibration` (unpenalized logistic recalibration on logit scale), `cross_fitted_platt`, `BinaryProbabilityCalibrator` (`temperature`, `isotonic`, `temperature_isotonic`), `binary_calibration_metrics`, `clip_probability`.
- `oci/inference/nuisance_diagnostics.py`:
  - `calibration_diagnostics(observed, predicted, *, binary=...)` — returns MSE/RMSE, Brier, log-loss, AUROC, 10-bin reliability table, 10-bin ECE, and separation-safe logistic calibration intercept & slope (or OLS slope/intercept for continuous).
  - `overlap_diagnostics`, `propensity_eligibility`, `validate_propensity_bounds`.

### B. Preprocessing, Nuisances, & Classical Causal Estimators
- `oci/tabular_pfn/preprocessing.py`:
  - `TabularPreprocessor` — strict context-only fit for mixed numeric/binary/categorical + 3-state EHR missingness (`not_documented` vs `documented_unknown`), returning dense `(X, M)` without query leakage; supports `keep_presence_only_columns` and `drop_reference_level`.
- `oci/evaluation/cate_baselines.py`:
  - `ContextPreprocessor` (`context_preprocessor_v2`: context-only mean impute, missingness indicators, standardization, clipping).
  - Classical learners: `ArmMean`, `AIPWConstant`, `TLearner`, `RLearner`, `DRLearner`, `CausalForest` (binary outcome focus; check before reusing for continuous).
- `oci/models/elastic_net_nuisance.py`:
  - `ElasticNetLogisticClassifier`, `ElasticNetRegressor` — clone-safe, standardized internal-CV elastic-net nuisance wrappers.
- `oci/models/super_learner_nuisance.py`:
  - `SuperLearnerClassifier`, `SuperLearnerRegressor` — van der Laan convex stacking of (`elastic_net`, `gradient_boosting`, `random_forest`) via log-loss / NNLS with honest internal-CV audit and `n_jobs=1` thread-budget support.
- `oci/models/dina.py`:
  - Gao–Hastie Bernoulli DINA orthogonal log-odds-ratio objective (`nuisances`, `loss`, `counterfactuals`, `constant_effect`, `score`, `DinaModel`, `fit`, `torch_loss`). Useful for binary CATE + coherent probability counterfactuals `(mu0, mu1)` via `counterfactuals(delta, a, nu)`!
- `oci/models/causal_forest_head.py`:
  - `summarize_doubly_robust_scores`, `tune_causal_forest_model`, `CausalForestHead`.
- `oci/tabular_pfn/ridge.py`:
  - Numerically stable exact leave-one-patient-out ridge factors (`factors`, `retained_penalties`); double-precision fallback on near-singular Gram matrices.
- `oci/tabular_pfn/outcomes.py`:
  - Survival/RMST helpers (`breslow_cumulative_hazard`, `nelson_aalen_cumulative_hazard`, `predict_survival_at_horizons`, `cox_working_weights`) and multi-outcome scale utilities.
- `oci/inference/stage2_effect_estimators.py` & `oci/inference/stage2_interaction_screen.py`:
  - `UnpenalizedSelectedModifiers`, `fit_interaction_effect`, `prognostic_score`, `adjustment_design`.

### C. Label-Free Text & Longitudinal EHR Featurizers
- `oci/evaluation/sealed_featurizers.py`:
  - `TextStreamFeaturizer` (`text_stream_v2`) — context-only TF-IDF 1–2-gram + `TruncatedSVD`, regex `<words> <number>` latest-note numeric extractor (`note_numbers`), plus structured modality summary/presence matrices (`modality_summary_matrix`, `modality_presence_matrix`).
  - *Note for Phase 2*: `note_numbers` only keeps the *most recent* value per key — longitudinal trajectories (slopes, deltas, nadirs, volatility, recency vs baseline, event cadence) are a prime headroom opportunity!
- `oci/longitudinal/events.py`:
  - Self-contained 5-modality EHR featurizer (`notes`, `labs`, `vitals`, `encounters`, `pros`): canonical lab/vital reference scaling, hashed open-vocab codes/labs/PROs/lexical tokens (`CODE_BUCKETS=4096`, `LEXICAL_BUCKETS=2048`), `patient_summary_vector`, `patient_presence_vector`, `day_presence_stats`, `modality_presence_stats`, `acute_encounter_presence_stats`.
- `oci/longitudinal/note_types.py`:
  - Note-type taxonomy (`classify_note_title`, `extract_rich_note_timeline`, `extract_rich_note_timeline_and_cadence`).
- `oci/longitudinal/note_numbers.py`:
  - Clinical numeric mention extraction (`extract_sentence_number_mentions`, `compute_note_days`, `note_relative_days`, `apply_context_robust_scaling`, `[MASK]`-anchored NumKM).
- `oci/longitudinal/note_chunks.py` & `oci/inference/sparse_text_modeling.py` & `oci/inference/pretreatment_notes.py`:
  - Clause-aware note chunking, sparse BoW/TF-IDF classifiers & regressors (`make_bow_vectorizer`, `select_ridge_alpha`), dated pre-index note assembly (`build_pretreatment_text`).
- `oci/models/explicit_feature_featurizer.py`:
  - `get_raw_explicit_features`, `filter_specs_by_role`.

### D. Evaluation Utilities
- `oci/evaluation/cate_metrics.py`:
  - `CohortPrediction`, `CohortTruth`, `cohort_metrics`, `paired_difference`, `aggregate_pooled_skill` (note: lacks Qini/AUTOC and counterfactual per-arm Brier/log-loss/ECE/AUROC/$R^2$, which `swarm_bench_v1` is adding).
- `oci/tabular_pfn/intervals.py`:
  - `BootstrapCI`, `paired_intervals` (caveat from recon #7: naive patient bootstrap severely under-covered high-risk binary/cont cohorts; prefer EIF/AIPW asymptotic SEs + cross-fitted variance estimation for ATE CIs).

---

## 4. Local Cached Models, Embeddings & Visible Datasets (Read-Only)

**Hard rule**: Never touch `/data1/ken/pcori_dev/fm_heldout/`. Treat all existing OCI validation/eval corpora as strictly **read-only Tier 3 evaluation only** (zero tuning).

### Local Pretrained Encoders Available Offline
- **Worktree-accessible local TinyOncBERT** (`/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d/`):
  - `model.safetensors` (87 MB, 6-layer 384d, ~22.7M params, negation-aware clinical distillation; tokenizer included). Practical on CPU for small/cached runs if needed.
- **HuggingFace Hub cache** (`/home/klkehl/.cache/huggingface/hub/`):
  - CPU-feasible small/base encoders: `prajjwal1--bert-tiny`, `huawei-noah--TinyBERT_General_4L_312D`, `unsloth--bge-small-en-v1.5`, `emilyalsentzer--Bio_ClinicalBERT`, `NeuML--pubmedbert-base-embeddings`, `microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, `answerdotai--ModernBERT-base`, `lightonai--GTE-ModernColBERT-v1`, `LiquidAI--LFM2.5-230M`.
  - Larger Qwen/Gemma/ModernBERT-large weights are also cached but **must not** be run (GPUs occupied; too heavy for CPU).

### Visible Cached Datasets / Feature Caches (Read-Only)
- Repo-bundled examples (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/synthetic_data/example_synthetic_datasets/`):
  - `five_confounders_five_effect_modifiers_nsclc_with_structured/` (`dataset.parquet` 28 MB, `dataset_with_extraction.parquet` 29 MB)
  - `one_confounder_one_effect_modifier_nsclc_with_structured/` (`dataset.parquet` 27 MB, `dataset_with_extraction.parquet` 28 MB)
- Main checkout read-only artifacts (`/data1/ken/pcori_dev/onc-causal-inference/artifacts/`):
  - `mmai_v23_multimodal_cache` (18 GB) & `mmai_v23_multimodal_cache_chunks64` (26 GB; `train_unseen/`, `validation/`, `test/`).
  - `rich_records` (24 GB; `mixed_production/`, `stream_c_b200_control_04052ad/`, pilots).
  - `llm_eval_cohorts/` (22 single-cancer longitudinal cohorts + `.note-cache` dirs) & `llm_eval_cohorts_complex/` (`composite_var_width`, `dense_50_50`, `epistatic_s8`, `nonparametric_s10`).
  - `heldout_2026-12-09/validation/` (4 views: `longitudinal`, `longitudinal_no_pros`, `notes_only`, `pros_only` — visible validation split only).
  - `round_01_continuous_validation/`, `round_01_rmst_validation*`, `round_01_validation_references/`.

---

## 5. Hardware & Safe Phase 2 CPU Concurrency Budget

Measured live on this host:
- **CPU**: `Intel(R) Xeon(R) Gold 6244 CPU @ 3.60GHz` — **16 logical CPUs** (1 socket × **8 physical cores** × 2 HT).
- **Live CPU load average**: `16.41–17.54` (1m) / `14.94–15.19` (5m) / `14.07–14.24` (15m) — **already at/above logical CPU count** (17 runnable threads from concurrent host activity).
- **Memory**: **376 GiB total**, **328 GiB available** (`47 GiB` used, `277 GiB` buff/cache, negligible swap) — RAM is plentiful.
- **GPUs**: Saturated (Astra active) — **strictly CPU-only** (`CUDA_VISIBLE_DEVICES=`).

### Concurrency Rules for Phase 2 Workers
1. **Single-thread BLAS/OMP/Torch always**: Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `n_jobs=1` inside `scikit-learn` / `lightgbm` / `econml` / `DoubleML` estimators. Never use `n_jobs=-1`.
2. **Process-level parallelism cap**: Keep total swarm CPU worker processes to **≤ 2–4 concurrent workers host-wide** (i.e., **1–2 workers per agent** when 2+ builders/verifiers run simultaneously; up to 4 only if running solo during an uncontended benchmark pass).
3. **Fast-iteration algorithm bias**: Favor closed-form linear/ridge/elastic-net/spline/sparse-TF-IDF/LightGBM(`n_jobs=1`)/shallow-tree/analytical-EIF estimators over iterative CPU neural training or uncached transformer encoding. Use `joblib` / in-memory feature caching liberally given **328 GiB free RAM**.
