# Method 10 Study Protocol: Learning Effect-Modifier Queries for Chunk Retrieval

**Project:** Oncology Causal Inference (OCI)  
**Component:** Stage I — `neural_query_moments` (effect-modifier query bank only)  
**Status:** Proposed experiment, **not implemented or run**  
**Prepared:** December 2, 2026

## 1. Research question

**Can an additive DINA + LASSO objective learn query vectors that retrieve text chunks containing true effect modifiers, and does Max-cosine versus smooth-Max (Softmax) pooling change retrieval accuracy?**

The scientific unit of discovery is a **clinical text chunk**, not a patient. Patient-level treatment and outcome data are used to train the queries. The final evaluation asks whether the retrieved chunks contain effect-modifying concepts.

**Primary comparison:** Two otherwise identical models, differing **only** in the aggregation of chunk similarities into a patient-level query feature.

| Arm | Training aggregation | Patient-level effect model | Final chunk ranking |
|---|---|---|---|
| **A — Max** | `max` cosine | DINA binary logistic loss + LASSO | Raw cosine |
| **B — Smooth-Max** | Temperature-controlled log-mean-exp cosine | Same DINA loss + same LASSO | Raw cosine |

**Working recommendation:** Treat **B** as the primary training candidate because of smoother gradients; retain **A** as a serious comparator because the true modifier may appear in only one chunk. **Do not declare a winner until held-out retrieval results are available.**

## 2. Observed data, representations, and labels

For patient \(i=1,\ldots,n\), observed data include:

- \(A_i\in\{0,1\}\): treatment assigned/received.
- \(Y_i\in\{0,1\}\): binary clinical outcome.
- \(\{C_{ij}\}_{j=1}^{J_i}\): pretreatment clinical text chunks (the number of chunks varies by patient).
- \(h_{ij}\in\mathbb R^d\): **frozen, L2-normalized Qwen** embedding of chunk \(C_{ij}\). Do not fine-tune Qwen in either arm.
- \(L_{ij}\in\{0,1\}\): **evaluation-only oracle label** indicating whether chunk \(C_{ij}\) explicitly mentions at least one true effect modifier. This should be created from synthetic ground-truth annotations and checked against actual chunk text. Do not infer \(L_{ij}\) solely from a patient's known modifier value; absence of mention is not a positive chunk label.

The chunk labels must **not be used** to optimize queries, choose hyperparameters, select features, or stop training in the primary study. They are held-out evaluation labels. A supervised-oracle experiment would answer a different question and should be reported separately, if undertaken.

**Annotation rules:** Define what counts as a positive mention *before* evaluating. Include rules for negation, historical mentions, unrelated patient/family history, and synonymous expressions. Record modifier identity \(L_{ijm}\) where available for per-modifier recall; the main binary label is \(L_{ij}=\mathbf 1\{\sum_m L_{ijm}>0\}\).

## 3. Learnable queries and patient features

Learn \(K\) effect-query directions:

\[
Q=(q_1,\ldots,q_K), \quad \|q_k\|_2=1, \quad q_k\in\mathbb R^d.
\]

For each chunk and query, calculate cosine similarity:

\[
r_{ijk}=\cos(q_k,h_{ij})=q_k^\top h_{ij}
\quad\text{(because both vectors are normalized).}
\]

**Arm A — hard maximum:**

\[
z^{\mathrm{max}}_{ik}(Q)=\max_{1\le j\le J_i}r_{ijk}.
\]

**Arm B — smooth maximum (the existing code's log-mean-exp form):**

\[
z^{\mathrm{soft}}_{ik}(Q;T)
=T\left[\log\sum_{j=1}^{J_i}\exp(r_{ijk}/T)-\log J_i\right], \quad T>0.
\]

Use a numerically stable `logsumexp`, ignore padded/invalid chunks, and handle patients with zero eligible chunks using a predeclared policy. As \(T\to0\), the smooth score approaches the hard maximum. The `-T log(J_i)` term makes it a log-**mean**-exp and matters because patients have different numbers of chunks.

**Importantly, cosine is a feature *value*, not an effect coefficient.** Both arms use exactly one scalar feature \(z_{ik}\) per query per patient, so the treatment-effect model has only \(K\) query coefficients rather than \(Kd\) embedding coefficients.

## 4. DINA + LASSO objective (same for A and B)

Obtain cross-fitted nuisance estimates \(\hat e_i=P(A_i=1\mid X_i)\), \(\hat\mu_{0i}=P(Y_i=1\mid A=0,X_i)\), and \(\hat\mu_{1i}=P(Y_i=1\mid A=1,X_i)\) **within the outer training split**. Form DINA nuisance functions (clip probabilities away from 0 and 1):

\[
\hat v_{ai}=\hat\mu_{ai}(1-\hat\mu_{ai}),\qquad
\hat a_i=\frac{\hat e_i\hat v_{1i}}{\hat e_i\hat v_{1i}+(1-\hat e_i)\hat v_{0i}},
\]

\[
\hat\nu_i=\hat a_i\,\operatorname{logit}(\hat\mu_{1i})+(1-\hat a_i)\,\operatorname{logit}(\hat\mu_{0i}).
\]

Use a **simple additive effect model on the log-odds scale**:

\[
\delta_i(Q,\beta)=\beta_0+\sum_{k=1}^K\beta_k z_{ik}(Q).
\]

Optimize \(Q\), intercept \(\beta_0\), and the **scalar** query coefficients \(\beta_k\):

\[
\boxed{
\min_{Q,\beta_0,\beta}\;
\frac1{n_{\mathrm{train}}}\sum_{i\in\mathrm{train}}
\left[\log(1+e^{\eta_i})-Y_i\eta_i\right]
+\lambda\sum_{k=1}^{K}|\beta_k|
+\rho\,R(Q),
\quad\eta_i=\hat\nu_i+(A_i-\hat a_i)\delta_i(Q,\beta).
}
\]

Here \(R(Q)\) is the **same fixed query constraint/regularizer in both arms** (e.g., unit norm, limited drift from initialization, and the current query/activation diversity penalties). Do not add a chunk-label BCE loss, an extra embedding-coefficient vector, or a sigmoid feature-presence layer: those are outside this two-arm study.

**Interpretation:** \(\beta_k\) estimates the interaction between treatment and the patient-level text feature \(z_{ik}\) on the DINA log-odds effect scale. LASSO selects queries by shrinking some \(\beta_k\) to zero. It does **not** prove a selected chunk is a causal modifier.

## 5. Initialization and optimization

To isolate pooling:

1. Cache identical frozen Qwen chunk embeddings for both arms. Apply the same informative-chunk eligibility filter.
2. Use the **same** spherical K-means candidate centroids and seeds in both arms. The current config uses **24 initial centroids**, then **5 queries** for each query bank. For this experiment, fit the **effect bank only**, with \(K=5\) initially. Do **not** set \(K\) equal to the true number of modifiers.
3. Construct an identical five-query start \(Q^{(0)}\) for both arms (e.g., select diverse K-means centroids using an identical, fixed initialization rule). Do not independently choose different initializations using Arm A versus Arm B scores.
4. Hold nuisance estimates fixed while training the effect model. Use alternating optimization if needed: update scalar \(\beta\) with a genuine L1/proximal step or an equivalent solver; update \(Q\) with gradient-based steps and renormalize/constrain it. A plain Adam penalty on \(|\beta|\) should not be described as exact LASSO sparsity without checking resulting zero coefficients.
5. Match training epochs, regularization strengths, learning-rate search budget, early-stopping rules, and seeds. Only \(z_{ik}^{\mathrm{max}}\) versus \(z_{ik}^{\mathrm{soft}}\) may differ in the primary comparison.
6. Set **\(T=0.05\)** as the predeclared primary Smooth-Max temperature, matching the current Method 10 configuration. Sensitivity analysis may test \(T=0.02\) and \(T=0.10\) using **inner validation only**, not held-out chunk labels.

Max is piecewise differentiable (gradient goes through the winning chunk); Smooth-Max distributes gradients to several chunks. Both are legitimate trainable alternatives.

## 6. Split design and leakage controls

- **Outer patient-level CV:** 5 outer folds. The outer-held-out patients contribute no query fitting, no K-means initialization, no LASSO tuning, no nuisance-model training, and no evidence selection.
- **Inner patient-level CV:** use the existing five-fold structure for nuisance cross-fitting and selection/tuning of \(\lambda\) and other permitted optimization parameters. Distinguish nuisance cross-fitting from hyperparameter-selection folds in implementation; they must be properly nested.
- For a final outer-fold model, refit only on that fold's training patients using hyperparameters selected internally; apply the frozen queries and coefficients to its outer-held-out patients.
- Repeat across seeds (e.g., the project's existing 3-repeat benchmark protocol), using **paired splits and seeds** for the two arms.
- Do not allow chunks from the same patient in both training and test sets. Preserve pretreatment time boundaries. Any normalization or embedding-processing step with fitted parameters uses the training portion only.

**Important:** If chunk-level truth comes from an automatic labeling rule built using synthetic source variables, ensure this truth is not provided to the training algorithm. The result is *unsupervised-with-respect-to-chunk-labels discovery*, supervised only by treatment/outcome.

## 7. Final retrieval: identical in both arms

After training each outer-fold model, use the **raw cosine score** for final chunk retrieval:

\[
R_{ij}=\max_{k:\,\hat\beta_k\neq 0}\cos(\hat q_k,h_{ij}).
\]

Rank held-out eligible chunks by \(R_{ij}\). Also preserve which query was responsible, \(k^*(i,j)=\arg\max_k\cos(\hat q_k,h_{ij})\), the original chunk text, and patient/chunk IDs. This is **chunk retrieval across patients**, not a top-10-patients foreground/TF-IDF comparison.

**Predeclare a fixed retrieval budget** so the evaluation cannot improve just by outputting more text: e.g., top **20, 50, and 100 chunks across all outer-held-out patients**. Also report a patient-balanced diagnostic, such as top one chunk per patient, to prevent patients with many chunks from dominating the pooled list.

If LASSO selects **zero** queries, return no retrieved chunks and record this outcome explicitly; do not fall back silently to all queries. For a separate diagnostic, report ranking by all learned queries regardless of \(\beta\) selection, to isolate LASSO's contribution. Do not tune any ranking cutoff using held-out truth.

## 8. Outcomes and statistical comparisons

**Primary endpoint:** held-out **chunk Precision@50** using \(L_{ij}\), paired between Arms A and B for each outer fold/repeat. Also report Precision@20, Precision@100, Recall@budget (where the denominator is the number of positive eligible chunks in the corresponding held-out set), and PR-AUC over all held-out eligible chunks. If fewer than 50 chunks are eligible or a model returns none, document the predefined denominator/empty-prediction policy.

**Secondary endpoints:**

- **Unique modifier coverage:** number/proportion of distinct true modifiers recovered in retrieved passages (requires \(L_{ijm}\), not only binary \(L_{ij}\)).
- **Patient-balanced retrieval:** precision and recall with at most one retrieved chunk per patient.
- **Downstream Stage II recovery:** whether extracted/defined variables capture true modifiers when given identical evidence budgets and a frozen, identical Stage II pipeline.
- **Held-out DINA log loss**, compared at the patient level, as a secondary signal only.
- **Optimization stability:** objective curves, active-query counts, query-query cosine similarities, run-to-run consistency, and computational time.

Report paired arm differences, variation over folds/repeats, and confidence intervals appropriate to **patient-clustered** observations. Do not treat chunks as independent sampling units. If using repeated CV, acknowledge fold/repeat dependence in inference; patient-level bootstrap on properly held-out predictions can serve as a descriptive uncertainty check.

**Success condition:** Smooth-Max is preferred only if it materially improves held-out retrieval or modifier coverage at the same evidence budget, without harmful decreases in stability or downstream performance. Otherwise prefer simpler Max cosine.

## 9. Prespecified ablations (limited scope)

| ID | Question | What varies? | Status |
|---|---|---|---|
| **A vs B (primary)** | Does smoother pooling help? | Max vs Smooth-Max, with DINA + LASSO identical | Required |
| **B temperature** | Is the answer sensitive to smoothness? | \(T=0.02,0.05,0.10\) | Secondary |
| **LASSO selection** | Does sparse query selection help? | Selected queries vs all queries for retrieval | Secondary diagnostic |
| **Original Method 10** | How much does the new DINA + LASSO objective change performance? | Existing standardized-moment query fitting, evaluated at the same chunk budget | Optional reference, **not** part of the controlled pooling comparison |

No R-learner objective, no chunk-supervised training, no embedding-vector regression coefficients, and no extra binarization/sigmoid transform in this study.

## 10. Implementation notes for a coding agent

**Read these current repository modules before editing:**

- [`oci/inference/neural_cohort_witness.py`](https://github.com/kenlkehl/onc-causal-inference/blob/main/oci/inference/neural_cohort_witness.py) — existing log-mean-exp activations, K-means queries, constraints, and moment objective.
- [`oci/inference/neural_query_discovery_runtime.py`](https://github.com/kenlkehl/onc-causal-inference/blob/main/oci/inference/neural_query_discovery_runtime.py) — inner-fold query fitting and full-training refit flow.
- [`oci/inference/neural_query_agentic_forest.py`](https://github.com/kenlkehl/onc-causal-inference/blob/main/oci/inference/neural_query_agentic_forest.py) — query config, chunk eligibility, and cosine chunk retrieval.
- [`oci/models/dina.py`](https://github.com/kenlkehl/onc-causal-inference/blob/main/oci/models/dina.py) — `nuisances`, `loss`, and `torch_loss` for Bernoulli DINA.
- [`example_configs/all_evidence_stage1_model.json`](https://github.com/kenlkehl/onc-causal-inference/blob/main/example_configs/all_evidence_stage1_model.json) — embedding setup and outer CV settings.

**Implementation boundary:** The repository's current Method 10 *does not already implement this joint DINA + LASSO query training*. The original method optimizes standardized query-level moments; changing the loss is new scientific code. Implement in a separate, versioned experiment module/config first, leaving production Method 10 behavior unchanged.

**Suggested pseudocode (conceptual, not copy-paste production code):**

```python
# Same fixed embeddings, train/test patients, nuisances, and Q0 in both arms.
for pooling in ["max", "logmeanexp"]:
    Q, beta0, beta = initialize_same_queries_and_sparse_coefficients(Q0)
    for epoch in range(max_epochs):
        similarities = cosine(chunks_by_patient, normalize_rows(Q))
        z = pool_valid_chunks(similarities, method=pooling, temperature=0.05)
        delta = beta0 + z @ beta                 # K scalar features per patient
        loss = dina_logistic_loss(Y, A, a_hat, nu_hat, delta)
        optimize_Q_and_beta_with_true_L1(loss, Q, beta, shared_query_regularizers)
    selected_queries = Q[abs(beta) > zero_tolerance]
    heldout_chunk_scores = max_cosine_per_chunk(heldout_chunks, selected_queries)
    evaluate_chunk_retrieval(heldout_chunk_scores, heldout_chunk_truth)
```

**Required automated tests:** (i) padded chunks never win; (ii) log-mean-exp approaches max at small \(T\); (iii) the \(-T\log J_i\) correction is applied; (iv) Max and Smooth-Max share identical starts and splits; (v) no chunk label is used in fitting; (vi) nuisances are out-of-fold on training patients; (vii) DINA binary-loss formula matches the existing implementation; (viii) a query with \(\beta_k=0\) is not retrieved under the selected-query policy; (ix) a zero-active-query run is handled and logged; (x) all retrieval records preserve patient/chunk IDs and source text.

## 11. Output artifact contract

Produce at least the following **new** experiment outputs, with filenames and run IDs chosen consistently by the implementation:

1. `study_config.json` — code revision, data version, splits, random seeds, K, \(T\), and lambda grid.
2. `query_parameters.npz` — learned \(Q\), initialization \(Q^{(0)}\), \(\beta_0\), \(\beta\), and selection masks by fold/arm.
3. `heldout_chunk_ranking.parquet` — `arm, repeat, outer_fold, patient_id, chunk_id, query_id, cosine_score, rank, chunk_text, oracle_positive` (plus modifier identities if available).
4. `fold_metrics.csv` — primary/secondary metrics by arm, fold, and repeat.
5. `paired_comparison.md` — summary table, paired difference and uncertainty, failure cases, and recommendation based on preregistered criteria.

**Deliverable:** A reproducible controlled ablation determining whether **Max** or **Smooth-Max** patient-feature pooling gives better **held-out effect-modifier chunk retrieval**, while retaining the simple \(K\)-coefficient DINA + LASSO model.
