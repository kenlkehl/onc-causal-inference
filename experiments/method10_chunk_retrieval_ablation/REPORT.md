# Method 10 chunk-retrieval ablation: Max vs Smooth-Max effect queries (report)

## Bottom line

- **No pooling advantage, because the DINA + LASSO queries do not generalize.** Inner CV almost
  always chose the null model (all beta = 0). Max kept no query in 50/50 runs. Smooth-Max (T = 0.05)
  kept one query in 6/25 five-modifier runs and 2/25 PD-L1 runs, and in those runs held-out DINA
  loss was worse than the constant-effect model.
- **Mechanical verdict of the preregistered rule:** five-modifier "Smooth-Max preferred", PD-L1
  "Max preferred". The five-modifier verdict passes only the coverage clause (+1.04 modifiers;
  fold-level 95% CI [-0.27, 2.35]), which has no uncertainty requirement. The P@50 clause fails
  (+0.225, fold-level CI [-0.011, 0.461]).
- **My reading:** both five-modifier gains count how often the selected list was non-empty (6 vs 0
  runs), not how well chunks were ranked. Non-empty Smooth-Max lists scored P@50 0.937, against a
  base rate of 0.884. The PD-L1 replication fails outright. No material improvement is established,
  so the protocol's default applies: prefer Max. This does not argue for changing production Method
  10, which uses a different (moment) objective with log-mean-exp at T = 0.05.
- **Main finding:** training the queries lowered retrieval relative to the untrained start Q0 in
  both cohorts. All-query P@50 was 0.966 untrained vs 0.910–0.928 trained (five-modifier), and
  0.545 vs 0.450–0.475 (PD-L1). As specified, the DINA + LASSO objective is not a viable query
  learner at n = 800.

## Setup

- **Data:** two synthetic NSCLC cohorts of 1,000 patients each. `five_conf_five_mod` is primary
  (histology, EGFR, NLR, brain metastases, hemoglobin); `one_conf_one_mod` (PD-L1) is the
  replication. The source run's frozen 5 outer folds give 800 training / 200 held-out patients, with
  about 7,600 held-out eligible chunks per fold. Embeddings are frozen (d = 4096).
- **Model:** K = 5 queries from a shared Q0 (Method 10's k-means pool, ranked by DINA score), trained
  for 120 epochs. Each epoch alternates an exact lasso beta step with an AdamW query step, using
  Method 10's regularizers and drift cap. Nuisances are Method 10's cross-fitted TF-IDF stacks,
  reproduced with the source seeds (held-out predictions correlate 0.99 with the source run's stack).
- **Arms:** `max` vs `lme_0.05` (primary). `lme_0.02` and `lme_0.10` start from the same Q0;
  `lme_tuned` takes, per run, the T with the lowest inner-CV DINA loss.
- **Lambda:** chosen by 5-subfold inner CV over {null, 1.0, 0.5, 0.25, 0.1, 0.03} x lambda_max(Q0).
- **Runs:** 2 cohorts x 5 folds x 5 repeats (repeats vary only the Q0 seed), on an A100 GPU.
- **Retrieval:** held-out chunks ranked by raw cosine to the queries with beta != 0 ("selected") or to
  all 5 ("all"). An empty selected list scores 0 hits (policy fixed before results).
- **Labels (evaluation only):** regex rules frozen after two blind LLM audits and before any
  retrieval (agreement 0.988–1.000; fresh audit precision 0.962–1.000, recall 1.000). Base rate of
  positive eligible chunks: 0.884 (five-modifier), 0.351 (PD-L1).
- **Intervals:** fold-level = t-interval over the 5 outer-fold mean differences (4 df). The patient
  bootstrap holds runs fixed and is descriptive only.

## Results (25 runs per arm unless stated)

**Primary: selected lists, P@50 lme_0.05 - max**

| cohort | lme_0.05 (empty) | max (empty) | diff | fold-level 95% CI | patient bootstrap |
|---|---|---|---|---|---|
| five-modifier | 0.225 (19/25) | 0.000 (25/25) | +0.225 | [-0.011, 0.461] | [0.216, 0.232] |
| PD-L1 | 0.002 (23/25) | 0.000 (25/25) | +0.002 | [-0.003, 0.006] | [0.000, 0.005] |

- **lme_tuned - max:** five-modifier +0.301, fold-level CI [-0.032, 0.634], 17/25 empty.
- **PD-L1's two non-empty lists** (fold 1) had P@50 0.02: the kept query retrieved almost no PD-L1
  chunks.
- **Harm clauses passed mechanically:** held-out DINA loss difference +0.0009 / +0.0007; zero-active
  runs 19 vs 25 and 23 vs 25. The loss test treats the 25 runs as independent.

**All-query lists vs untrained Q0 vs production Method 10 (P@50, lift over base rate)**

| list | five-modifier | PD-L1 |
|---|---|---|
| Q0 (init, untrained) | 0.966 (1.09) | 0.545 (1.55) |
| max/all | 0.910 (1.03) | 0.475 (1.36) |
| lme_0.05/all | 0.928 (1.05) | 0.450 (1.28) |
| original_m10 (5 lists, one per fold) | 0.980 (1.11) | 0.404 (1.15) |

- **lme_0.05/all - max/all:** five-modifier +0.018 [0.008, 0.027]. Consistent, but below the 0.05
  materiality threshold. PD-L1 -0.026 [-0.061, 0.010].
- **Trained minus Q0:**
  - five-modifier: max -0.056 [-0.110, -0.002]; lme_0.05 -0.038 [-0.087, 0.010]
  - PD-L1: max -0.070 [-0.148, 0.009]; lme_0.05 -0.095 [-0.185, -0.006]
- **Ceiling:** five-modifier P@50 can reach at most 1.13x the base rate.

**What the lists retrieve (five-modifier, top-50 enrichment = P@50_m / base rate_m)**

Ranges below are over the all-query, Q0, and original_m10 lists.

- **Enriched:** histology (1.04–1.34) and EGFR (1.00–1.43).
- **Depleted:** NLR (0.03–0.16), hemoglobin (0.06–0.43), brain metastases (0.67–0.83).
- **Coverage is saturated.** A random 50 chunks covers all 5 modifiers; lists cover 3.6–4.3.
- **Coverage, all lists, lme_0.05 - max:** +0.40 [-0.28, 1.08].

**Temperature (chosen on inner validation only)**

- **Five-modifier:** T = 0.05 chosen in 17/25 runs (0.10 in 5, 0.02 in 3).
- **PD-L1:** T = 0.05 chosen in 23/25 (0.02 in 2).
- **The choice rests on tiny differences:** mean inner-CV losses differ by <= 0.0006 across T.
- Held-out contrasts between temperatures are descriptive only.

**LASSO selection and held-out DINA loss**

- **Null chosen** (five-modifier / PD-L1):
  - max 23 / 25
  - lme_0.05 15 / 21
  - lme_0.02 21 / 20
  - lme_0.10 17 / 25
- **Every non-empty selection had exactly one active query, at lambda fraction 1.0.**
- **Smaller lambdas raised inner-CV loss sharply** (overfitting of the 4096-d queries).
- **With beta = 0 the queries get no DINA gradient.** They move only under the regularizers, to the
  drift cap (mean drift 0.345–0.347).
- **Held-out DINA loss minus constant-effect loss, runs with a selected query:**
  - five-modifier: lme_0.05 +0.0036 (6 runs)
  - PD-L1: lme_0.05 +0.0091 (2 runs)
- **Selected vs all queries:** P@50 max -0.910, lme_0.05 -0.703. Where non-empty, the selected
  list was -0.027 vs the same arm's all-query list.

**Q0-only diagnostic (post hoc; same pipeline with 0 training epochs, on CPU)**

- **Untrained features were kept more often.** LASSO kept 1–5 queries in 11–13/25 runs per arm
  (five-modifier) and 10–12/25 (PD-L1), vs 0–6/25 after training.
- **Held-out DINA loss was still slightly above constant** (+0.0005 to +0.0014).
- **Pooling verdict:** Max in both cohorts.
- **Not a paired comparison with the main runs:** CPU k-means gave a similar but not identical Q0
  (mean best-match cosine 0.94–0.95).
- **This run exposed the over-narrow patient bootstrap** (five-modifier +0.069: bootstrap [0.057,
  0.078] vs fold-level [-0.145, 0.282]), which led to the fold-level clause.

**Stability and compute**

- **Top-50 Jaccard across repeats (all-query lists):**
  - five-modifier: 0.20–0.24 (Q0 0.18)
  - PD-L1: 0.12–0.14 (Q0 0.31)
- **Largest query-query cosine:** 0.60–0.70.
- **Compute:** inner CV about 430–490 s per arm per run and refit about 17–20 s on the A100, the same
  for Max and Smooth-Max.

## Caveats and deviations

- **Empty lists drive every selected-list difference.** The fold-level interval has 4 df, and its
  folds share training patients.
- **The coverage clause lacks an uncertainty requirement.** This was noticed after the results; the
  mechanical verdict is reported unchanged.
- **Downstream Stage II recovery was not run**, so the protocol's downstream condition is
  unassessed.
- **Labels mark explicit mentions.** The five-modifier base rate (0.884) leaves little room in P@50.
- **Nuisances were reproduced, not loaded:** the source run did not store them. Q0 differs across the
  primary and temperature experiments only by float32 rounding (max |diff| <= 4e-4).
- **Process changes, all before any primary label metric:**
  - CPU -> GPU move.
  - Repeats raised 3 -> 5.
  - Null lambda candidate and tie rule (losses within 1e-8 go to the sparser candidate), added after
    an adversarial code review.
  - Fold-level interval added to the P@50 clause, after the Q0-only diagnostic (README, 21:05).
- **`run_query_ablation.py` gained the `--epochs` option after the main jobs started.** Their
  recorded hash differs from the evaluation-time hash; the default path, and so their fits, is
  unchanged.
- **`heldout_chunk_ranking.parquet` keeps the top 100 chunks per list** and identifies patients by
  dataset row (`patient_row`).
- **Source-config keys** missing from the current dataclasses (single-valued policy labels) were
  dropped and recorded.

## Files

- **Per cohort:** `artifacts/method10_chunk_retrieval_ablation/<cohort>/evaluation/`
  - `paired_comparison.md`
  - `paired_differences.csv`, `fold_metrics.csv`, `fit_summaries.csv`
  - `temperature_inner_cv.csv`, `top50_consistency.csv`
  - `study_config.json`, `query_parameters.npz`
  - `heldout_chunk_ranking.parquet`
  - `frozen_artifact_hashes.json`
- **Q0-only diagnostic:** `.../<cohort>/evaluation_q0only/`
- **Labels:** `.../<cohort>/chunk_labels.parquet`
- **Label audits:** `.../label_audit/`, `.../label_audit_fresh/`
- **Code, tests, and the decisions fixed before results:** `experiments/method10_chunk_retrieval_ablation/`
  (`README.md`, `run_all.sh`).
