# Method 10 query banks: query-wise, modifier-specific re-evaluation

Research plan section 1 (1.2–1.4). This is a metric-only re-evaluation of frozen query banks.
No query model was refitted and no production code changed. Inputs are the completed ablation
(commit `f84372d`; `results_primary/`, `results_nolasso/`), production Method 10
`effect_queries`, the frozen embedding caches, and `chunk_labels.parquet`.

## Bottom line

- **Training the queries did not improve modifier discovery.** On the query-wise metric, every
  trained bank (DINA + LASSO, or DINA with lambda = 0) scored at or below the untrained start Q0.
  Five-modifier matched macro enrichment changed by -0.06 to -0.10, with every fold-level
  interval including 0. This confirms the earlier conclusion with the metric the plan asked for.
- **Five randomly chosen training k-means centroids beat every bank.** These centroids come from
  the same kind of pool Q0 is drawn from, but are picked at random rather than by DINA score.
  - Matched macro enrichment: 1.97 against at most 1.45 (five-modifier), and 2.29 against at most
    2.02 (PD-L1).
  - No real bank exceeded this null's fold-matched 95th percentile in any run (0/130 per cohort).
  - The pool contains strongly NLR- and hemoglobin-specific directions (best-query E 3.35 and
    2.47). DINA-score selection passes over them: Q0's best queries reach only 1.28 and 1.34.
- **The banks beat random chunks, but mostly not random directions.** Five-modifier matched macro
  enrichment was 1.35–1.45, against 1.05 for random chunks (q95 1.30) and 1.25 for isotropic
  directions (q95 1.79). Banks were above the random-chunk q95 in 14–17 of 25 runs, but above the
  isotropic q95 in only 2–3 of 25.
- **NLR and hemoglobin are the gap.** DINA-family banks match NLR in 20–36% of runs, with
  best-query E of 0.98–1.28, about what random retrieval gives. Production Method 10 does best on
  NLR (best-query E 1.70) but still matches it in only 2 of 5 folds.
- **Selected-only LASSO banks discover nothing.** They were empty in 25/25 Max runs and 19/25 and
  23/25 LME runs. An empty bank counts as zero hits.
- **The pooled top-50 metric misranked the banks.** PD-L1 LASSO banks lost 0.20–0.27 in pooled
  enrichment against Q0. Yet their best single query matched Q0's (+0.01 and +0.03).
- **The count of "distinct enriched modifiers" is not informative.** Random-chunk banks reach
  4.15 of 5 by sampling noise; 29% of them hit 5/5. Real banks score lower (3.4–3.6) because
  concept-specific queries are strongly depleted for other modifiers.

## Metric (fixed before label joining)

- **Ranking:** per bank, per cohort × outer fold, each query ranks all held-out eligible chunks by
  its own raw cosine. Ties go to the lower chunk id. There are 7,513–7,746 chunks per fold, so the
  budget is always B = 50.
- **E[k, m]** = P@50_km / pi_m, where pi_m is the pooled held-out prevalence. No modifier had zero
  held-out positives. The ceiling is 1/pi_m: histology 1.58, EGFR 3.4, NLR 7.6, brain metastases
  2.6, hemoglobin 3.6, PD-L1 2.85.
- **AP[k, m]:** average precision over the full held-out ranking. It agrees with sklearn to
  8e-7 on a spot check.
- **Matching:** one-to-one maximum-weight matching on max(E - 1, 0). Weights are rounded to
  1e-9, and scipy `linear_sum_assignment` serves as the optimum oracle. Among optimal matchings,
  the lexicographically smallest query → modifier vector wins. Zero-weight pairs are unmatched.
  - Reported: matched macro enrichment (sum of matched E / M), number of matched (enriched)
    modifiers, assigned macro AP, and the individual assignments.
  - Per-modifier best AP and best-query E are oracle diagnostics.
  - For PD-L1 (M = 1), this is best-of-five matching, for real and null banks alike.
- **Patient-balanced sensitivity:** each query's ranking keeps only each patient's best chunk,
  scored on the top 50 patients against the pooled prevalence. Compare it with the nulls, which
  get the same treatment, rather than with 1.
- **Null banks:** 200 per fold, seeded by `SeedSequence([20261213, cohort, fold, null, draw])`.
  1. Random chunks: five uniform permutations. The first 50 entries are 50 chunks without
     replacement, and the full permutation gives AP.
  2. Isotropic directions: five Gaussian vectors, normalized, in the 4096-d space.
  3. Training centroids: five centroids drawn at random from a fresh 24-centroid spherical
     k-means pool. The pool is fitted on that fold's outer-training eligible chunks with Method
     10's k-means settings (24 clusters, 20 iterations, 8,000 sampled chunks; CPU; new seed per
     draw). Q0 is the top-5 of such a pool by |DINA score z|.

## Main results (mean over 25 runs = 5 folds × 5 repeats; production Method 10: 5 runs)

SD of the five fold means in parentheses. Null rows: mean [95th percentile]. "Pooled" is the
earlier study's max-over-queries top-50 list and reproduces `REPORT.md`.

**Five-modifier cohort (M = 5)**

| bank | matched macro E | enriched modifiers | assigned macro AP | oracle macro best AP | balanced matched macro E | pooled macro E@50 |
|---|---|---|---|---|---|---|
| Q0 (untrained) | 1.449 (0.222) | 3.64 | 0.424 | 0.502 | 1.447 | 0.750 |
| DINA + LASSO, Max | 1.391 (0.152) | 3.56 | 0.419 | 0.504 | 1.352 | 0.652 |
| DINA + LASSO, LME 0.05 | 1.379 (0.169) | 3.44 | 0.413 | 0.503 | 1.378 | 0.680 |
| DINA, lambda = 0, Max | 1.378 (0.163) | 3.64 | 0.415 | 0.495 | 1.339 | 0.761 |
| DINA, lambda = 0, LME 0.05 | 1.348 (0.182) | 3.40 | 0.402 | 0.496 | 1.353 | 0.754 |
| Production Method 10 | 1.418 (0.462) | 3.40 | 0.392 | 0.513 | 1.501 | 0.661 |
| null: random chunks | 1.046 [1.296] | 4.15 [5] | 0.283 [0.351] | 0.352 [0.359] | 1.042 [1.301] | 0.998 [1.206] |
| null: isotropic directions | 1.254 [1.786] | 3.59 [5] | 0.297 [0.422] | 0.421 [0.465] | 1.240 [1.770] | 0.890 [1.331] |
| null: random training centroids | 1.965 [2.780] | 4.10 [5] | 0.450 [0.568] | 0.542 [0.628] | 1.963 [2.761] | 1.013 [2.007] |

**PD-L1 cohort (M = 1, best-of-five; prevalence 0.351)**

| bank | matched E | matched | matched AP | oracle best AP | balanced matched E | pooled E@50 |
|---|---|---|---|---|---|---|
| Q0 (untrained) | 1.989 (0.220) | 1.00 | 0.539 | 0.564 | 2.005 | 1.555 |
| DINA + LASSO, Max | 1.996 (0.117) | 1.00 | 0.574 | 0.592 | 2.005 | 1.355 |
| DINA + LASSO, LME 0.05 | 2.019 (0.116) | 1.00 | 0.566 | 0.589 | 2.024 | 1.282 |
| DINA, lambda = 0, Max | 1.887 (0.292) | 1.00 | 0.551 | 0.566 | 1.884 | 1.524 |
| DINA, lambda = 0, LME 0.05 | 1.758 (0.223) | 1.00 | 0.521 | 0.553 | 1.783 | 1.271 |
| Production Method 10 | 1.956 (0.496) | 1.00 | 0.530 | 0.594 | 2.002 | 1.149 |
| null: random chunks | 1.194 [1.453] | 0.97 | 0.344 [0.364] | 0.358 [0.366] | 1.186 [1.454] | 1.004 [1.308] |
| null: isotropic directions | 1.217 [2.208] | 0.77 | 0.355 [0.564] | 0.449 [0.568] | 1.229 [2.209] | 0.713 [1.744] |
| null: random training centroids | 2.286 [2.905] | 0.99 | 0.610 [0.756] | 0.636 [0.756] | 2.284 [2.850] | 1.827 [2.660] |

**Runs above the fold-matched null's 95th percentile: matched macro E / assigned macro AP**

| bank | five-mod: random chunks | isotropic | centroids | PD-L1: random chunks | isotropic | centroids |
|---|---|---|---|---|---|---|
| Q0 | 16 / 21 of 25 | 3 / 15 | 0 / 0 | 23 / 25 | 7 / 6 | 0 / 0 |
| DINA + LASSO, Max | 17 / 21 | 2 / 10 | 0 / 0 | 24 / 25 | 5 / 15 | 0 / 0 |
| DINA + LASSO, LME 0.05 | 15 / 20 | 3 / 10 | 0 / 0 | 23 / 25 | 7 / 14 | 0 / 0 |
| DINA, lambda = 0, Max | 15 / 21 | 3 / 12 | 0 / 0 | 23 / 25 | 6 / 9 | 0 / 0 |
| DINA, lambda = 0, LME 0.05 | 14 / 22 | 2 / 8 | 0 / 0 | 22 / 25 | 2 / 5 | 0 / 0 |
| Production Method 10 | 4 / 4 of 5 | 1 / 2 | 0 / 0 | 4 / 5 | 1 / 2 | 0 / 0 |

**Paired with Q0 (same fold and repeat; fold-level 95% t-interval, 4 df)**

| comparison | five-mod matched macro E | five-mod assigned macro AP | PD-L1 matched E | PD-L1 matched AP |
|---|---|---|---|---|
| DINA + LASSO, Max (all) | -0.058 [-0.177, +0.061] | -0.006 [-0.018, +0.007] | +0.007 [-0.325, +0.339] | +0.035 [-0.042, +0.112] |
| DINA + LASSO, LME (all) | -0.070 [-0.174, +0.034] | -0.011 [-0.031, +0.008] | +0.030 [-0.326, +0.385] | +0.027 [-0.058, +0.112] |
| DINA, lambda = 0, Max | -0.071 [-0.205, +0.063] | -0.010 [-0.034, +0.015] | -0.103 [-0.331, +0.126] | +0.012 [-0.027, +0.051] |
| DINA, lambda = 0, LME | -0.101 [-0.237, +0.035] | -0.022 [-0.044, -0.000] | -0.231 [-0.487, +0.025] | -0.018 [-0.086, +0.049] |
| Production Method 10 (repeat 0) | +0.016 [-1.011, +1.043] | -0.025 [-0.137, +0.088] | +0.201 [-0.456, +0.858] | +0.048 [-0.059, +0.155] |

**Five-modifier, per modifier: fraction of runs matched / mean matched E (unmatched = 0) / mean best-query E (oracle)**

| bank | histology | EGFR | NLR | brain mets | hemoglobin |
|---|---|---|---|---|---|
| Q0 | 1.00 / 1.50 / 1.54 | 0.72 / 1.94 / 2.20 | 0.32 / 0.85 / 1.28 | 0.92 / 2.11 / 2.22 | 0.68 / 0.85 / 1.34 |
| DINA + LASSO, Max | 0.92 / 1.36 / 1.52 | 0.76 / 2.00 / 2.19 | 0.20 / 0.47 / 0.98 | 0.88 / 2.02 / 2.12 | 0.80 / 1.12 / 1.41 |
| DINA, lambda = 0, Max | 1.00 / 1.47 / 1.51 | 0.72 / 1.93 / 2.20 | 0.36 / 0.62 / 1.13 | 0.96 / 2.04 / 2.10 | 0.60 / 0.83 / 1.29 |
| Production Method 10 | 1.00 / 1.46 / 1.57 | 0.60 / 1.41 / 1.78 | 0.40 / 1.37 / 1.70 | 1.00 / 2.35 / 2.35 | 0.40 / 0.50 / 1.67 |
| null: random chunks | 0.77 / 0.85 / 1.12 | 0.85 / 1.07 / 1.25 | 0.89 / 1.28 / 1.42 | 0.82 / 0.99 / 1.21 | 0.82 / 1.04 / 1.26 |
| null: random training centroids | 0.93 / 1.39 / 1.53 | 0.75 / 2.04 / 2.45 | 0.77 / 3.03 / 3.35 | 0.90 / 1.95 / 2.21 | 0.75 / 1.41 / 2.47 |

LME arms are in `summary_tables.md`; they look like their Max counterparts.

**Selected-only DINA + LASSO banks.** Max: 25/25 empty in both cohorts. LME 0.05: 19/25 empty
(five-modifier) and 23/25 (PD-L1).
- Over all runs, with empty banks counted as zero: five-modifier LME matched macro E 0.075,
  assigned macro AP 0.031.
- The six non-empty five-modifier banks (one query each) reached matched macro E 0.31.
- The two non-empty PD-L1 banks matched nothing (E < 1).

## Reading

- **The embedding space holds modifier-specific structure; the DINA objective does not find it.**
  This holds both when the DINA score ranks the initial pool and when DINA gradients train the
  queries. An unsupervised random draw from the same k-means pool retrieves more distinct,
  more specific modifier evidence. NLR is where the difference is largest.
- **Pooled retrieval hides what individual queries find.** For any future retrieval comparison,
  use the query-wise matched enrichment against the three nulls, not pooled P@50.
- **This supports the plan's move to direct concept extraction (Method A).** It argues against
  further DINA-driven query learning. If embedding retrieval is kept as an evidence source,
  unsupervised pool coverage is the stronger baseline to beat.

## Caveats

- **Labels mark explicit mentions (regex v2).** Enrichment ceilings differ by modifier, so
  matched macro E weights rare modifiers (NLR) heavily. Assigned macro AP narrows the centroid
  null's lead over Q0 (0.450 vs 0.424) but does not reverse it.
- **The five folds share training patients.** Fold intervals are descriptive.
- **The null distributions are conditional algorithmic baselines** on fixed folds, not
  confidence intervals.
- **Matching uses the labels.** It is an evaluation-only oracle, applied identically to real and
  null banks.
- **The centroid null used CPU k-means with fresh seeds; Q0 came from GPU pools.** The earlier
  report found CPU and GPU Q0 similar (best-match cosine 0.94–0.95), but this comparison is not
  paired.
- **Q0 is taken from `results_primary`.** The no-LASSO directory's Q0 differs by at most 4.2e-4
  (five-modifier) and 2.2e-8 (PD-L1).
- **Production Method 10 has one bank per fold**, paired with repeat 0.

## Provenance and checks

- **Order of operations:** every input was hashed first: 184 files per cohort (parameters,
  stored rankings, summaries, production banks, embedding cache, split file). Then every
  ranking was rebuilt and hashed, real and null (`frozen_rankings.csv`; real-bank scores in
  `frozen_scores/`). Only then was `chunk_labels.parquet` hashed and read.
  - Record: `per_cohort/<cohort>/frozen_hashes.json`, `run_record.json` (code sha256, git
    `f84372d`).
- **Rebuilt rankings match the stored GPU rankings:** 278/278 lists have the same held-out chunk
  set.
  - Max |cosine difference| 5.4e-7; responsible-query agreement ≥ 0.9999.
  - Pooled top-50 Jaccard ≥ 0.961, with the shortfall from float ties.
  - Stored per-query top-50 lists match exactly (100/100).
- **Pooled metrics reproduce `REPORT.md`:** five-modifier Q0 0.750 / P@50 0.966; PD-L1 Q0 1.555.
- **A rerun reproduced all 6,360 bank summaries exactly.**

## Files

Code and tests are in this folder (`query_metrics.py`, `reevaluate.py`, `paired_comparison.py`,
`plot_heatmaps.py`, `test_metric_reevaluation.py`). Outputs are in
`artifacts/method10_metric_reevaluation/`:

- `query_modifier_enrichment.csv`: E, P@50, and balanced E per query × modifier, real banks.
- `query_modifier_ap.csv`: AP and AP lift per query × modifier.
- `query_modifier_assignment.csv`: matched query per modifier, with oracle best E and AP.
- `random_baseline_summary.csv`: null distributions per fold and pooled over folds.
- `bank_summary.csv` (every real and null bank), `bank_vs_null.csv`, `paired_vs_q0.csv`,
  `query_dominant.csv`, `reproduction_check.csv`, `summary_tables.md`.
- `heatmaps/heatmap_<cohort>_<bank>.png`: 6 banks × 2 cohorts. Color is log2 E; outlined cells
  are matched pairs.

```bash
PY=/med_onc/Uno/Meng/onc-causal-inference/.claude/worktrees/intelligent-chaum-8de4b5/.venv/bin/python
D=experiments/method10_chunk_retrieval_ablation/metric_reevaluation
PYTHONPATH=. $PY $D/reevaluate.py run --cohort five_conf_five_mod   # ~10 min on CPU; same for one_conf_one_mod
PYTHONPATH=. $PY $D/reevaluate.py combine
$PY $D/paired_comparison.py --out-dir artifacts/method10_metric_reevaluation
/usr/local/bin/python3 $D/plot_heatmaps.py --out-dir artifacts/method10_metric_reevaluation   # needs matplotlib
PYTHONPATH=. $PY -m pytest -q -p no:anyio $D
```
