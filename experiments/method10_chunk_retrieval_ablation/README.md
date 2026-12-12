# Method 10: chunk-retrieval ablation

Protocol: `method10_chunk_retrieval_ablation_protocol.md` (this folder).

Source Stage 1 runs (read-only, referenced by path, not copied):
`/clin-ksg/onc-causal-inference/artifacts/research_all_evidence/`
For that layout, see `docs/artifacts_layout.md`.

Write outputs under `artifacts/` in this clone, which is gitignored.

Results: `REPORT.md` (this folder).

## Running

```bash
experiments/method10_chunk_retrieval_ablation/run_all.sh          # labels, nuisances, queries, evaluate
.venv/bin/python -m pytest -q -p no:anyio experiments/method10_chunk_retrieval_ablation
```

The query step ran on a GPU host that mounts the same filesystem, with a CUDA 12.8 torch venv
(`.venv-cu128`): `PY=.venv-cu128/bin/python QUERY_DEVICES="cuda:3" QUERY_JOBS=16 QUERY_THREADS=2
run_all.sh queries`. One process per cohort x outer fold x experiment runs all repeats. The post hoc
Q0-only diagnostic used `run_query_ablation.py --epochs 0` (outputs in `<cohort>/q0only_results/`
and `<cohort>/evaluation_q0only/`).

| Script | Step |
|---|---|
| `label_chunks.py` | Evaluation-only chunk labels L_ij, L_ijm (regex rules v2, frozen after a blind LLM audit) |
| `fit_nuisances.py` | Method 10's cross-fitted TF-IDF nuisance stacks per outer fold (`full`) and per query-inner subfold (`inner1..5`), same views, seeds, and splits as the source run |
| `run_query_ablation.py` | One cohort x outer fold x repeat: shared Q0, inner CV for lambda per arm, refit, held-out raw-cosine rankings |
| `evaluate.py` | Hashes all job outputs, then joins labels; metrics, paired bootstrap, `paired_comparison.md`, `study_config.json` |

Outputs: `artifacts/method10_chunk_retrieval_ablation/<cohort>/{chunk_labels.parquet, nuisances/, results_primary/, results_temperature/, evaluation/}`.

## Analysis decisions fixed before any retrieval result (2026-12-02)

- Cohorts: `five_conf_five_mod` is primary (five modifiers: histology, EGFR, NLR, brain metastases,
  hemoglobin); `one_conf_one_mod` (PD-L1) is the replication.
- Arms: Max (`max`) and Smooth-Max (`lme_0.05`) share Q0, splits, nuisances, epochs, and regularizers.
  T = 0.02 and 0.10 are fitted as extra arms on the same starts; T is compared and chosen only by
  inner-CV DINA loss (`lme_tuned`). Held-out label comparisons between temperatures are descriptive.
- Lambda grid: `null` (all beta_k = 0) and 1.0, 0.5, 0.25, 0.1, 0.03 x lambda_max(Q0); the lowest
  mean inner-CV DINA loss wins, ties within 1e-8 go to the sparser candidate.
- Empty-list policy: an empty selected-query list (no active query) scores 0 hits at every budget
  (denominator k); PR-AUC is undefined for it. Pairs are skipped only when an arm was not run.
- Repeats: 5 per outer fold (raised from 3 when the query jobs moved to a GPU, before any label
  metric was computed); they vary only the query-initialization seed (k-means pool), because
  the outer split and nuisances are fixed by the source run.
- Success rule (protocol sec. 8, operationalized): Smooth-Max is preferred only if, in the primary
  cohort, the paired P@50 difference (selected lists) is >= 0.05 with its patient-cluster bootstrap
  95% CI above 0 (amended 2026-12-02 21:05, before any primary result: and the fold-level t-interval
  over outer-fold mean differences also above 0, because the patient bootstrap holds the runs fixed
  and understates variation when empty lists drive a difference), or mean distinct-modifier coverage
  in the top 50 rises by >= 0.5; and Smooth-Max
  has no more zero-active runs than Max and its paired held-out DINA loss difference is not
  significantly positive. Otherwise Max is preferred. Downstream Stage II recovery is not run.

## Follow-up: DINA without LASSO, fixed before its runs (2026-12-11)

Question: was the failure of the DINA + LASSO query learner caused by the L1 gate (a query with
beta_k = 0 receives no DINA gradient), or does a patient-level DINA objective fail to teach chunk
retrieval at n = 800 even with nonzero coefficients?

- Arms (experiment `nolasso`, `results_nolasso/`): `l0-max` and `l0-lme_0.05`. Same code path as
  the primary study with the lambda grid set to {0}: an unpenalized exact beta step and the same
  AdamW query step, regularizers R(Q), drift cap, 120 epochs, Q0 seeds, outer folds, and
  nuisances. No selection by beta != 0; the "all" list (all five queries) is the retrieval list.
  Inner CV still runs (one candidate) and records inner-validation DINA loss against the
  constant-effect model.
- References: `init/all` (Q0, regenerated in each no-LASSO job and taken from `results_nolasso`),
  `max/all` and `lme_0.05/all` from the completed DINA + LASSO study (`results_primary`, earlier
  code version; its Q0 matches the new Q0 to float32 rounding), and `original_m10/all`.
- Diagnostics recorded per epoch: ||beta||_2 and per-query gradient norms of the DINA term and of
  the full objective; per fit: train, inner-validation, and held-out DINA loss minus the
  constant-effect loss; query drift. Each query's own top-50 held-out chunks are saved
  (`*_query_top.parquet`) for per-query identity and redundancy.
- Engineering pass first: one fold, one seed, both cohorts; checked without labels (finite
  losses, beta not exploding, nonzero DINA gradients, drift within the cap). Then 5 folds x 5 seeds.
- Primary metric: macro modifier enrichment in the top 50 (`macro_enrich@50`): for each modifier
  m, P@50_m divided by its held-out prevalence, averaged over modifiers with equal weight (macro
  recall@50 is proportional to it within a fold). For PD-L1 it equals lift@50. Secondary:
  macro recall@20/50/100, macro AP, per-modifier enrichment and AP, patient-balanced (one chunk per
  patient) macro enrichment@50, P@50, coverage@50, per-query identity and top-50 redundancy.
- Primary contrasts: `l0-max/all - init/all` and `l0-lme_0.05/all - init/all`, paired by outer fold
  and repeat, with the fold-level t-interval (4 df) as the uncertainty. Secondary (descriptive,
  same intervals): lambda = 0 vs the LASSO fit (`max/all`, `lme_0.05/all`), `l0-lme_0.05` vs `l0-max`.
- Go/no-go per lambda = 0 arm (decision principles, not calibrated tests):
  - gain in a cohort: macro_enrich@50 difference >= 0.10 with its fold-level CI above 0;
  - loss acceptable: mean held-out DINA loss minus constant-effect loss <= 0.002;
  - harm in a cohort: the difference's fold-level CI below 0, or excess held-out loss > 0.01 with
    its fold-level CI above 0;
  - **Promising** if one arm has gain and acceptable loss and no harm in both cohorts; **Harmful**
    if every arm has harm in at least one cohort; otherwise **Weak** (keep Q0 and production
    Method 10 as the baseline).
- Conditional diagnostic, only if neither arm is Promising: unpenalized beta on the frozen Q0
  (`--epochs 0 --lambda-fractions 0`, arms `q0l0-max`, `q0l0-lme_0.05`), descriptive only.
- Reproducibility check of the changed code: rerun one DINA + LASSO job (five-modifier, outer 1,
  seed 0) with the new code and compare it with the stored result.
- Labels stay out of fitting, initialization, selection, and stopping; they are joined only by
  `evaluate.py` after all job outputs are hashed.
