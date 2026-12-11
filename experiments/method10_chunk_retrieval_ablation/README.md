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
