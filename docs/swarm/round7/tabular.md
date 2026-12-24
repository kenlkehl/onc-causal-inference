# Sparse propensity adjustment for baseline measurements

24 December 2026 · Public synthetic development in a snapshot based on `c498b3b8`

**Keep the option off by default.** The assignment model helped on some interaction problems. Independent validation still accepted false effects on several nulls. Improved assignment prediction alone cannot certify adjustment.

In 16 paired full V3.5 studies the added propensity model reduced average treatment effect error for a curved null and a mixed continuous effect. It slightly increased error for a binary effect. Both methods reported variation and missed zero with their intervals on all four adverse oscillatory nulls. A shared forest configuration error affected every run. The [recorded predictions](tabular_predictions.tar.gz) and [exact source files](tabular_source.tar.gz) preserve the comparison before any repair.

## Why investigate assignment?

The [prior study](noise_theory.md) showed that held-out factual and residual losses can both improve for a false effect. Let e and m denote the true propensity and observed conditional outcome mean, q and u their fitted values, and t the conditional treatment effect. Under conditional exchangeability the conditional target of residual least squares is

    [e(1−e)t + (e−q)(m−u)] / [e(1−e) + (e−q)²].

With t zero the product of nuisance errors can still vary predictably across patients. Improving one nuisance can help. The formula describes ordinary residual least squares. The sparse effect learner makes further adjustments that can change its target. With unmeasured confounding the identity itself can fail.

The existing pair spline uses marginal evidence to narrow its pair search to at most 32 columns. Two variables that matter only through their product can disappear at this step. The proposed [assignment model](../../../oci/swarm_pipeline/sparse_propensity.py) screens products directly using the existing [dictionary](../../../oci/swarm_pipeline/sparse_score.py) and [adaptive regression](../../../oci/swarm_pipeline/sparse_prior.py).

1. Use only raw baseline measurements and assignment on the exact training complement. Subtract each column's observed training mean, replace missing deviations with zero, divide by the training root mean square deviation and clip at six standard deviations. Add centered indicators for missingness that varies in training. Ignore constant measurements.
2. Center treatment at the training proportion. Use the existing score dictionary with unit weights for the intercept. Keep its budgets of 384 main terms and 96 products, its tie rule and the prior penalty for the complete eligible dictionary. Include squares. Wider inputs can still lose pure interactions to marginal screening.
3. Fit the centered design using the existing sparse Gaussian working regression. For a training proportion p and an estimated deviation d centered on the training rows, predict the inverse logit of logit(p) + d / [p(1−p)]. This matches the probability and its first derivative at d = 0. Constrain p to [.0001, .9999] and probabilities to [.000001, .999999]. Use the constrained proportion alone with fewer than 24 training rows, a single arm or no usable terms.
4. With `use_sparse_propensity=True` and manual measurements available, add `e_sparse_propensity` to the main V3.5 propensity library. Fit it on each inner complement, each single-fold or two-fold subfit and the full outer training fold. The existing simplexes, calibration, arm models, support rules and outer acceptance rule retain their original algorithms. They can respond to changed propensity estimates. The deepest small-model library remains unchanged. See the [integration patch](tabular_integration.patch) and [focused tests](../../../tests/test_round7_sparse_propensity.py).

The option is independent of text availability. There is no scenario, seed, dimension-based model choice, semantic feature lookup or outcome input to this candidate. The fitted q can still depend on training outcomes through other library members. The simple probability link may be inadequate under extreme imbalance. Numeric coding of multicategory variables can impose an arbitrary order.

## Paired full V3.5 check

The [fixed plan](tabular_plan.md) gives all four new scenarios, the common settings and the pre-fit [roster](tabular_pipeline_roster.csv). The [driver](tabular_pipeline.py) ran the base and q versions with the sparse prior effect learner active in both. These fits use the isolated starting code and the assignment patch. They exclude parallel method changes, new support screens and multimodal inputs.

All 32 fits completed once, passed prediction validation and released estimates. Neither method flagged any of its 4,480 eligible query rows. The number of context propensity clips was 0 → 29 out of 13,440 rows per method. The [paired results](tabular_pipeline_results.csv) retain every draw. The table shows base → added propensity. RMSE of q uses held-out context predictions. ATE and conditional errors use the original outcome scale. PEHE is the root mean squared error of query treatment effects. Hits and openings count draws out of four for each method.

| Scenario | RMSE of q | ATE absolute error | Interval width | Hits | Open | PEHE | Centered PEHE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Curved null | .199 → .089 | .237 → .102 | .521 → .628 | 2 → 4 | 1 → 0 | .250 → .102 | .048 → .000 |
| Mixed effect | .189 → .096 | .282 → .092 | .354 → .675 | 1 → 4 | 4 → 4 | .626 → .482 | .497 → .464 |
| Oscillatory null | .191 → .190 | .432 → .433 | .432 → .431 | 0 → 0 | 4 → 4 | .527 → .530 | .271 → .273 |
| Binary effect | .141 → .113 | .027 → .033 | .151 → .159 | 4 → 4 | 4 → 4 | .135 → .143 | .131 → .140 |

In table order, the paired standard errors of the changes in absolute ATE error were .093, .116, .0008 and .004. For PEHE they were .101, .095, .002 and .009. The added candidate's mean propensity weights were .978, .945, .535 and .602. A substantial weight on the oscillatory example did not recover the missing function.

- The curved and mixed ATE means reflect a few large improvements. Absolute ATE error decreased on 2/4 curved draws and 3/4 mixed draws. It decreased on 0/4 oscillatory and 1/4 binary draws. No interval hit was lost. The mixed case gained three hits while its mean interval width nearly doubled.
- On the two heterogeneous cases both methods beat their own flat population estimates on all 8/8 draws. Mean flat PEHE for the mixed case was 1.024 → .963. For binary it was .291 → .291. Lower binary propensity error coincided with increased error in both predicted outcome arms.
- Neither method gave a reliable null result on the oscillatory case despite measured confounding and adequate treatment support. The pooled count of false openings across the two null cases was 5/8 → 4/8. Four draws per mechanism cannot establish nominal coverage or general safety.

**Shared causal forest failure.** Each fit recorded 50 `causal_forest` fallbacks due to `ValueError`, totaling 1,600. The pipeline supplies zero predictions for that candidate when this occurs. With the default `cf_trees=100` the existing signed-forest calculation requests 25 trees in a training subfit and 50 at refit. EconML 0.16.0 enables inference by default and requires the tree count to be divisible by `subforest_size=4`. The [independent reproducer](tabular_forest_check.py) triggered that exact error at both 256 rows by 8 columns and 640 by 24. Holding each input fixed, disabling inference or using 28 and 52 trees with inference produced finite values. The installed library and sample sizes were sufficient. No completed fit was altered or rerun. A repaired estimator requires a separate comparison.

The archive preserves all 32 unrounded prediction records and their start markers. I checked each receipt, recomputed losses and interval hits, and reproduced the complete CSV byte for byte from the archive. The [source archive](tabular_source.tar.gz) contains the seven files covered by the source fingerprint including the patched V3.5 file and driver. Other imports come from the starting revision. This is an audit trail for the isolated synthetic check, with no independent certification.

## Standalone check of the final assignment model

The [simulation](tabular.py) used 512 training observations, 640 independent validation observations and 512 independent query observations. Twelve fresh synthetic scenarios and one published generic example each have 16 new draws numbered 4700–4715 with 224 measurements. The table shows base → added assignment model on the same samples. The AIPW column is mean absolute error of a validation augmented inverse-probability estimate. The last column gives the paired standard error of the change in gated error across the 16 draws. The [draws](tabular_plain.csv) and [paired summary](tabular_plain_results.csv) also retain the sign of AIPW error, query spread, the arm and marginal outcome errors, clipping, weight and opening changes.

| Scenario | Propensity RMSE | AIPW | Open / 16 | Gated centered error | Paired SE |
|---|---:|---:|---:|---:|---:|
| Additive null | .081 → .081 | .076 → .067 | 1 → 1 | .003 → .003 | <.001 |
| Randomized noise null | .066 → .044 | .252 → .244 | 0 → 0 | .000 → .000 | .000 |
| Smooth interaction null | .209 → .104 | .277 → .153 | 15 → 11 | .294 → .191 | .034 |
| Shifted threshold null | .268 → .246 | .554 → .473 | 16 → 16 | 1.441 → 1.369 | .040 |
| Sparse effect | .166 → .113 | .265 → .202 | 16 → 16 | .389 → .393 | .008 |
| Dense effect | .171 → .129 | .347 → .239 | 16 → 16 | .749 → .753 | .003 |
| High-noise effect | .171 → .133 | .440 → .386 | 5 → 6 | .892 → .891 | .002 |
| Dense assignment | .136 → .136 | .133 → .142 | 16 → 16 | .302 → .303 | .001 |
| Binary null | .224 → .103 | .085 → .044 | 7 → 2 | .024 → .007 | .008 |
| Binary effect | .229 → .104 | .084 → .063 | 16 → 16 | .108 → .101 | .004 |
| Three-way null | .324 → .321 | .827 → .830 | 16 → 16 | 1.534 → 1.533 | .001 |
| Unmeasured confounder | .065 → .034 | .835 → .845 | 16 → 16 | 1.566 → 1.566 | .001 |
| Public aligned null | .309 → .224 | .115 → .146 | 16 → 16 | .865 → .697 | .034 |

The smooth interaction and binary nulls lost four and five false openings respectively. The high-noise effect gained one opening. All other paired decisions were unchanged. The unmeasured case compares fitted q with the true assignment probability given the measured information. Its poor treatment estimates survive even when that probability is learned well. The recorded product of nuisance errors has no causal bias interpretation there.

The baseline assignment library is the existing block logistic regression, pair spline with relevance screening and a screened logistic regression in the spirit of the public sparse pilot. Outcome candidates are the existing arm-specific pair spline and a screened pooled regression with a signed treatment term. The [existing simplex optimizer](../../../oci/swarm_pipeline/unified_v3.py) learns weights for assignment and for each arm. Changing q can change the marginal prediction u even when arm predictions are unchanged.

For each of three training folds the other two fit the candidates, with each of those two predicting the other to learn the weights. For validation and queries the fit uses all training rows with weights learned from their three-fold predictions. This diagnostic clips q to [.015, .985]. It uses the sparse prior effect learner alone. The [public gate calculation](../../../scripts/swarm/round7_noise_theory.py) fixes the fitted arm midpoint and a known zero population contrast. Every component scenario has zero population contrast, including the binary risk difference with an independent symmetric modifier. The grid, factual and unweighted residual loss requirements, Student margin, arm veto and positive-amplitude acceptance rule are unchanged. Query outcomes are unused.

An opening is any positive amplitude. Gated centered error is the standard deviation across query rows of predicted minus true conditional effects. With a closed gate it equals the true effect standard deviation. The standalone library omits several full-pipeline experts, Platt calibration, targeting, support checks, the learned population contrast and other fitted stages. The separate AIPW check cannot establish full-estimator performance or coverage.

## Development choices and discarded variants

I knew the public sign-product failure before choosing the first representation. All comparisons are exposed development evidence. The [protocol](protocol.md) and [information boundaries](firewall.md) governed the work. There were no private cases, historical benchmark fits or probe samples. The [prototype](tabular_models.py) tried a training-median split for every measurement with more than two observed values, doubling the main budget to accommodate the extra columns. Its assignment model used the response link above. It also tried a pooled outcome model with a separate intercept in each arm, common slopes, and within-arm centering of both response and retained columns. The two changes were evaluated separately and together.

- The [initial run](tabular_initial.csv) used draws 3120 and 3121 for four wide cases, eight paired inputs and 32 method records. I then added input validation, a constant-group binary fallback and three output fields for individual arm error and propensity clipping.
- The [four-way panel](tabular_draws.csv) used 32 draws numbered 3300–3331 for all 13 cases at 24 and 224 columns. These 832 study-width inputs yield 3,328 method records. Adding 200 noise columns leaves clinical variables, treatment and outcome unchanged. Query patients are also paired across widths. The [summary](tabular_results.csv) gives every comparison. Draws overlap across widths and methods. The seed sequence for new samples contains 91007, the scenario index and draw. A separate stream adds noise columns. Fold assignments use 39581 and the draw. The public aligned case uses its published generator and fresh draw numbers.
- At 224 columns the smooth interaction null opened 32, 10, 32 and 11 times out of 32 for the base, assignment, outcome and combined variants respectively. At 24 columns these counts were 25, 12, 26 and 14. The pooled outcome candidate helped the validation AIPW check on wide sparse effects, with absolute error .343, .258, .098 and .081 in the same order. The gated effect errors were .427, .430, .430 and .430. I left the pooled candidate out of the final comparison to isolate assignment and because it did not resolve the joint-omission problem.
- A [direct representation check](tabular_checks.py) removed median contrasts and their products from the unstacked candidate with all else fixed. The [448 records](tabular_ablation.csv) cover seven cases at 224 columns with draws 4300–4331. Propensity RMSE without → with the splits was .094 → .094 for the smooth null, .247 → .246 at shifted thresholds, .106 → .114 for sparse effects, .161 → .164 for dense assignment, .103 → .100 for the binary null and .321 → .321 for the three-way null. The large advantage, .223 → .104, was on the already exposed aligned example. I removed those splits to avoid relying on this match. The final model restores the existing 384-main limit and adds no outcome candidate. The [prototype checks](test_tabular_models.py) verify direct numerical agreement with the unsplit comparison on complete input of the tested width.
- The final component check above has 208 paired inputs and 416 method records. The adverse nulls remain in the record. An additional standalone comparison with trees and calibration was considered, then superseded by the full V3.5 panel.

Across these fixed scenarios, paired standard errors measure variability across independent draws. They cannot quantify transport to different causal structures or establish clinical safety.

## Checks and reproduction

On a fresh sparse draw numbered 4200, changing all assignments and outcomes of a held fold left that fold's nested nuisance predictions exactly equal. On continuous and binary draws numbered 4201 and 4202, treatment reversal and outcome reflection changed the sign-adjusted AIPW and error or gate statistics of the four prototype variants by at most 1.3 × 10⁻¹⁵. These checks exercise the standalone diagnostic. The final propensity unit tests separately check assignment reversal, row and column order, affine feature coding, missing values, tied budgets, individual queries, omitted fold labels, degenerate inputs and the default setting.

All 29 focused checks passed, covering nine final assignment tests, ten exploratory model tests and ten existing sparse prior tests. Replaying the first input of each component experiment reproduced the recorded metrics. A mock runner rejected duplicate launches, incomplete records and altered settings. The integration patch reproduced the tested pipeline file byte for byte. The new module passed type checking. The pipeline file has 96 type errors with the local mypy configuration. Checking the unchanged starting file gave the same messages on the same source statements after adjusting line references.

For the historical experiment, use a **disposable clean export of `c498b3b8`**. This is the revision whose estimator matches the source immediately before the [integration patch](tabular_integration.patch). The initial instructions named `ab45964c`, which lacks imported phrase modules. The seven-file archive alone suffices to score stored predictions on that earlier revision, but a new estimator import fails there. The coordinator confirmed that the corrected procedure restores every Python file under `oci/` byte for byte.

Copy the files named `tabular*` and `test_tabular_models.py` into `docs/swarm/round7`, [the test](../../../tests/test_round7_sparse_propensity.py) into `tests` and [the component driver](../../../scripts/swarm/round7_noise_theory.py) into `scripts/swarm`. Copy from the Round 7 estimator lock. The [source checksum](tabular_source.sha256) and [prediction checksum](tabular_predictions.sha256) apply to the archived version. Extract the source only in the disposable export. It restores the tested integration directly, including the earlier version of the assignment module. The source in the final pipeline has additional shared fixes.

The recorded environment used Python 3.13.7, NumPy 2.3.5, SciPy 1.15.3, scikit-learn 1.6.1, EconML 0.16.0, LightGBM 4.7.0 and Torch 2.13.0. Run from the project root with fresh output paths. The initial file predates the three additional fields. The full-panel driver uses an exclusive start marker per method and checks the estimator, plan, driver and input digests. It saves full numerical predictions and diagnostics before scoring.

```bash
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
docs=docs/swarm/round7
(cd "$docs" && sha256sum -c tabular_source.sha256 && sha256sum -c tabular_predictions.sha256)
tar -xzf "$docs/tabular_source.tar.gz"
~/thisenv/bin/python "$docs/tabular_pipeline.py" replay --prepare
cmp replay/roster.csv "$docs/tabular_pipeline_roster.csv"
tar -xzf "$docs/tabular_predictions.tar.gz" -C replay
~/thisenv/bin/python "$docs/tabular_pipeline.py" replay --score replay.csv
cmp replay.csv "$docs/tabular_pipeline_results.csv"
```

For component reproduction and a fresh pipeline fit, retain the same environment. A new fit has its own durations and receipt hashes.

```bash
~/thisenv/bin/python -m pytest -q tests/test_round7_sparse_propensity.py \
    docs/swarm/round7/test_tabular_models.py tests/test_round7_sparse_prior.py
~/thisenv/bin/python docs/swarm/round7/tabular_forest_check.py
~/thisenv/bin/python docs/swarm/round7/tabular.py --cases public_aligned smooth_null sparse binary_effect \
    --draws 2 --start 3120 --extra 200 --out initial.csv
~/thisenv/bin/python docs/swarm/round7/tabular.py --draws 32 --start 3300 --out prototype.csv
~/thisenv/bin/python docs/swarm/round7/tabular_summary.py prototype.csv prototype_summary.csv
~/thisenv/bin/python docs/swarm/round7/tabular_checks.py --out ablation.csv
~/thisenv/bin/python docs/swarm/round7/tabular.py --plain --start 4700 --draws 16 --extra 200 --out plain.csv
~/thisenv/bin/python docs/swarm/round7/tabular_summary.py --plain plain.csv plain_summary.csv
~/thisenv/bin/python docs/swarm/round7/tabular_pipeline.py panel --prepare
~/thisenv/bin/python docs/swarm/round7/tabular_pipeline.py panel --fit {0..15}
~/thisenv/bin/python docs/swarm/round7/tabular_pipeline.py panel --score full_results.csv
```
