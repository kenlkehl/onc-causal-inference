# Phrase adjustment in V3.5

**Keep this option experimental.** The development results below show that recurring statements and their products with structured measurements can recover confounding signal. They also show residual bias, especially in a smaller study with missing histories. The analysis informed model choices and cannot establish performance on new studies.

Use `UnifiedCausalPipelineV35(use_phrase_adjustment=True)`. The option defaults to false. When the training histories have no usable statements, the existing stack runs without the new candidates. Neural text, neural numeric, MIL and the kernel options keep their own settings. The new model calls no encoder.

## What reaches the estimator

The candidate `e_phrase` enters assignment stacking. The candidate `m_phrase` enters both outcome stacks for binary and continuous outcomes. In V3.5 these influence pre-target predictions, the assignment anchor for balancing, targeting, and the downstream heterogeneity calculations. For restricted mean survival time the new model estimates assignment alone. It receives neither follow-up times nor events. Existing support decisions, outcome models and the heterogeneity gate remain in place. Changes in nuisance estimates can still change their outputs.

The average weights appear under `prop_weights`, `outcome_arm0_weights` and `outcome_arm1_weights` in the prediction's `extra` field. A component improvement can disappear if the stack assigns little weight to that candidate.

### Representation

1. Parse pre-index rows independently from the same histories used by the current V3.5 featurizer, after any cadence stripping and unit normalization. Separate sentence membership from numeric magnitude. Group numeric mentions by adjacent words and summarize each series by mean, last value, change and standard deviation. The same summaries apply to structured series. Code manual columns with up to 12 observed training levels as nominal indicators ordered by membership.
2. Learn recurrent statement groups from the training patients. Use up to 512 variable statements. Cluster on absolute partial correlations from a ridge-regularized inverse correlation matrix, then use principal components within groups. Also check unused statements for a diffuse shared component. Keep up to 16 axes above a dimension-based noise threshold, skipping repeated eigenvalues without a unique direction. This helps preserve contrasts between statements with similar wording and different patterns of co-occurrence. The spectral threshold is a heuristic.
3. Keep up to 48 distinct training incidence patterns from each of six sources. These are complete statements, one-, two- and three-word phrases, statements on the most recent note day and statements repeated across days. Exclude the last two sources when cadence is disabled. Retain up to 24 numeric or structured series by coverage and up to 96 structured and numeric columns before appending the latent axes. After the component tests, the coordinator replaced input-order truncation above the latter cap with training assignment correlation. Ties at the cap are excluded together. If columns agree throughout training but differ for a query, that query receives their average. Extremely wide models can still miss a pure interaction.
4. Missing notes and records without matching statements on the retained factor axes receive zero factor scores. `phrase_factor_axes(..., return_known=True)` and the cached `fit_sentence_factors` return the train and evaluation matrices followed by their matched-row masks. The separate short-phrase model can recognize individual words even if a complete sentence has never appeared in training. This distinction matters when wording changes between sites. No learned map transfers a wholly unfamiliar vocabulary.

### Selection and isolation

Fit a ridge model, then score products on training residuals. Matrix multiplication evaluates all pairs within the capped representation. For example, entry `i,j` of `X.T @ (r[:, None] * X)` gives the numerator before centering. This avoids forming a patient-by-pair tensor. A pair can enter even when neither component has a marginal association. Keep up to 48 candidates per score and family before iterative selection. Screening thresholds grow with the number of terms. They offer no formal error-rate control.

The assignment fit uses baseline predictors and assignment only. The pooled outcome model carries forward assignment-selected terms and evaluates the sum of squared residual assignment and prognosis scores. It separately screens interactions with signed treatment using the product of the two residuals. A selected modifier brings its main effect into the outcome fit. The residuals used for these screens come from the training fit. They serve feature selection, with no claim of unbiased inference inside that fit. Higher hurdles for lexical products and signed terms reduce spurious heterogeneity. For continuous outcomes, scale the slope penalties by the pilot residual variance fraction, adjusted for design width and bounded between 0.1 and 1. The first training treatment indicator sets a computational orientation for exact reversal symmetry. Neither treatment direction nor proximity of an ATE to zero enters a fit criterion.

The [integration](../../../oci/swarm_pipeline/unified_v3.py) fits a fresh [phrase model](../../../oci/swarm_pipeline/phrase_adjustment.py) and [factor map](../../../oci/swarm_pipeline/phrase_factors.py) on each inner complement, each nested single fold or two-way split, and the full outer training complement. Reuse requires identical training and evaluation indices within an outer fold. This matters because the two-way inner assignment and outcome partitions can differ. A training complement with fewer than 30 rows, fewer than four patients in either arm, or no statements uses a smoothed assignment frequency and observed arm means. A missing arm uses the pooled mean. All vocabulary counts, scales, cutoffs and screens use the current training complement. Evaluation rows are transformed with that map, with fixed row-wise summation order at prediction.

## Development evidence

Starting source was `ab45964c`. We examined factual distributions for R4_01 and R5_01–08, development draw 0. Standalone fitting used only the six binary or continuous studies below, development draws 0 and 1. We also used generic synthetic checks. No retired evaluation split was refit. Clinical term dictionaries, site identifiers, generator parameters and true strata play no role in these models. The known simulation probabilities and arm means below enter scoring after prediction.

Each row measures **this component alone** on raw factual inputs. It uses five assignment-stratified folds with split seed 17, corresponding to estimator seed 0, and a 3% evaluation propensity clip. The pre-target arm error pools squared errors over both arms. The ATE uses the existing TMLE routine without the balancing stack. The experiment omits other candidates, calibration, stacking, encoder calls, support gates and query-effect evaluation. All values are in the original study units.

| Study | Draw | Propensity RMSE | Arm RMSE | TMLE ATE | Population ATE |
|---|---:|---:|---:|---:|---:|
| R4_01 | 0 | 0.1408 | 0.1412 | 0.0323 | 0.0000 |
| R4_01 | 1 | 0.1555 | 0.1626 | 0.0370 | 0.0000 |
| R5_01 | 0 | 0.1207 | 0.6401 | -0.0548 | 0.0000 |
| R5_01 | 1 | 0.1232 | 0.6949 | 0.1648 | 0.0000 |
| R5_02 | 0 | 0.1551 | 0.1530 | 0.0732 | 0.0000 |
| R5_02 | 1 | 0.1669 | 0.1510 | 0.0464 | 0.0000 |
| R5_06 | 0 | 0.0856 | 0.0945 | 0.0641 | 0.0578 |
| R5_06 | 1 | 0.0742 | 0.1275 | 0.1151 | 0.0578 |
| R5_07 | 0 | 0.1195 | 0.4906 | 0.3808 | 0.0726 |
| R5_07 | 1 | 0.0998 | 0.5071 | 0.1999 | 0.0726 |
| R5_08 | 0 | 0.0916 | 0.5196 | 0.4209 | 0.4256 |
| R5_08 | 1 | 0.0854 | 0.5083 | 0.3537 | 0.4256 |

On R5_02 draw 0 the exploratory assignment and pooled outcome models with rotated incidence factors and main effects alone gave an ATE near +0.22. Adding a product screen reduced that figure to about +0.09. We tried alternative grouping, score thresholds, signed interactions and continuous penalties on the exposed studies. These are exploratory comparisons with multiple model changes. The full estimator needs its own paired comparison.

The continuous penalty adjustment improved arm RMSE on all six continuous draws in this component experiment. ATE changes were mixed. On R5_07 draw 0, arm RMSE fell from 0.570 to 0.491 while the ATE shifted from +0.317 to +0.381 against truth +0.073. On R5_08 draw 0, arm RMSE moved from 0.521 to 0.520 and the ATE shifted from +0.399 to +0.421 against truth +0.426. We retained variance scaling for relative prediction quality and because a nearly noiseless numeric fixture exposed excessive shrinkage. The estimates still depend on observed information, overlap and approximation quality. High-dimensional inputs can lose signals at the vocabulary and structured-column caps. Rare concepts, nonrepeating free text and changed site vocabularies can evade the factors. Products can fit noise, and the assignment residual can remain associated with omitted prognosis.

## Verification

Run `python -m pytest -q tests/test_phrase_adjustment.py` under the repository environment. The [ten synthetic checks](../../../tests/test_phrase_adjustment.py) include pure products with zero marginal associations, signed modifiers, missing and unfamiliar text, exact query order and duplicate invariance, treatment reversal, negative outcome rescaling, categorical recoding, numeric and temporal inputs, and fixed-fold perturbations of treatment and outcome. The nested checks instrument each new fit, retain the real stacking and calibration code, replace the other candidate families with constant comparators and stop before targeting.

The standalone table is reproducible with the following Python from the repository root, with one thread each for OpenMP, BLAS and MKL, CPU execution and offline model access.

```python
import numpy as np
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5
from oci.swarm_pipeline.phrase_adjustment import prepare_phrase_inputs, fit_phrase_candidates
from oci.swarm_pipeline.unified_v3 import _honest_tmle_ate_and_ci, _swap_symmetric_folds

for key in ("r4_01", "r5_01", "r5_02", "r5_06", "r5_07", "r5_08"):
    ids, factory = (
        (r4.ADVERSARIAL_R4_LAW_IDS, r4._get_cached_r4_law)
        if key.startswith("r4")
        else (r5.ADVERSARIAL_R5_LAW_IDS, r5._get_cached_r5_law)
    )
    law = factory(ids[int(key[-2:]) - 1], "dev")
    for draw in (0, 1):
        study, truth = law.sample_draw(draw)
        assert law.law_id.startswith(key + "_") and truth.metadata["split"] == "dev"
        a, y = study.A_ctx.astype(float), study.Y_ctx
        x = prepare_phrase_inputs(study.histories_ctx, study.X_manual_ctx)
        folds = _swap_symmetric_folds(a, 5, seed=17)
        e, m0, m1 = np.full((3, len(a)), np.nan)
        for k in range(5):
            tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            fit = fit_phrase_candidates(
                x.take(tr), x.take(va), a[tr], y[tr], binary=study.outcome_type == "binary"
            )
            e[va], m0[va], m1[va] = fit.propensity, fit.mu0, fit.mu1
        e = np.clip(e, 0.03, 0.97)
        result = _honest_tmle_ate_and_ci(
            a, y, e, m0, m1, folds, outcome_type=study.outcome_type,
            eta_clip=0.03, post_clip_residual=True,
        )
        ref = truth.metadata
        er = np.sqrt(np.mean((e - ref["true_prop_ctx"]) ** 2))
        mr = np.sqrt(np.mean([
            (m0 - ref["true_y0_ctx"]) ** 2, (m1 - ref["true_y1_ctx"]) ** 2
        ]))
        print(key, draw, *np.round([er, mr, result["ate"], truth.ate_pop], 4))
```
