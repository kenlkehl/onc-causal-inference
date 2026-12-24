# V3.5 auxiliary cross-fitting repair

24 December 2026 · Shared correction for both methods · Public synthetic checks only

## What failed

Hold the outer training set, covariates and all partitions fixed. Let `m` be an inner validation fold and `H` its training complement. The original inner predictions for `m` excluded its treatment and outcome labels. Within `H`, however, the Stage 5 training residuals could use a patient's labels twice.

For example, split `H` into `a` and `b`. Predictions on `a` came from models fitted on `b`. Their weights came from scoring predictions on `b` made by models trained on `a`. This returned labels from `a` to its own predictions. Related paths affected the treatment stack, Platt calibration, and the treatment weights used to score the arm models. Calibrating the Riesz weights on slices of a previously fitted prediction vector gave another path. Deeper residual fits used a shared outcome scale and fitted weights on their own training predictions.

On the public phrase fixture, adding 12 to the outcomes in inner fold 1 changed its Stage 5 arm predictions for `m = 0` by as much as 0.484 in original units. Reversing the assignments there changed its own propensity by as much as 0.0615. The initial predictions for the designated held-out fold 1 stayed unchanged. These are internal training effects. The probe found no corresponding access to outer validation labels.

## Fitting rule

The correction is internal to V3.5. It preserves the candidate libraries for the primary held-out fits, outcome definitions, factual residual formulas and final population targeting rule. A learned stack remains appropriate when its evaluation rows are disjoint from *all* fits that generated its training columns.

| Prediction or operation | Data used |
|---|---|
| Nuisances for inner validation fold `m` | Fit the original models and estimate their weights inside `H`. Preserve each pre-Platt validation prediction for the outer calibration comparison. |
| Auxiliary treatment and arm means on half `a` | Average base columns predicted from `b` with equal weights. Use clipping and any response transformation from the source alone. Reverse the roles for `b`. |
| Calibration evaluated on `a` | Use predictions cross-fitted entirely within `b` as training anchors. The evaluation anchor on `a` also comes from `b`. Apply the same split to both Riesz arms, with complemented probabilities for the control arm. |
| Residuals inside `b` | Fit the small library on each training half of `b`, estimating the continuous response scale there. Average the columns for its opposite half. Return to common units after prediction. Fitted weights can still be applied outside `b`. |
| Validation and query predictions | Refit using the outer training set and the existing loss, clipping, calibration, selection and targeting conventions. |

With three inner folds the other two folds already provide the required halves and the auxiliary fits use the full single-fold libraries. When there are two inner folds or at least four, the auxiliary propensity, arm means, Riesz calibration and nested effect fits use the existing two-way outcome partition, honoring supplied MIL splits. The original separate propensity partition still supplies the main treatment stack. The aligned auxiliary treatment blend reuses the small Stage 5 refits and includes applicable source-only phrase and MIL predictions. Phrase and sparse feature bases remain tied to the actual source and evaluation rows.

The treatment clip uses each source's arm counts and size. The Tan training loss retains its numerical guards without reapplying a prevalence floor calculated from the scored rows. The fitted Tan model can use its whole training complement's floor for external predictions. Training anchors and refits are cached by ordered source, evaluation rows and fit seed. The smallest splits use source means, with the pooled source mean if one arm is absent. A single available source arm can supply a common survival model. A singleton has no partner for internal cross-fitting and gets a neutral treatment anchor of 0.5. These fallbacks confer no evidence of support.

The full V3.5 high-dimensional propensity screen measures prognostic relevance after subtracting the training mean in each arm. The small auxiliary propensity fits now do the same for continuous outcomes before estimating the source's robust scale. This removes the contribution of a constant treatment shift to the screening signal. The outcome models retain their own training targets. Binary and restricted-time outcomes retain their previous auxiliary screening inputs.

## Continuous midpoint calibration

The previous map comparison trained each calibrator on slices of the full inner prediction vector. Models behind those slices could have seen `m`. The calibration response also used a contrast estimated with `m`.

For a comparison on `m`, use the same rows in `H` for the identity, linear and isotonic maps. The training predictor is the equal-weight mean of the nested midpoint columns, with the arm midpoint as the existing small-sample fallback. Keep the actual fitted midpoint stack for validation on `m`. Form both transformed responses as `Y − (A − 0.5) × ATE(H)`. Preserve raw values until fitting the local transformation on the training response. Convert each candidate's residuals back to the same working units before aggregating squared errors. The common scale changes the reported units without altering the comparison. Refit the winner on the outer training data as before.

## Consequences and limits

- Equal weighting avoids a further full training layer. A useful column can be diluted, and the auxiliary mixture can have different calibration from the fitted stack. The calibration comparison approximates performance of the final refit. Changes can propagate through the Riesz and arm weights, ATE, CATE, gate, intervals and warnings. No accuracy improvement is inferred.
- Isolation applies to pre-target predictions in original units, conditional on fixed fold assignments, covariates and fit availability. Recomputing stratified partitions after changing treatment can move other patients. Label-free transformations fitted on the outer training set can still use covariates from several inner folds. The protocol keeps MIL off.
- The observed treatment and outcome enter their own residuals. For RMST the observed follow-up and event indicator also enter the factual pseudo-outcome. Pooled targeting updates, working scales, mean precision normalization and fitted contrasts intentionally use the applicable training population. Post-target values and normalized scores need not be invariant to changes in that population.
- Learner-internal screens and tuning, candidate availability, sample-size branches, gate selection and attenuation still use their respective training sets. In particular the chosen midpoint map is fitted on all outer training rows and can change its own fitted values there. The selected map, selected penalty and full-stack training predictions have no recursive leave-one-out guarantee. Direct calls to the standalone Riesz helper without nested anchors retain legacy behavior.

## Verification

The original three-fold intervention with real nuisance learners now gives zero assignment perturbation and a maximum raw-scale outcome difference of `1.28e-15` after undoing the working transformation. The initial two targeting inputs remain exactly invariant on the designated held-out rows. Repeating the intervention on the first training half in the two-fold and five-fold cases gave zero assignment differences and maximum raw-scale outcome differences of `2.42e-15` and `2.36e-15`, respectively.

A second check used the real small models and Riesz routine with lightweight substitutes for the other heads. For two, three and five folds, the number of small propensity fits was 12, 9 and 30 respectively, with twice as many arm fits. A label change confined to a deeper held half changed its own predictions by at most `1.56e-15`. Reversing all assignments swapped the checked arm means exactly. Matching propensity inputs differed by at most `2.22e-16` under reversal. Fitted inner Riesz weights differed by up to `9.88e-12` with those recomputed inputs and exactly zero when both arms received identical inputs.

`tests/test_round7_auxiliary.py` uses independent synthetic rows, lightweight label-dependent base models and the actual stacking, targeting and calibration routines. It covers two, three and five inner folds, both directions of the split, continuous, binary and RMST examples, within-source splits, treatment reversal, affine recoding, clipping under changed prevalence, single-arm sources, local midpoint comparisons and the legacy path. The RMST fixture isolates data flow with a simple survival head. The stress test that removed an arm exposed an empty mean in the original reciprocal fit and led to the source-only fallback. A direct equality check against the decimal 0.005 was adjusted for one rounding unit. Comparisons of the actual Tan columns before and after perturbation still require exact equality.

The initial repair exposed a separate issue when small-model forecasts entered Riesz calibration. Adding `2.25 × A` to the continuous response on 120 synthetic rows left the treatment forecasts unchanged with one 90-column block. With two 45-column blocks, the screen reserved slots for prognostic variables. Both new regression tests initially failed. The maximum change in the nested treatment anchors was 0.0323 for two folds and 0.153 for three folds. In the real Riesz routine the corresponding inner weight differences reached 0.0336 and 0.00228. Centering within arms fixed both tests. With two, three and five folds, all checked propensity inputs and Riesz weights agreed exactly after either this shift or the recoding `7 − 2.5 × Y`.

All 33 new checks and six existing phrase and Riesz checks passed in the isolated development copy. A separate mechanical comparison against its saved original yielded exact agreement for 45 paired partial traces across V3.0 through V3.4, three fold counts and three outcome types. These checks stopped before deployment. They provide no benchmark performance evidence.
