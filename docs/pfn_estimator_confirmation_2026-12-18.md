# Locked comparison of patient response estimators

December 18, 2026 · Written before scoring the new populations

## What counts as progress

A useful model needs accurate expected outcomes under **each** treatment, a reliable average difference in the patients being scored, and useful differences in benefit between patients. Predicting the correct average for every patient gives no evidence of personalization. A model can also get a difference right while getting both component risks wrong.

Use this comparison once the model, code and input definitions are fixed. The machine-readable manifest contains the hashes of the selected bundle, active estimation code, comparison weights and independent study generators. Negative block numbers are for software testing on separate data. Report any later changes and additional experiments separately. Outcomes and estimates from this comparison must never update the tested weights.

## Inputs and separation

Each estimator sees the patient's pretreatment observations. A context patient also supplies one treatment and the corresponding observed outcome. Survival studies provide the event indicator and horizon. The estimator knows which columns belong to a dense embedding, when supplied. It cannot see the data source, generation rule, true treatment probability, omitted facts, simulated treatment effects, counterfactual outcomes or the responses of new patients. Both arms must be present. The study must support the survival horizon within both arms for the new estimator to report RMST.

The older tabular PFN learned directly from simulated truth in earlier work. It is a historical reference. The new cross-study estimator was fitted from factual outcomes using [the randomized scoring design](pfn_estimator_training_2026-12-18.md). Truth in the development set was used to diagnose failure modes and select designs. Both the generating code and patients in this final transfer exercise are separate from training. The repository's sealed benchmark remains untouched.

## New response mechanisms

The [independent generator](../scripts/estimator_lab/external.py) draws 48 separate patient populations. Cross four combinations of context size and observed width, three kinds of latent variables, two assignment mechanisms and two levels of vector quality.

| Patients in context | Columns |
|---:|---:|
| 1,280 | 64 |
| 2,048 | 500 |
| 5,000 | 96 |
| 20,000 | 64 |

An additional 384 patients per population form the prediction cohort. The underlying measurements are binary, ordinal with three levels, or continuous Gaussian. Five treatment laws per population have exactly zero effect, constant nonzero effect, or variation involving one, two or three characteristics. Construct varying surfaces by drawing random entries in a multidimensional table and subtracting the mean along every axis. For Gaussian traits, the table depends on quartile cells. In the population, averaging over any required coordinate removes that interaction. This property tests an important weakness of methods requiring marginal evidence. Some responsive characteristics can also affect assignment or prognosis.

Binary conditional risks are bounded directly on the probability scale. Baseline level, strength and sign of the effect, prognostic factors and assignment vary across studies. Continuous responses have skewed noise with covariate-dependent variance and varying natural units. Survival is a mixture of early events and longer survival, including a chance of living past the study horizon. The mixture can change with treatment, and both the shape of the component distributions and the pattern of follow-up can differ between arms. The restricted means are known by integration. The construction does not require proportional hazards.

The same study is evaluated twice. In the first observation condition the original measurements arrive in shuffled table columns. In the other, 32 measurements arrive as a dense vector, sometimes together with structured modifiers. An orthogonal rotation preserves information exactly in half these populations. In the others nonlinear distortion, measurement noise, absent vectors and missing table entries obscure it. Both conditions target the full patient's conditional means. Hence irreducible missing information and inferential error both enter the second score.

This yields 1,440 cases but only 48 independent populations. Separate results by outcome, observation condition, order, sample size and assignment. Show the complete null and constant-effect cases separately. For weak effects, an absolute error in natural units may be more informative than a percentage of the available heterogeneity.

## Previously unseen cancer populations

The [chart study](../scripts/estimator_lab/chart_check.py) uses six cancer families left out of the auxiliary training and development sets. Cervical cancer, glioma, kidney cancer, melanoma, prostate cancer and thyroid cancer are represented by one synthetic cohort each. All are drawn from the unsealed training partition. These cancers were held back for this experiment. The notes share the synthetic record generator and writers with training, which makes this an optimistic test of clinical transport.

For each cancer, score 512 new patients after seeing 4,096. Remove the fixed findings summary in every record. The study offers five levels of access to information.

* A fixed table of eight routinely available patient measurements.
* Text alone, including a test of the neural encoder before adding the vocabulary learned in this study.
* The same text paired with the eight measurements.
* Variants using only a random quarter of each patient's notes, and variants with the optional frozen language model and the complete history after summary removal.
* The full documented table as a reference for the information available to the simulator. This privileged comparator cannot count as a successful text model.

The [input program](../scripts/estimator_lab/chart_inputs.py) can read raw note text and measurement dates. It has no use for the documented table or simulated treatments and outcomes. The generator draws a null, a constant, a response involving a shared measurement, one new disease finding, a pair, a three-way combination across sources, a three-way combination of disease findings, and a pattern involving utilization and age. The prognostic and selection functions can depend on clinical facts outside the eight measurements. Each case is scored under both randomized and observational assignment. No fitted model receives the assignment regime or which features matter. There are 48 studies per cancer for each observation condition. Their estimates are dependent.

The largest limitation is how the synthetic notes were written. Even after summary removal, a fact can recur in exactly the wording specified in the simulator. Report the separate [new wording stress test](pfn_estimator_language_2026-12-18.md) alongside these results.

## Comparators

Apply the same factual input to each method on its declared subset.

* The selected estimator, its version without additional evidence shrinkage, a common treatment coefficient, an unadjusted group mean, a conservative interaction prior and residual regression.
* The previous nine-candidate mixture fitted on 12,288 simulated studies.
* Separate boosted outcome regressions, ridge residual regression, a constant difference, and the earlier sparse residual learner including pairs.
* The tabular transformer after the reference adaptation with seed 18460820, original head, loss and interaction screen. Use the 36 populations with up to 5,000 context patients. This keeps the GPU comparison within the context range of the adaptation experiment.

Reference fits in the chart experiment use the table, the default text representation and their combination. They receive the same text features as the selected estimator, which isolates the study model. All fitted estimators are evaluated on the same cases for a paired comparison. Count unsupported cases and warnings, and report sensitivity to convergence warnings.

## Analysis

For each study compare predictions with the true means for the same query patients. Compute a squared error for each treatment arm, the predicted difference and its average. Give each study equal weight before taking roots. Report binary errors in percentage points, continuous errors in the specified noise unit and RMST errors as a percentage of the study horizon. Signed bias in the average effect is distinct from the root mean squared error of the average across studies.

The gain from personalization is one minus the ratio of the mean squared **centered** effect error to the mean within-study variance of true effects. It is zero for a model assigning the same benefit to everyone. Negative values mean the model introduces harmful variation. Include false variation on null and constant-effect studies in pooled errors. For these cases alone show the predicted standard deviation in outcome units. Calibration in each arm includes the average error, within-study slope pooled by sums of squares and root mean squared error of up to ten equally sized predicted-risk groups with ties kept together.

Use paired resampling of entire populations for uncertainty, keeping all shared patients, measurements and laws together. Six cancer cohorts give little precision. Break out the individual cancer results. For a summary of error tradeoffs, use the geometric mean of ratios for four RMSEs, covering individualized and average effects and both treatment arms. Check calibration and false signals separately. No selection on the final score. These synthetic tests cannot establish exchangeability, adequate overlap, independent censoring or safety for real patients.

### Reading the calibration plots

For display, separately rank patients within each study by the prediction for arm 0, arm 1 or their difference. Divide each ranking into ten equal probability intervals. Split the mass of a tie uniformly over its interval and preserve its mean observed target, so all ten groups agree for a constant prediction. Each point compares the group's mean prediction with its mean true conditional outcome or treatment effect. Include versions centered on the corresponding study means. A slope or a plot of the pooled means can hide large errors in individual studies. For that reason report the root mean squared group discrepancy across studies and the per-arm summary errors above. The per-arm scalar calibration statistic keeps ties intact. The plot uses fractional ranks to make the study-level curves comparable.

Resample complete study populations 4,000 times. Report percentile intervals for the decile summaries, with the same resampled populations for each point on a curve. Interpret these as pointwise uncertainty about this synthetic design. Individual treatment recommendations require evidence beyond these population intervals.

### Extra development check of the synthetic documentation

The [sentence removal experiment](../scripts/estimator_lab/residual_notes.py) uses the six development cohorts. It discards sentences matching either wording requested for a disease finding, after removing each fixed findings summary. The model sees only the remaining note text and dates, with or without the routine table. Matching uses the writer's instruction sheet during preparation of the stress test. None of these strings, the counts of deleted material or their positions accompany the model inputs. The intervention can remove other content or leave indirect clues to what was deleted. It tests dependence on this particular writing specification. It does not assess transfer to real patient records.

## Prespecified supplement on spontaneous language

December 19, 2026 · Added before any scoring of the six reserved cancer cohorts or 48 independent populations

This is a secondary test prompted by a weakness identified on the development cases. A synthetic writer can repeat the exact phrase requested to express a finding. The writer's instructions may consequently make a feature far easier to discover than it would be in everyday clinical documentation. [The lexical experiment](pfn_estimator_local_terms_2026-12-19.md) describes the choice of 64 additional coordinates using two development cohorts. The primary estimators, populations and conditions above stay fixed.

For every chart study, score the selected model in three additional conditions. Each uses the same context patients, treatment assignments and responses, query patients, targets and horizon as the text-only condition.

| Condition | Input |
|---|---|
| `vocabulary` | All notes after removing the summary, plus the context vocabulary extension |
| `indirect` | Notes after also removing sentences that express either prescribed wording, using the primary text reader |
| `adapted` | The same shortened content as `indirect`, plus the context vocabulary extension |

The stress test uses the writer's instruction sheet only to construct the modified documents. Each reader receives text and dates. The extension is fitted on the 4,096 context patients in that condition. The columns for `indirect` are the initial columns of `adapted`. Nothing from another condition enters that fit. In particular, no access to the removed content is required to learn from indirect clues.

Compare `vocabulary` with `text` and `adapted` with `indirect` for the incremental value of discovery. Compare `indirect` with `text` and `adapted` with `vocabulary` for reliance on exact wording. Use the same paired analysis described above. Also report the diagnostic recoverability of each finding from the representation. Fit probes only after locking the clinical predictions. Count 864 additional applications of the selected study estimator, with six independent cancer clusters as before. Keep these results separate from the main comparisons.
