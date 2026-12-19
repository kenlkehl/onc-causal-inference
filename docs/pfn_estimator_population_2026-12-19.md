# Sample size and latent interactions in full clinical histories

This experiment asks whether another 16,384 observations help the model find treatment interactions in text. It also checks whether a change of coordinates alone affects the result. The cases are **development simulations** with familiar writers, using new mechanisms on six existing synthetic patient populations. No conclusion about actual clinical benefit follows from them.

## Comparison chosen before scoring

Select the [correlated reader](pfn_estimator_correlated_2026-12-19.md) that learns from factual randomized outcomes on other patients. Keep all its weights fixed. Recompute the shared features in FP32, learn the local vocabulary on 4,096 histories from the six cancers together and fix that vocabulary too. Allocate 20,480 people to the full context and 3,072 to the query sample. These are distinct people with the usual development histories and without the repeated structured summary. The smaller context is exactly the first 4,096 people of the larger one. Every study has the **same query patients** at both sizes.

For each comparison use four representations with the same observed assignments and outcomes.

| Representation | What the treatment learner receives |
|---|---|
| Notes | All 128 features learned from text and dates |
| Shared | The 64 shared coordinates alone |
| Rotated | The same 64 numbers multiplied by a fixed random orthogonal matrix, without telling the estimator which transformation was used |
| Structured comparison | The 70 recorded baseline variables in a random order, without names or roles |

The structured comparison includes all measurements used in the mechanisms. The learned reader gets no such table. A direction measured imperfectly in the notes can restrict the performance of an otherwise good estimator. Rotation is invertible. A loss after rotation measures how much this estimator depends on favorable coordinates even when all the information is present.

Use the frozen [cross-study ensemble](pfn_estimator_training_2026-12-18.md) and the five-update pilot trained on 3,584 studies with 512 separate studies for checkpoint selection. Both learn from one outcome per person per trial. Neither gets the mechanism or the simulated potential means. Compare centered treatment effect error, CATE error, average effect error, arm errors and calibration. All analysis draws on synthetic data.

## Generating the studies

Use indices 0 through 11 in the [design](../scripts/estimator_lab/pooled_studies.py). Draw 11 measurements at random among those complete in context with no value accounting for more than 83% of entries. Do this before considering how readable a measurement is. Vary the level and spread of the baseline mean. Include nonlinear one-, two- and three-variable predictors. Assign treatment by a biased coin or through a nonlinear selection model sharing some of these predictors. Use the same random uniforms for the pair.

For each design test the null, a constant nonzero difference and a product of one, two or three distinct measurements. Components are thresholds or smooth transformations and can be correlated. There can be smaller marginal effects. The difference is additive on the native outcome scale. Its sign, level and size vary. The amplitude of the varying term alternates between sampling ranges of 3.9–7.4 and 11–16.8 percentage points. Its realized SD depends on the measurements.

Binary observations are Bernoulli. Continuous outcomes have a new location and scale and heavy-tailed noise. For survival let $m$ be the arm's expected fraction of the chosen horizon. Generate survival through that horizon with probability $m^2$. Otherwise draw a failure fraction with distribution $\mathrm{Beta}(km,k)$ where $k$ varies by arm. This gives $m^2+(1-m^2)m/(1+m)=m$. Independent exponential censoring can be more frequent on one arm. The study estimator sees only follow-up time, event status and horizon.

This gives 720 study conditions per representation including both sample sizes. They share histories, and related conditions share simulated data. Report them as a comparison over 12 mechanisms on one population. There are no 720 independent patient samples.
