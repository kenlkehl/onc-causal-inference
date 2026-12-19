# Search for an estimator that can use structured and distributed information

December 18, 2026. Starting commit `ded83bf`. Branch `research/pfn-estimator-lab`.

## Clinical question

Given a set of patients with observed treatment and outcome, how well can a model predict the two outcomes a new patient would expect under the alternative treatments? We want calibrated predictions for each arm, an accurate average difference, and accurate differences between individual patients. Continuous and survival endpoints are in addition to binary risks. The survival quantity is mean time alive up to a specified horizon (RMST).

A small average error could conceal predicting the same benefit for everyone. A good comparison of treatments could also conceal badly wrong predictions for both arms. We will score all three tasks.

## What the estimator can know

* The study supplies pretreatment covariates, the actual treatments and factual outcomes in the context, the kind of endpoint, an event indicator and horizon for censored outcomes, and pretreatment covariates for queries. It may identify the block of columns from a clinical encoder. This is interface information available at deployment.
* No latent state, mixing matrix, number of causal variables, true propensity, true baseline, true average or conditional effect, law name, simulation identifier, missing value truth, counterfactual, or query label enters an experimental fit or prediction. No per-case tuning on a simulator's answer. A model must process a study without a hidden flag saying whether it is randomized. The input dimensions may vary.
* The new candidates fit using factual data only. If learning across studies, fit from factual examples and out-of-sample predictions. The older PFNs received simulated oracle targets on their own training studies. They are reference models with different supervision. Existing power calculations and runs with hints or known nuisance functions serve as diagnostics only.
* A separate evaluator can use simulator truth to compare **frozen predictions** and to choose among candidates on development studies. This is model selection. Report it separately from the final assessment. The number of simulated patients is not the number of independent validation studies.
* Protect the existing sealed benchmark. Do not render, inspect, tune on, or change it during this work. The new stress tests use synthetic data only.

## Search and assessment

The first tests reuse the existing public development cases, including cases previously called fresh in the earlier comparison. New development studies will vary baseline outcome, average benefit, degree and form of effect modification, overlap and assignment, measurement, censoring and sample size. Include exactly zero and constant effects, reversals and mixtures. Test interactions of one, two or three underlying characteristics, including pure interactions that give no marginal clue. A nonlinear response scale can induce more complicated effects on the absolute scale. Keep direct interactions distinct from that phenomenon.

Compare structured variables, distributed representations and combinations of the two. Include changes of basis, continuous and categorical signals, noisy and correlated features, and a separate check on information loss. A rotation of a complete representation keeps all information. Missing or lossy measurements have a different interpretation. These tests evaluate the estimator given vectors. They do not establish that a particular clinical encoder learns those vectors.

Start with empirical statistical methods and the tabular foundation model. Investigate adjustment for interactions, groupwise estimation, learning directions from the covariates alone, and shrinkage of effect and arm estimates. Keep negative results. Changes in one component can affect all three target metrics.

Freeze the selected method and comparators **before first scoring** on new populations and on independent laws withheld from development. Record the source and configuration digests. Use the same patients for all methods. Include a simple common-effect comparator, the existing explicit learner, and a PFN reference where feasible. Hold out mechanisms as well as random seeds. Fit no calibrations using the final outcomes. Report separately any results that motivated further changes.

## Scorecard

Within each endpoint, use equally weighted study means for the following.

1. Root mean squared error (RMSE) of each patient's conditional treatment effect. Show the percent reduction in squared error from personalizing around each study's mean prediction. For zero heterogeneity report false variation directly.
2. RMSE and signed bias of the predicted average treatment effect on the query population. This targets the average of the very same patients' true conditional effects, avoiding a second population sampling error.
3. RMSE of each arm against its conditional mean. Report calibration in the large per arm, dispersion around that mean, and calibration across the predicted range. Show within-study slopes pooled by sums of squares to avoid dividing by near-zero study variances. Report predicted variation so a constant prediction cannot appear to have excellent calibration merely by being flat.

Report risk errors in percentage points and survival errors as percent of the specified horizon. Scale continuous errors by a study-level noise unit known to the evaluator only, and show examples in natural units. Compare candidates across endpoints and regimes. Give priority to solutions that improve multiple objectives and avoid large regressions on null, confounded or distributed cases. For tradeoffs, use the geometric mean of relative RMSE for CATE, average effect, control and treatment arm predictions, and a separate check of arm calibration and false effects. An improvement in this index alone is insufficient to recommend deployment. Use paired resampling of independent populations. Report the extent of tuning and limits of statistical precision.

Clinical use would additionally require adequate overlap, adjustment for the actual causes of treatment selection, assumptions about follow-up and tests on independent data. A simulation cannot certify these conditions.
