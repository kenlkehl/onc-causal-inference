# Supplemental randomized comparison with nested context cohorts

December 18, 2026 · Exploratory protocol fixed before scoring these populations

The [primary comparison](pfn_estimator_comparison_design_2026-12-18.md) keeps its original 24 fresh populations. In those draws, three populations had a pure product modifier and all three had strongly imbalanced treatment probabilities under randomization. These facts and the first two fits' results prompted this supplemental experiment. All original fits and all primary cases remain unchanged.

## Question

Does a trained network use more context patients to recover heterogeneity when assignment is balanced? Within this check each larger analysis sees exactly the same patients as its smaller analysis plus 3,720 additional context patients. It predicts effects on exactly the same 128 query patients. The enrollment mechanism and covariate mix differ between this panel and the primary panel. Only the within-panel change in context size isolates the value of additional data.

## Sampling

Use [the incomplete-record generator](../oci/tabular_pfn/unified_challenge.py) with independent new seeds, randomized treatment probability 0.5, 5,000 context patients, 128 queries and all original missingness and censoring. Take the first eligible seed for each of 24 cells from the integer sequence starting at 17,766,277, skipping seeds with an assignment intercept other than zero.

Cross the four modifier forms (main, product of binary indicators, threshold and smooth), three binary treatment links (risk difference, relative risk and log odds), and two widths (32 and 500). Rotate the binary baseline intercept over the three levels using the sum of the zero-based form, link and width indices modulo three. Alternate the treatment sign by the parity of this sum. The search uses the generator's parameter labels alone. Sample sizes, effect estimates and realized strengths never enter selection. An endpoint other than binary uses the same patients and modifier form and its own native outcome model.

For each population keep the zero-effect and sign-reversing treatment laws at each endpoint. Score each study at 1,280 and 5,000 context patients with all 27 previously specified fits. Use exactly the same case fingerprints across networks. There are 288 cases per fit. The change in sample size alters the support available for nuisance estimation and feature discovery as well as the number of treatment comparisons.

## Analysis

Use the same study-weighted RMSE and within-study improvement over assigning the model's own average effect as in the primary comparison. On the sign-reversing cases, report each context size, the paired change and calibration. On zero-effect cases report average-effect errors and false heterogeneity. Show the effect of the Bayesian interaction rule averaged over other factors, including its interaction with context size. Resample the 24 populations in whole blocks with the sizes, laws, outcomes, variants and training sequences paired. Show all three fitting sequences separately. Treat the six populations per modifier form as descriptive. This study is a controlled synthetic sensitivity analysis and cannot establish clinical performance.
