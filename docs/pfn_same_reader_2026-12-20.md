# What does the treatment estimator add if everyone uses the same chart reader?

December 20, 2026 · Supplementary comparison on synthetic records

Consider a group who can already extract useful information from their notes. They could feed those quantities into separate outcome regressions for each treatment. What do they gain from a more complicated estimator whose weights were learned across other studies?

## Fair comparison

Use both [sets of observations](pfn_repeated_trials_2026-12-20.md) in the [reserved study](pfn_reserved_histories_2026-12-19.md) in kidney cancer and melanoma. All methods get the same 4,096 study patients, treatment assignment, outcome or censored follow-up, and 1,024 new patients within each population. The text input has 224 features. The additional structured series raises this to 288. Every treatment method benefits from the training of the same neural readers.

The names in the [supplement](pfn_reader_evidence_2026-12-20.zip) use `full` for text and `all` when the series is included. We selected the [existing comparators](../scripts/pfn_estimator/classical.py) before viewing the reserved results. This question was added after the original study had started. It is a separate analysis with no effect on reader or estimator selection for the primary comparisons.

| Method | Treatment prediction |
|---|---|
| Mean | Use each treatment arm's observed mean for everyone. Integrate the arm-specific Kaplan–Meier curve for survival. |
| Separate | Fit each arm independently using gradient boosting for binary and continuous responses or a penalized Cox model integrated to the restriction time. |
| Ridge R | Estimate treatment and outcome with cross-fitted ridge regression. Estimate differences in benefit using ridge on the residuals. |
| Sparse constant | Include pairs selected on the study patients in the adjustment regressions. Use one common treatment difference. |
| Sparse soft | Use the same adjustment. Average proposed effect features including pair interactions with weights reflecting their evidence. |
| Hybrid | Use the previously [trained network](pfn_estimator_training_2026-12-18.md) to combine 14 candidate regressions separately for the mean and patient differences in both prognosis and benefit. |

Sparse soft is the main explicit comparator. See the [regression design](pfn_estimator_classical_design_2026-12-18.md) for all five controls, including assumptions for censoring. The R-learners use an arm-specific Kaplan–Meier approximation for early censoring. The Cox baseline assumes proportional hazards within each arm. The methods may differ in how they handle follow-up, selection of interactions, shrinkage and other details. This study estimates the overall contribution of using the hybrid after feature extraction. It cannot attribute that difference to the network alone.

All predictions come from pretreatment data and the factual study. [The fitter](../scripts/estimator_lab/history_classical.py) saves only predictions and study identifiers, before [scoring](../scripts/estimator_lab/history_classical_report.py) compares them with the simulated probabilities or means. The scorer verifies the same patients, observations, follow-up, targets and predictions as the original study. It also checks that the independently calculated arm means match, including the units of restricted mean survival time.

## What to compare

Compare individual and average effect root mean squared error, centered effect error, both arm errors and each arm's grouped calibration. Examine selective and randomized assignment separately, verify both factual draws, examine null effects and check whether conclusions depend on one of the two cancers. Report the hybrid's error minus each comparator's. For sensitivity to simulation parameters use 4,000 resamples of whole designs within each combination of population, mechanism and effect size tier, preserving both policies and both draws. As few as two designs are available in a stratum. The ranges do not describe uncertainty across new populations. Repeated observations on the same patients do not count as independent populations.

## Reproduction

The two primary study protocols must already be in place. Run all eight parts before scoring. The reporting command also requires both complete sets of hybrid predictions.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out=lab/reader_work/reader_controls
run=(python -m scripts.estimator_lab.history_classical "$out")
key=$("${run[@]}")
for part in {0..7}; do "${run[@]}" --frozen "$key" --part "$part"; done
python -m scripts.estimator_lab.history_classical_report "$out" --frozen "$key"
~~~

The protocol identifier is `8bdd3ea98f7258c3383720e11529c744e74f51085df9dffedb0157aab4510145`.
