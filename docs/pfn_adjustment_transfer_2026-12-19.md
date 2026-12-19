# Can the estimator use the information in each representation?

December 19, 2026 · Exploratory analysis on previously simulated development populations

A treatment-effect forecast can fail by estimating the wrong average effect, by missing differences between patients, or by introducing spurious differences. An arm forecast can also be poorly calibrated in both groups in a way that cancels in their difference. This comparison tests two ways to change the estimator while leaving all readings of the chart fixed.

## What each variation changes

The [reference](../oci/estimator_lab/network.py) combines 14 regression and adjustment methods. All alternatives are computed from the same factual study as the reference. None receives the randomization flag, site or disease, list of causal features, simulator parameters, counterfactuals or query outcomes. The same query shuffle hides population membership from the estimator.

* **Direction** changes the estimated differences along the direction suggested by the [all-orders product search](pfn_soft_prior_2026-12-19.md). It protects variation orthogonal to that direction and approximately preserves the level of each treatment arm. The primary endpoint for this intervention is error in the centered treatment effect.
* **Joint half** moves the average of each predicted treatment outcome across the context patients halfway to a [separate balancing estimate](pfn_common_factor_search_2026-12-19.md). Fit the balance features and nuisance regressions on other folds. Candidate inputs include one-, two- and three-factor terms that predict both observed treatment and observed response. Apply the same shift to the query patients, respecting the bounds. The primary endpoint is error in the average effect. An improvement in the study population need not carry over to a different patient mix.
* **Combined** applies direction then joint half. Also include updates restricted to three factors for the contrast, a half shift using the older adjustment, and a full shift using the new adjustment. These distinguish the consequences of changing the search from those of changing the degree of shrinkage.

The [implementation](../scripts/estimator_lab/study_updates.py) uses the context subjects for the calibration step, without requiring the case mix of the prediction batch to resemble the training study. A weighted estimate can have residual confounding and can also be noisy. The factor of one half is a heuristic for sharing that risk across estimators.

## Design

Repeat the [population transfer comparison](pfn_cohort_transfer_results_2026-12-19.md). Two views use the same people, treatment assignments and observed outcomes. One contains the learned note reader and the time-series measurements. The other contains the original 70 documented fields with permuted columns. The second tests whether the procedure is adequate given access to the relevant measurements. It makes no claim that those measurements are recoverable from every chart.

Use all six populations, two repetitions, eight mechanisms, two treatment policies and three outcomes. For each of the resulting 576 studies predict both an internal sample and a second population with the same underlying mechanism. Count the study as the unit of scoring and retain the paired design. Report the external query as the main result. Check the internal sample, each population and changes on omission of each population. Report arm errors, grouped calibration, overall and centered treatment-effect error, error in the mean difference, and spurious spread under no effect. Study counts do not imply 576 independent populations.

The [driver](../scripts/estimator_lab/update_transfer.py) checks every score of the unmodified reference against the original archive. The original design and all new estimators are identified by checksums. Saved forecasts contain only the estimated conditional means. The case labels used in the tables are stored separately. This analysis informs the choice of candidates for a later check on [reserved patients](pfn_reserved_histories_2026-12-19.md). These six cohorts have already been used for diagnosis.

~~~bash
out=lab/reader_work/updates
key=$(python -m scripts.estimator_lab.update_transfer "$out")
python -m scripts.estimator_lab.update_transfer "$out" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.update_transfer "$out" --frozen "$key" --report "$out/summary"
~~~

Local GPU evaluation lock `2cef68b703416e6a832e0f14f9e4ab4a80d5843e730a21a316648f81516f3d68`.

## Results in the new populations

With the estimated features, changing the direction of the predicted benefit made a small, consistent improvement. Changing the average level to agree with balancing weights usually made things worse. With the original measurements there was more to gain from both interventions. This difference matters because a usable model must work with the data it actually receives.

The first three columns compare the percentage of true variation in benefit recovered, calculated as one minus the ratio of mean squared centered error to mean true within-study variance. A constant prediction has a value of zero. The last three compare root mean squared error in the average effect. Binary and survival errors are in percentage points of risk and percentage points of the time horizon, respectively. Continuous errors are in standardized units. Each row uses the same 192 external studies for every method.

| Inputs | Endpoint | Reference % | Direction % | Combined % | ATE reference | ATE half shift | ATE full shift |
|---|---|---:|---:|---:|---:|---:|---:|
| Notes and series | Binary | 19.40 | 19.78 | 19.78 | 2.62 | 2.74 | 3.10 |
| Notes and series | Continuous | 36.75 | 37.31 | 37.31 | .081 | .085 | .102 |
| Notes and series | Restricted time | 27.92 | 28.54 | 28.54 | 2.41 | 2.42 | 2.65 |
| Measured fields | Binary | 25.24 | 28.49 | 28.49 | 2.30 | 2.31 | 2.58 |
| Measured fields | Continuous | 40.99 | 44.03 | 44.03 | .071 | .064 | .070 |
| Measured fields | Restricted time | 33.96 | 38.37 | 38.37 | 2.03 | 1.93 | 2.03 |

Moving both arm levels by a constant preserves centered effects unless a bound is reached. Agreement of the two percentage columns is therefore expected. Dropping each population in turn left a gain for the direction method on every endpoint in both representations. With the two learned readers it was always under 0.8 percentage points. The half shift increased ATE error in every omission for binary and continuous outcomes with those readers. It decreased it in every omission for continuous outcomes and restricted time with measured fields.

For the learned readers alone, direction changed overall CATE error from 7.46 to 7.45, .265 to .264 and 7.03 to 7.00. Combined errors were 7.49, .265 and 7.01. Pooled arm error changed by less than .01 in each of the corresponding comparisons. These changes provide little reason to make the full combined procedure the default. The [trial precision experiment](pfn_randomized_audit_2026-12-19.md) examines how hard they would be to verify.
