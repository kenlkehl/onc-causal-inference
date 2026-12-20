# When should we add trajectories to the treatment estimator?

December 20, 2026 · An exploratory transport study on 22 synthetic cohorts

The [trajectory experiment](pfn_unseen_trajectories_2026-12-19.md) found useful signal when treatment response depended on change over time. A new study rarely tells us in advance which measurements matter. This comparison asks how much we can gain or lose by **always using the same procedure**, including in studies where changes in lab values have no special role.

## What a user would supply

Historical training produced a small set of fixed readers. At study time, each context patient supplies a history up to treatment initiation, the treatment and the observed response under that one treatment, with follow-up when appropriate. Each new patient supplies just the pretreatment history. A study uses one of two data configurations.

* **Text** uses the full 144-feature text reader and the [80-feature numeric attention reader](pfn_numeric_scale_2026-12-19.md). The extension adds trajectories inferred from the dates, numbers and language in those notes. To learn to recognize which mentions belong together, the classifier trained with historical notes paired with separate quantitative records. Deployment in this configuration requires only dated text.
* **Text and measurements** adds 64 learned features from separately recorded measurement histories to the same base. The extension uses curves fitted directly to those records.

Each curve model learns the population distributions using only the context histories. There can be up to 32 types and four coordinates per type. They describe the general level, change, curvature and variability of the measurements. The representation and all treatment estimators stay fixed across the simulations, with fitting confined to the current study's context. No change to a clinical rule, formula identifier or label describing the operating setting can change a prediction given the same records.

## Design and analysis specified before estimation

We reuse the populations from [the cross-cohort experiment](pfn_cohort_transfer_results_2026-12-19.md). They contain 18,989 synthetic patients across six cancers and have no patients in common with training the shared readers. For each cancer, fit on 1,306–3,307 people in the source cohorts. Report separately for another 192 patients from these cohorts and for the 499–500 patients of the smallest other cohort. The code shuffles the combined query patients, predicts both treatment means, then restores the original order for scoring. The **destination cohort** is the primary population. These are exploratory exercises. They share the synthetic record generation process and the static comparison reuses published development results.

| Source of the effect | Study draws per cancer | What determines the outcome and selection? |
|---|---:|---|
| Clinical table | 16 | The original two draws each of eight laws on clinical attributes. Null, constant, thresholds and smooth functions of up to three attributes. Some attributes summarize history. |
| Repeated measurements | 7 | Redraw the channels responsible for prognosis, selection and benefit in the trajectory study. Include single summaries, products, threshold triples and a constant effect. |
| Mixed | 8 | Cross a static modifier with confounding driven by trajectories and the converse. Include a sum, a product, a threshold triple, a smooth boundary, a null and a constant effect on a relative scale. |

Each draw supplies a binary outcome, a continuous outcome and restricted time alive up to a study horizon. Compare covariate-dependent treatment with random assignment on the same patients and identical underlying means. That gives 186 distinct designs and 1,116 conditions. They are **paired conditions**, so treating all 1,116 as independent replications would exaggerate precision. The [evaluation code](../scripts/estimator_lab/crossover_trial.py) uses the exact raw trajectories and underlying attributes only when simulating studies and scoring predictions. The estimator receives a [Study](../oci/estimator_lab/study.py) with the same fields as in other experiments. All methods skip a condition together if follow-up does not support its horizon in either arm.

For each data configuration, compare the base model, the expanded model and the mean of the two arm forecasts. The **equal blend** is the primary candidate. It gives both methods equal weight in every study. Also evaluate the adaptive alternative below. Fit once for every arm pair in each baseline and expansion. A weighted combination preserves the algebraic connection between arm means, their difference and the query average.

Report all three families separately. To summarize, give each family one third of the mean squared error before taking the square root, within each endpoint and query origin. This prevents the extra draws of the original cases from dominating the result. We report arm error, calibration separately for each arm, patient and average effect error and the fraction of within-study effect variation recovered. Inspect results after omitting each cancer in turn. These ranges describe sensitivity to the included populations.

## Can observed study data determine the weight?

A second proposal looks for extra information contributed by the trajectories. It never examines simulated effects. Regress each trajectory coordinate on the original representations and an intercept, using context patients. Call the residual matrix $V$. Regress assignment on the same variables to get $r$. Regress the observed response on the original variables plus assignment to get $e$. For survival the response here is an arm-specific Kaplan–Meier pseudo-outcome. This is a heuristic signal when censoring depends on covariates, even though the downstream treatment estimator has a separate censoring model.

Use self-normalized associations between columns of $V$ and $r$, $e$, and their product. For $e$ additionally project $V$ off $r$. Divide the sum of each set of products by the square root of the sum of squared products, inflating each term in that sum by the inverse of one minus the regression leverage. Call the scores $z_j$. A supplementary hypothesis places a mean shift with variance 16 on one randomly chosen score. Under a working model of independent, unit Gaussian scores the likelihood ratio against a no-shift model is

$$
B=\frac{1}{m\sqrt{17}}\sum_{j=1}^m \exp(8 z_j^2 / 17).
$$

Use $B/(1+B)$ as the weight on the expanded forecast. The formula follows from dividing a normal density with variance 17 by the corresponding density with variance one and averaging over the possible shifted coordinates. It defaults to half if the projection leaves too few degrees of freedom or no new columns. The working model simplifies dependence among the scores and the features. The resulting [weight](../oci/representation_lab/curve_mixer.py) is a candidate prediction rule. Its numerical value has no guaranteed posterior or frequentist interpretation. Detecting residual associations can help adjustment while contributing little to individual effect prediction.

## Exploring the weight on trajectories

In the [interactive comparison](pfn_reader_evidence.html) select **Using trajectories**. Choose a setting, outcome, type of record and prediction. The graph shows how error would change if the weight on the expanded model were the same in every study. The planned equal weighting is at 50%. Searching this graph for a minimum is an exploratory analysis.

Let $a$, $b$ and $c$ be the root mean squared errors with the base forecast, the equal mixture and the expanded forecast. All three use the same patients and the same study weights. For a weight $w$ on the expanded model, the mean squared error is

$$
(1-w)a^2+wc^2-w(1-w)(2a^2+2c^2-4b^2).
$$

To see this, write the error of the mixture as the same combination of the two errors and square it. The expression in parentheses is the mean squared difference between the two forecasts. This works for arm means, contrasts, averages and deviations from study averages, which each combine linearly. Calibration groups can change with the ranking, so their errors cannot be reconstructed using this calculation. The display rounds the three inputs to seven decimal places. The [portable prediction command](pfn_numeric_archive_2026-12-20.md) can apply a prespecified weight to new patients.

## Reproduction

~~~bash
cache=/path/to/numeric_cache
d=lab/reader_work/transport_paths
python -m scripts.estimator_lab.transport_curves "$cache" "$d/features" {0..5}
run=(python -m scripts.estimator_lab.transport_mixed "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~

Inputs include the original transport files and the two historical readers. The manifest fixes the code, historical projections, patient order, inputs and design before treatment simulation. Each population can be divided among workers with `--parts K --part j` for $0\leq j<K$.

### Independent checks

A separate set of validation calculations can consume the frozen arm forecasts. To avoid refitting, each condition retains a private local file with those nine pairs of forecast columns. There are no outcomes in that file. Its digest travels with the aggregate scores and is verified before reporting. The reporting step independently reconstructs the signatures of the simulated studies. Across the six cancers and the 31 draws per cancer, this gave 1,116 distinct fingerprints before any fits. The design and estimator were fixed in commit `05dcb31b`. The code that saves these predictions was added before the fits.
