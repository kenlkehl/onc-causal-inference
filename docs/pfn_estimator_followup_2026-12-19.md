# What does incomplete follow-up do to a survival analysis?

The outcome is restricted mean survival time (RMST), the expected time alive up to a chosen horizon $H$. A patient known to have died by then contributes their event time. A patient known to be alive at $H$ contributes $H$. If contact ends sooner without an event, part of this patient's survival time is unknown.

Two questions matter. How well can the treatment model learn from a censored **training cohort**? What can an independent randomized **validation cohort** tell us if some participants are lost to follow-up? Both cohorts below are simulated.

## Training with incomplete records

In 36 [synthetic populations](../scripts/estimator_lab/followup.py), each with 4,096 context and 512 new patients, treatment is randomized. Event rates can change halfway through the 730-day study. Some populations have no treatment effect. Others have an early benefit that can reverse. We hold treatment, covariates, event times and underlying censoring draws fixed while varying why patients leave follow-up.

Two ways to estimate restricted times supply the same downstream [treatment regression](../oci/estimator_lab/joint.py) with different response data. One uses an arm-specific Kaplan–Meier calculation. The other estimates [conditional event and censoring rates](../oci/estimator_lab/censor.py) from other patients, allowing them to vary with time, treatment and covariates. Neither receives the true rates. This isolates the response adjustment. It is not a benchmark of the entire prediction ensemble.

Errors are percentages of 730 days. A value of 1 means 7.3 days. Bias is the mean estimate of the average treatment effect minus its true value. The other entries are root mean squared errors. Arm error pools both arms.

| Loss to follow-up | Early loss | Bias, arm only | Bias, conditional | Conditional ATE error | Conditional CATE error | Conditional arm error |
|---|---:|---:|---:|---:|---:|---:|
| None | 0% | −.12 | −.12 | 1.05 | 3.56 | 5.05 |
| Varies by arm | 25% | −.21 | −.19 | 1.18 | 3.85 | 5.08 |
| Also depends on observed prognosis | 27% | 3.20 | −.09 | 1.29 | 3.84 | 5.06 |
| Relationship to prognosis changes with time | 31% | 2.92 | −.04 | 1.27 | 3.99 | 5.10 |
| Selective loss just before death | 47% | 37.38 | 35.95 | 35.99 | 40.42 | 29.54 |

In the last stress test, follow-up of treated patients destined to die within 55% of the horizon ends by 70% of their event time. It deliberately makes many early deaths invisible in one arm. The conditional adjustment overestimates the average treatment effect by about **262 days**. The observed histories do not explain who disappears. Randomization and abundant follow-up in other patients offer no guarantee against this failure. These numbers describe the constructed populations. They do not estimate the size of bias in an oncology registry.

## Validation when the reason for loss is unknown

The [randomized validation tool](pfn_estimator_randomized_2026-12-18.md) takes frozen predictions of the two arm means, an independent Bernoulli randomization probability for each patient, their actual assignment and observed response. These requirements still apply. Fitted propensity scores and an observational comparison are outside this calculation. Use one row per assigned patient, including those lost to follow-up. Assignment must refer to the same interventions and time origin as the predictions.

With early censoring, call it with `--censoring-bounds`. For a patient last seen alive at $t<H$, their realized restricted time can be anywhere in $[t,H]$. We use the endpoints of that interval. This is an application of [worst-case bounds for missing trial responses](https://pmc.ncbi.nlm.nih.gov/articles/PMC7337281/). Neither deletion nor a model of survival after loss to follow-up is needed.

~~~bash
python -m scripts.estimator_lab.trial_check predictions.json responses.jsonl ranges.json \
    --independent-randomization --censoring-bounds --bins 5
~~~

The predictions must have endpoint `rmst` and a common positive horizon. Supply the recorded event or censoring time in the same units as the predictions and horizon. The event indicator is 1 for an event, 0 for censoring. Each line of the response file is one JSON object.

~~~json
{"id":"example-15","y":214,"event":0,"treatment":1,"probability":0.5}
~~~

### What the numbers mean

* `completion` gives the smallest and largest possible values of that **sample statistic** over every completion of censored responses. This interval would shrink to a point with complete follow-up. Different statistics may attain their endpoints under different completions.
* `simultaneous95` adds a conservative allowance for sampling variation, simultaneously across the reported checks from one invocation. The targets are averages of conditional means for the trial covariates, conditional on the fixed predictions and independent participants. A range can extend past the natural outcome limits. The tool leaves it untruncated.
* Means, calibration errors and groups are in time units. Error is prediction minus the estimated mean. Positive gain means smaller mean squared error, in **squared time units**. For treatment differences, gain over the model's own constant mean checks whether changes across patients help prediction. A common bias in the average benefit cancels in this score.
* The bounds do not reveal either potential outcome for an individual. Trial population selection, inappropriate time origins or baseline measurements recorded after assignment can still invalidate a comparison.

### Why the bounds work

Let $b_{ia}$ be the frozen prediction for arm $a$, $p_{ia}$ its known assignment probability, $A_i$ the actual assignment and $Y_i$ the restricted outcome that would have been observed with full follow-up. A complete trial yields residual

$$R_{ia}=\mathbf 1(A_i=a)(Y_i-b_{ia})/p_{ia}.$$

Its conditional expectation is $\mu_{ia}-b_{ia}$ under randomization. Use $R=R_1-R_0$ and $b=b_1-b_0$ for the effect. For example, if $w_i=b_i-c_i$ for a fixed alternative prediction $c_i$, the expected value of $w_i^2+2w_iR_i$ equals $(c_i-\mu_i)^2-(b_i-\mu_i)^2$. This applies to either arm or the effect. Even though individual squared errors cannot be observed, their difference has this linear representation.

Every reported point score averages terms $u_i+v_iR_i$ with fixed $u_i,v_i$. [The code](../scripts/estimator_lab/trial_ranges.py) takes the lower and upper of the two possible endpoint contributions separately for each observation. The sign of $v_i$ and whether the patient is in the treatment or control arm matter. The [tests](../tests/test_estimator_trial_ranges.py) enumerate every combination of endpoints, including unequal randomization probabilities.

For an average over $n$ people let $r_i$ be an upper bound on the possible range of the complete summand under assignment and outcomes. The full-data residual in one arm has span at most $H/p_{ia}$. For the effect take the smallest interval covering both arms' possible signed contributions. Multiply by $|v_i|$. For $K$ checks, enlarge the observed completion range on each side by

$$\frac{\sqrt{\log(2K/.05)\sum_i r_i^2/2}}{n}.$$

[Hoeffding's inequality](https://people.eecs.berkeley.edu/~bartlett/courses/281b-sp08/13.pdf#page=2) and a union bound control the probability of any failure by .05. This only needs independence across people for the complete response scores. The actual complete score lies in the sample completion interval regardless of why censoring occurred. A group defined by prespecified frozen predictions uses its own $n$ and ranges. A second analysis chosen after inspecting the report is outside this simultaneous guarantee.

## Can a randomized validation trial resolve the question?

For each of 36 populations the [validation experiment](../scripts/estimator_lab/trial_followup.py) fits the frozen estimator on 4,096 patients with complete outcomes. It then predicts both means for 4,096 different people. These validation patients have randomized treatment and just one observed outcome each. We replay their follow-up under five censoring mechanisms. True means are accessible to the scorer only.

The table shows the range of possible average treatment effect estimates from all completions of the trial responses, in days. The simultaneous 95% bounds add sampling uncertainty as above. Endpoints are averages over the 36 studies, rounded to whole days. The average true effect was −12.2 days, and the average prediction was −11.5 days.

| Loss to follow-up | Possible complete-data estimate | Simultaneous bounds |
|---|---:|---:|
| None | −11 to −11 | −67 to +46 |
| Varies by arm | −137 to +91 | −194 to +148 |
| Also depends on observed prognosis | −125 to +133 | −182 to +190 |
| Depends on prognosis and time | −140 to +137 | −197 to +194 |
| Selective loss just before death | −143 to +371 | −200 to +428 |

Even with no missing responses, the simultaneous bounds did not establish a positive gain from using patient-specific effects in any of the 36 trials. On average the true reduction in squared effect error was 0.00394 horizon squared and the complete-data trial estimate was 0.00364. All 36 studies covered the true ATE and gain separately under each mechanism. These checks illustrate conservatism and the cost of making very few assumptions. With incomplete follow-up, increasing sample size shrinks the sampling allowance, while the ambiguity about each missing outcome can persist.

For a real validation study I would specify one primary effect comparison before seeing the responses, keep the number of subgroups small, and choose a horizon supported by follow-up. A model for censoring can improve precision under extra assumptions. Reporting the range from all completions shows how much the conclusion depends on those assumptions.

## Reproduction

Run from a fresh research artifact directory with the research branch on the Python path. The validation sensitivity study uses the frozen ensemble.

~~~bash
for part in 0 1; do
    python -m scripts.estimator_lab.followup "$part"
done
python -m scripts.estimator_lab.trial_followup lab/validation_followup \
    --model research_models/study_effects/regression.npz
~~~
