# Can a change in the chart reader improve treatment estimates in new patients?

December 19, 2026 · Prospective evaluation plan · Synthetic records

The target is the conditional mean under each treatment given the simulated pretreatment state. The individual contrast is the difference between these two means. The target average is the mean contrast among the new patients in a study. Incomplete observations can hide features of this state. Errors can therefore reflect the information lost from a record as well as statistical or computational limits.

## Patients and independence

**The primary patient comparison is kidney cancer and melanoma.** It has 10,240 people, 80 mechanism draws and 480 conditions before checking survival support. We report the full 720-condition analysis and the ovarian cohort separately. This division was made on December 20 from a patient inventory before generating the study assignments or outcomes. All three populations use exactly the same protocol.

The [membership audit](../scripts/estimator_lab/reader_membership.py) reconstructed the patient sample for each of five earlier exploratory mechanisms and verified the corresponding outcome and feature fingerprints. An earlier experiment sampled people separately for each mechanism. Taking the union of those samples made a larger group than the fixed development partition in the token inventory. The counts below refer to previous use in that experiment, even if a person appeared only as a context patient.

| Proposed population | Previously sampled context patients of 4,096 | Previously sampled prediction patients of 1,024 |
|---|---:|---:|
| Kidney | 0 | 0 |
| Melanoma | 0 | 0 |
| Ovarian | 3,915 | 983 |

None of the new assignment or outcome draws are shared with these earlier experiments. No one in these three groups was in the auxiliary training population for the readers. Some earlier work computed measurements for entire cohorts. Independence here concerns the specified training and evaluation samples. Shared pretraining, documentation conventions and cancer populations limit the interpretation.

Reserve 5,120 additional people per population in the ovarian, kidney and melanoma cancer cohorts. These are the three large families with enough remaining records for the comparison. Use the unsealed synthetic training corpus. Each person has a pre-index note history and a separately stored series of recorded measurements. Remove the standardized summary line before tokenization. The makeup and writing styles of these populations are familiar. The fixed development, earlier check and auxiliary training groups are disjoint from this sample. Reusing a family may preserve disease wording and documentation conventions. The [external-cohort experiment](pfn_estimator_transport_2026-12-19.md) addresses a different part of this problem.

The [patient selector](../scripts/estimator_lab/reader_holdout.py) orders eligible individuals using a predetermined random seed. Use 4,096 people as context and the remaining 1,024 for all query metrics. Reuse the same individuals so all comparisons are paired. Any study-specific learning of representations must use context patients only. The representations are frozen before generating treatments or outcomes.

## What varies

The [simulator](../scripts/estimator_lab/reader_trials.py) chooses separate factors for prognosis and for assignment, with a nonlinear shared factor. Missing measurements take the neutral rank. Ranks, centering, variability checks and the placement of cut points use only the context rows. Draw four versions of each of the following cases for every population.

| Case | Variation in the conditional treatment difference |
|---|---|
| Zero | Exactly zero for all patients |
| Common | The same nonzero additive difference for all patients |
| Link | A shared odds multiplier on the binary risk or horizon-normalized RMST, or a shared ratio of positive conditional means for continuous outcomes |
| Single | A function of an oncology finding specific to this cancer |
| Rare | A shift affecting a subgroup defined by two measurements |
| Pair | A product of a patient characteristic and a trajectory variable |
| Triple | A product of centered step scores from three domains, including a cancer finding |
| Boundary | A smooth decision boundary involving three quantities |
| Hierarchy | Additive terms, two-way and three-way interactions sharing factors |
| Many | A sum of six components of order one through three |

A common coefficient on a relative scale generally implies different absolute benefits at different levels of baseline risk. These cases are analyzed separately from both additive constants and explicit modifiers. The highest order in the designed functions is three. Transforming an entire score through a nonlinear response link can create higher-order associations on the observed scale. Correlation and imbalance can give a product lower-order signals.

Within each case, vary the direction and magnitude of the effect, the baseline level, the extent of risk variation and the prevalence of treatment. Each nonzero case has two draws from a smaller range and two from a larger range per site. Include two policies with the same target marginal treatment frequencies and common random draws. One is randomized. The other depends on pretreatment characteristics and has conditional probabilities between .035 and .965. Realized treatment counts need not match. Within each pair the oracle outcomes for the query patients stay identical.

Binary outcomes use Bernoulli draws. Continuous outcomes vary in units, location and noise, with conditional heteroscedasticity and either normal or heavy-tailed errors. Survival uses two successive hazard intervals, with the change point between 22% and 72% of the horizon. The ratio of late to early hazards varies with the patient and can differ between arms. Solve for the overall rate giving the requested integrated survival time. Simulate the event and censoring times separately. Censoring is either independent or depends on patient state and treatment. Conditional independence given the complete state does not guarantee it for an incomplete chart. Use horizons of 180, 365, 730 and 1,825 days. Store only the observed follow-up and event status in the treatment estimator.

There are 720 study conditions across three populations, ten cases, four draws, two policies and three endpoints. These are repeated simulations on 15,360 people. They provide three clinical populations and 120 distinct sets of mechanism draws. The 720 conditions cannot be treated as independent clinical samples.

## Model choice and comparison

Select candidates using the six exploratory development populations and historical training diagnostics. Keep the previously selected hybrid treatment estimator fixed in the primary representation comparison. Include the following references.

* The mean in each observed arm, adjusted for censoring by the existing unadjusted estimator for RMST.
* A set of eight routine structured measurements.
* The larger learned note reader.
* The learned temporal reader applied to recorded series.
* The two readers together.
* Both readers and the eight routine measurements.
* A comparison with all documented variables in shuffled order. This is a privileged reference for the effect of incomplete observation. It supplies no mechanism or variable roles.

Identify the selected text-only candidate and combined-input candidate before scoring, including the exact feature sources and checksums. If no replacement is justified for a modality, retain its reference as the primary method. Report secondary analyses as exploratory. Any changes after unblinding require separate verification.

## How to judge performance

Report patient contrast RMSE first, separately by endpoint. Compare the average effect RMSE and the error of each arm against the same oracle. Include arm-specific bias, calibration in groups, slope, accuracy of within-study variation and spurious variation on exactly constant effects. Use percentage points of binary risk, noise standard deviations, and percentage points of the RMST horizon. Report paired differences, results by mechanism and assignment, and the range obtained by omitting one population at a time. Do not present a narrow patient-level error bar as uncertainty about transfer to another cancer.

For a replacement recommendation, expect lower overall patient contrast error on at least two endpoints with no clear reversal on the third, agreement across populations, no consequential deterioration in the mean or either arm, and no emerging instability under null effects. Treat tradeoffs as such. The measurements do not validate real-world treatment choice.

### Follow-up and reproducibility

On a small program test with stand-in covariates, an arm lost follow-up before the requested horizon. The prediction code declined to extrapolate. Apply that support check uniformly before fitting any method. An arm is supported if the follow-up reaches the horizon or estimated survival reaches zero before it. Retain the count and condition of every unsupported case. Exclude it for every method when averaging errors. Report policy comparisons also on the intersection of studies supported under both policies. The support test does not guarantee precise or conditionally unbiased survival predictions.

The [evaluation driver](../scripts/estimator_lab/reader_eval.py) reads complete feature matrices, verifies row order, and stores hashes of the matrices, scoring code, treatment weights, cohort definitions and underlying records. With the experiment directory prepared, a first invocation without a hash records the entire protocol before any simulation. Independent workers can run disjoint pairs of site and repeat indices with the same hash. The report checks every expected condition, the equality of the oracle surfaces across policies, and the decomposition of squared errors into variation and squared mean errors.

~~~bash
results=lab/reader_work/evaluation
mkdir -p "$results"
cp docs/reader_study_2026-12-20/{labels,plan}.json "$results/"
model_plan="$results/plan.json"
fit=(python -m scripts.estimator_lab.reader_eval "$model_plan" "$results"
     --compare-weights lab/reader_work/calibration --group-device cuda --retain-predictions)
digest=$("${fit[@]}")
rerun=(python -m scripts.estimator_lab.reader_replication "$model_plan" "$results" --frozen "$digest")
repeat=$("${rerun[@]}")
"${fit[@]}" --frozen "$digest"
"${rerun[@]}" --replication "$repeat"
"${fit[@]}" --frozen "$digest" --report "$results/summary"
"${rerun[@]}" --replication "$repeat" --report
~~~

## Separate test of the treatment combination rule

The [secondary comparison](../scripts/estimator_lab/reader_weights.py) reuses the individual regressions computed in each treatment study. It evaluates each of the 14 component models, their equal-weight combination, the reference network with its final binary shrinkage disabled, and the two [training loss variants](pfn_residual_calibration_2026-12-19.md). The reference combines the same component predictions with the same support, weighting and clipping as the primary study. A [test on artificial matrices](../tests/test_reader_trial_design.py) confirms exact equality of the primary scores with and without the secondary analysis. Another test changes query targets after constructing the study and checks that all predicted values remain fixed.

Use the reference text, reference multimodal and full documented representations, and the two primary choices if different. Hold the representations fixed within each comparison. Contrast the reference network with equal weighting, the joint regression with the conservative prior and the orthogonal learner. Check whether either training change improves calibration and whether removing the final shrinkage induces excessive personalization in binary studies with constant effects. An individual component that wins in hindsight provides a diagnostic. Its performance should not be used to recast it as a prespecified comparator.

To include this analysis, supply `--compare-weights lab/reader_work/calibration` at protocol creation, in every worker and when producing the report. The directory holds the separately trained loss variants. The protocol records the model hashes, methods, reader names and implementation digests before the first assigned outcomes. Secondary output goes into the `combination` subdirectory, separately from the primary tables.

## Can stronger interaction modeling preserve arm means?

The [curved regression study](pfn_curved_interactions_2026-12-19.md) suggested that a more explicit search for interactions could predict variation well when the baseline measurements were available directly. Its estimated population averages could be less accurate than the learned hybrid's, especially on chart features. This secondary experiment changes the estimator on the same frozen inputs. It has no bearing on the reader selected for the primary comparison.

For each study use the same context patients, treatment assignment, factual outcomes and query vectors as above. Use the prior [curved regression](../oci/representation_lab/space_fit.py) for all three outcomes with [calibrated censoring weights](pfn_followup_weighting_2026-12-19.md) for RMST. Use the hybrid's fixed set of up to 512 study patients to estimate the mean prediction for each arm from each estimator. For the continuous endpoint add the difference of the two arm means to the curved model's predictions so they agree on the study subset. For bounded endpoints, choose a constant shift by bisection, followed by clipping, to obtain the same mean. Apply this fixed shift to the new patients with no further adjustment. When the case mix changes, the mean in the new patients remains free to change.

The main secondary candidate is **the average of the aligned curved model and the reference hybrid**, denoted `groups_shifted_half`. Include the unmodified curved model, an unaligned average and the aligned model on its own to separate the two interventions. An equal-weight average has a useful identity for any pair of individual forecasts $f,g$ and target $y$.

$$
\left(\frac{f+g}{2}-y\right)^2 =
\frac{(f-y)^2+(g-y)^2}{2}-\frac{(f-g)^2}{4}.
$$

The average improves over the better forecast only if the disagreement term is large enough. The same identity applies to differences between the two arms. Bias common to the two methods can remain. There is no reason to presume equal weights are optimal. Evaluate this combination against the reference on the same measures and safety checks as the primary comparison, including cases with a shared effect. The [implementation](../scripts/estimator_lab/shape_blend.py) accepts only the observed study and the hybrid fitted from it. [Tests](../tests/test_shape_blend.py) check the mean constraints at the bounds, reversal of treatment labels in the combination, time rescaling and invariance of a patient's prediction to other query patients. The original 14 component predictions remain exactly the same on the test inputs.

## Auditing calibration and benefit

Add `--group-device cuda --retain-predictions` alongside `--compare-weights lab/reader_work/calibration` for every invocation, including specification and reporting. The device is fixed by the protocol. The [forecast archive](../scripts/estimator_lab/reader_outputs.py) stores only new patients' arm predictions by method, with checksums and no treatment, outcome, identifiers or scoring targets. A [separate scoring replay](../scripts/estimator_lab/reader_diagnostics.py) reconstructs the simulated conditions and checks every stored score. Diagnostic profiles are limited to the reference, equal-weight component average, curved fit and main secondary candidate.

* Plot average predicted and true means in deciles defined within study by predicted value, separately for each treatment and the difference. Treat ties as having uniformly distributed rank in their occupied range. The headline calibration error continues to keep ties intact in each group. Report the true gap between the highest and lowest predicted benefit deciles. Compare this to the predicted gap.
* Compute the error that could be removed by using a single nonnegative multiplier for all centered predictions of an endpoint. The best multiplier in hindsight is positive covariance divided by prediction variance, or zero for nonpositive covariance. This is a diagnostic on these simulations. No scoring target is used to calibrate a forecast.
* Report the mean loss from choosing the arm with the higher predicted outcome compared with choosing the arm with the higher true conditional mean. Split exact ties equally. Also compare with the best *single* arm in hindsight for each query population. The best single arm has access to the true sign of the mean difference, making it a strong benchmark. No treatment burden, toxicity or utility weights are included. These figures describe the simulation only.

## Independence check before estimating treatment effects

I checked the [patient inventory and exact text matches](../scripts/estimator_lab/history_overlap.py) in the local corpus. Each identifier was unique across the 194,887 eligible records. Each of the 186,494 selected patients occurred once across the six sets in this table. The earlier experiment with varying samples per mechanism is counted separately in the membership audit above. All cached dates preceded the index. No two complete histories had identical token sequences after removing metadata and note boundaries.

| Use | Patients | Notes with at least 64 tokens | Of those notes, exact matches in the historical sample |
|---|---:|---:|---:|
| Historical training | 84,945 | 3,694,042 | Reference |
| Development | 27,648 | 1,089,136 | 18 |
| Earlier check | 27,648 | 1,068,689 | 12 |
| Additional populations | 11,904 | 523,560 | 15 |
| Cohort transfer | 18,989 | 781,241 | 7 |
| Reserved comparison | 15,360 | 587,047 | 10 |

Each match involved a different patient. None had every long note matched. An individual note can be generic enough to repeat verbatim. These checks cannot rule out near duplicates, shared simulation conventions or exposure to similar material in [language model pretraining](pfn_numeric_transfer_2026-12-19.md#backbone-provenance). They also do not cover every possible use of this corpus outside these experiments. Only totals are released.

~~~bash
python -m scripts.estimator_lab.history_overlap lab/reader_work/overlap
python -m scripts.estimator_lab.reader_membership lab/reader_work/overlap/earlier.csv
~~~

## How much of the unadjusted selection effect is left?

A small signed bias can conceal errors in opposite directions. Under selection one study may preferentially treat patients with high prognosis, while another favors those with low prognosis. The following [scoring calculation](../scripts/estimator_lab/selection_audit.py) asks whether errors tend to follow the *particular* selection effect in each study. All predictions must be saved before this calculation.

For a given treatment $a$, let $m_{ai}$ be the true mean response in context patient $i$ and $p_{ai}$ the probability of receiving that treatment under clinical selection. The expected-mass shift of the mean from allocation is

$$
b_a=\frac{\sum_i p_{ai}m_{ai}}{\sum_i p_{ai}}-\frac{1}{n}\sum_i m_{ai}.
$$

The reference for the contrast is $b=b_1-b_0$. This is a ratio of expected totals. Sampling variation in the treatment counts and observed outcomes can affect an actual unadjusted comparison. The formula also does not include errors in estimating survival with incomplete follow-up.

For each pair of supported studies let $\Delta$ be the selected-treatment ATE prediction minus its randomized counterpart on the **same query patients**. The true ATE is identical. Report the slope through zero, $\sum b\Delta/\sum b^2$, and the root mean square of both $b$ and $\Delta$. A slope of one would correspond to passing through the entire selection signal on average, and a value near zero would mean little linear association with that signal. The estimate can lie outside this range. Repeat this calculation for individual arm means. Also report the errors themselves and repeat omitting each population. These [implementation checks](../tests/test_selection_audit.py) include a case in which averaging signed errors hides a 40% residual.

This measures a direction of sensitivity. It cannot establish that treatment was exchangeable given an embedding. A model that always predicts zero can have slope zero and substantial CATE and ATE error. Selection also changes statistical precision, the population of patients with short follow-up and the amount of evidence for a modifier. Treat differences in predictions as a composite of these changes and imperfect adjustment.

~~~bash
python -m scripts.estimator_lab.selection_audit "$model_plan" "$results" \
  --frozen "$digest" --report "$results/summary/selection"
~~~

## Reader choice before the first treatment draw

The two primary candidates both include the full PFN number pathway. They differ by the presence of a separate record of dated measurements. The choices use the [full-scale development results](pfn_numeric_scale_2026-12-19.md), [tests on different clinical populations with the smaller fit](pfn_numeric_transfer_cohorts_2026-12-19.md) and the membership audit above. Predictions under the two treatment policies, including the second set of observed responses, will use these choices throughout.

| Name in the results | Data available for each new patient | Role |
|---|---|---|
| `large` | Learned convolutional history model and local vocabulary | Text reference |
| `full` | Same text and an 80-coordinate PFN reading of numerical mentions | Primary text candidate |
| `both` | Text reference and 64 features learned from the dated series | Multimodal reference |
| `all` | Primary text candidate and dated series | Primary multimodal candidate |
| `blank`, `noamount` | Same input dimensions as `full` and `all`, with the amount signal disabled in training and reading | Control for the extra layers and input width |
| `quarter` | Text reference with an 80-coordinate PFN fit on the smaller historical sample | Effect of training scale |
| `numeric` | Dated measurements alone | Series reference |
| `routine`, `both_routine` | Eight routine fields alone and with the multimodal reference | Additional structured information |
| `documented` | All 78 variables with their order shuffled | Reference with unusually complete information |
| `means` | Observed mean response by arm | Unadjusted reference |

The larger PFN fit improved patient-level effect error in the presence of series in 17 of 18 development cohort and outcome pairs. Differences in the mean effect were less consistent, especially for the binary outcome. The supplementary number comparisons were chosen to distinguish the benefit of a new measurement from the effect of more training data or additional inputs. Both text candidates increase the number of input features at treatment fitting. All methods using estimated features rely on how synthetic records were documented.

Both protocols were frozen December 20 at 03:33 UTC before drawing assignments or patient outcomes. The [choice file](reader_study_2026-12-20/plan.json) names both primary representations and every feature source used. The [second trial](pfn_repeated_trials_2026-12-20.md) estimates how much of the error would be expected to recur.

| Frozen protocol | Digest of canonical JSON |
|---|---|
| [Primary study](reader_study_2026-12-20/primary.json) | `08241537aa7c1a97563df6bc1ef7f8987b0379f98fc5346f6be283553595730a` |
| [Independent repetition](reader_study_2026-12-20/repeat.json) | `f057956ec8c3ccf53eabe99b6d5058135c9c68cffea6d4fdc6f23e85b309051a` |
