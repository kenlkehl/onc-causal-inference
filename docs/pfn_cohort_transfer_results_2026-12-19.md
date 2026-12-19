# How well do predictions transfer to patients from a different cohort?

December 19, 2026 · [Study design and reproduction](pfn_estimator_transport_2026-12-19.md)

**Keep the larger text reader, and use the dated measurements too when available.** Combining the two reduced patient treatment effect error, average treatment effect error and error in the two expected outcomes across binary, continuous and restricted mean survival time (RMST) studies. The same overall conclusions held when leaving out any one of the six cancer families. Calibration showed no consistent improvement.

**Predicting who benefits remains much harder.** In binary studies, the combined model recovered 43% of the variation in benefit for a single modifier, 16% for two variables and 1.7% for three. Even giving the treatment model all 70 measurements used by the simulator recovered just 4.7% for three. Improving the reader alone would leave much of this problem unsolved.

## What was new about the patients?

We used 18,989 synthetic patients across 22 cohorts. The readers had never trained on any of these six cancer families. Within each family the treatment model learned from some cohorts. The smallest cohort was held out entirely for prediction. For comparison we also scored patients set aside from the source cohorts, using exactly the same fitted model. The external cohorts contributed 2,999 query patients and the internal samples contributed 1,152.

The outcomes and treatment decisions were simulated with a fresh set of equations. We deliberately used characteristics recorded across cancers, including laboratory and temporal measurements. This experiment says little about a finding unique to an unfamiliar cancer. Notes used the same two synthetic writers as earlier work. All histories came from the project's training partition. The sealed evaluation sets were untouched.

The comparison covered 96 distinct sets of mean functions. Each had randomized and selected treatment assignment and three endpoints, yielding 576 study conditions. The same people recur across draws. The 9,216 sets of scores across eight methods and two query groups are repeated tests in **six** clinical populations.

## Error in the external cohorts

Each row summarizes 192 study conditions. CATE is the expected treatment difference for a particular patient. ATE averages this difference across the patients being scored. Arm error compares each predicted outcome to its true conditional mean. All errors are root mean squared. Binary units are percentage points, continuous units are multiples of the simulated noise scale, and RMST units are percentage points of the chosen horizon. For example, 7 points of a one-year horizon is about 26 days.

Gain measures what percentage of true patient variation in benefit the model recovers, after centering both estimates and truth within each study. A model that predicts the same difference for everyone always has 0% gain. Its ATE error can still be small.

| Endpoint | Available inputs | CATE | ATE | Arm 0 | Arm 1 | Gain |
|---|---|---:|---:|---:|---:|---:|
| Binary | Compact text | 8.07 | 3.29 | 9.70 | 9.59 | 10.3% |
| | Larger text | 7.83 | 3.07 | 9.25 | 9.16 | 14.3% |
| | Dated measurements | 7.77 | 2.97 | 9.22 | 9.12 | 14.9% |
| | Both readers | **7.46** | **2.62** | 8.75 | 8.66 | 19.4% |
| | Both and eight routine variables | 7.42 | 2.54 | 8.63 | 8.55 | 19.8% |
| | All 70 measurements | 7.11 | 2.30 | 7.95 | 7.89 | 25.2% |
| Continuous | Compact text | .306 | .114 | .378 | .375 | 20.2% |
| | Larger text | .286 | .107 | .353 | .351 | 30.1% |
| | Dated measurements | .287 | .107 | .357 | .355 | 29.7% |
| | Both readers | **.265** | **.081** | .323 | .323 | 36.7% |
| | Both and eight routine variables | .258 | .075 | .318 | .316 | 39.3% |
| | All 70 measurements | .254 | .071 | .286 | .284 | 41.0% |
| RMST | Compact text | 7.93 | 3.16 | 9.53 | 9.46 | 12.5% |
| | Larger text | 7.46 | 2.93 | 8.97 | 8.91 | 22.3% |
| | Dated measurements | 7.35 | 2.67 | 8.94 | 8.84 | 22.6% |
| | Both readers | **7.03** | **2.41** | 8.36 | 8.30 | 27.9% |
| | Both and eight routine variables | 6.94 | 2.33 | 8.26 | 8.20 | 29.4% |
| | All 70 measurements | 6.64 | 2.03 | 7.43 | 7.41 | 34.0% |

The larger reader supplies 80 shared measurements learned from previous synthetic randomized studies plus up to 64 learned from the vocabulary of the new study. The dated reader supplies 64 features from timestamped observations with channel IDs and units. Neither receives the study equation. The eight routine variables include age, sex, performance status, several labs and diabetes. The 70-variable comparison gives the model a complete, shuffled table of the measurements available to the simulator. It still has to infer the equation from the study.

Relative to text alone, combining the readers lowered CATE error in six of six families for binary outcomes, five for continuous and four for RMST. Relative to dated measurements alone the counts were five, five and six. Combined arm error improved in six, six and six families against text alone. The corresponding numbers against measurements alone were five, six and six. There is heterogeneity in these comparisons even though the aggregate direction is stable.

Internal CATE errors for both readers were 7.43, .265 and 7.04 respectively, similar to the external errors. This supports transfer under the particular shift tested here. A change in measurement conventions, treatments or underlying disease biology could have a different result.

## The treatment assignment still matters

| Endpoint | ATE error with randomized treatment | ATE error with selected treatment | CATE error with randomized treatment | CATE error with selected treatment |
|---|---:|---:|---:|---:|
| Binary | 1.88 | 3.19 | 7.15 | 7.76 |
| Continuous | .050 | .104 | .255 | .275 |
| RMST | 1.62 | 3.00 | 6.86 | 7.21 |

Each row uses both readers. The treatment decisions in the second condition depend on patient history. Within each pairing of the two policies, the patients and target arm outcomes are the same. The average effect was especially sensitive to selection. Changes in overlap, group sizes, finite-sample variability and incomplete control of shared risk can all contribute. These numbers alone cannot distinguish their contributions.

## Who benefits more?

| Outcome | One variable | Two variables | Three variables | Three with all 70 measurements |
|---|---:|---:|---:|---:|
| Binary | 42.9% | 16.0% | 1.7% | 4.7% |
| Continuous | 55.3% | 32.0% | 16.7% | 29.9% |
| RMST | 51.9% | 27.8% | 6.6% | 8.2% |

Entries are gains. The first three columns use both readers. These are effects built from one, two or three recorded variables. Predictors can be correlated and a product can have lower-order associations. The three-variable studies with smoothly varying effects were particularly difficult. Gains were −6.3%, −0.7% and 0.9% respectively. These signals were also smaller than the corresponding step functions. We cannot attribute the whole difference to smoothness.

In the three-variable binary cases the true benefit had a pooled within-study standard deviation of 9.11 points. Our predictions had a standard deviation of 1.42 points. Under an exactly zero effect the model introduced a spread of 0.26 points. Under a common nonzero difference the spread was 0.51 points. The model was cautious even when real variation was substantial. Simply increasing the spread would also amplify erroneous differences.

## Calibration within arms

For each study and treatment arm, group the predictions into up to ten bins, keeping ties together. Compare each bin's average predicted outcome with the average true risk, response or restricted time. Weight squared discrepancies by bin size, then average studies and take the square root.

| Endpoint | Text alone, arms 0 / 1 | Dated measurements, arms 0 / 1 | Both readers, arms 0 / 1 |
|---|---:|---:|---:|
| Binary | 3.08 / 2.89 | 2.94 / 2.74 | 3.04 / 2.89 |
| Continuous | .099 / .099 | .098 / .095 | .095 / .097 |
| RMST | 2.82 / 2.74 | 2.67 / 2.44 | 2.73 / 2.69 |

For both readers the slopes of the true arm means against predictions, after centering within study, were 1.05 / 1.03 for binary, 1.01 / .99 for continuous and 1.07 / 1.08 for RMST. Slopes near one can coexist with substantial error for individuals. A constant model can also have little grouped calibration error by putting everyone in one bin. For instance the binary arm means alone had grouped errors of 2.57 / 2.21 and estimated no patient variation in benefit.

Use the [prespecified protocol and commands](pfn_estimator_transport_2026-12-19.md) with comparison identifier `b6f90f2baf7287ec3b41711c3cc896381c621c573e8d4e54aac4efa63070aeb2`. This study evaluates simulated prediction, and does not validate a clinical decision rule.

## Why did the dates and recorded measurements help?

I explored this question after seeing the results. A chart may say that a patient is exhausted without recording which questionnaires they completed or how their answers changed over several months.

Twenty of the 72 varying-effect designs used at least one questionnaire measurement to determine benefit. All of those measurements described the presence, timing or completion of forms, or the slope of fatigue over time. No design in this subgroup used symptom severity alone. A measurement had to be observed for every person in the context and vary sufficiently. This favored some types of inputs over others.

Twelve of those 20 designs used three modifiers, compared with 12 of the other 52. To compare groups with similar complexity, I gave both groups the same proportions of one-, two- and three-variable surfaces and steps as in the questionnaire group. I averaged squared errors and variances with those weights before taking the ratio. The table shows personalization gain.

| Outcome | Questionnaire involved, text | Questionnaire involved, both | Other designs, text | Other designs, both |
|---|---:|---:|---:|---:|
| Binary | −0.7% | 8.8% | 6.9% | 11.3% |
| Continuous | 0.1% | 20.9% | 32.5% | 34.4% |
| RMST | −0.5% | 10.6% | 19.6% | 22.2% |

The difference persisted. Some cells are extremely small. Only one questionnaire design had a one-variable step. Differences in effect magnitude, other features, site and how much information appears in text can still matter. This exercise cannot identify the effect of adding a particular field.

### What if a questionnaire also influences treatment choice?

Each simulated study had a factor in common between baseline prognosis and the probability of treatment. In 29 of 96 designs it involved at least one questionnaire measurement. For each design I compared the signed ATE error between selected and randomized treatment. The query patients and their true arm means were identical. I reversed the sign of this change when the common factor influenced selection and risk in opposite directions. A positive number is the direction we would expect from incomplete adjustment for that factor.

| Common factor involved a questionnaire | Unadjusted arms | Text | Dated series | Both | All 70 measurements |
|---|---:|---:|---:|---:|---:|
| Binary | 3.24 | 2.88 | 1.23 | 1.02 | 0.64 |
| Continuous | .140 | .126 | .060 | .044 | .019 |
| RMST | 3.44 | 2.89 | 1.34 | 0.98 | 0.87 |

Even when both readers were used, all three mean shifts stayed positive on dropping any one family. In the other 67 designs the respective shifts for both readers were 1.35, .043 and 1.39. Observed rates of treatment, overlap and sample noise also changed. These shifts suggest residual confounding and quantify sensitivity to the assignment mechanism under this simulation. They are not estimates of the bias in any particular clinical study.

A separate check on six development cancers found that a supervised diagnostic using text features alone could predict pain levels fairly well (mean held-patient R² .725) and scarcely predicted the date of the last questionnaire (.016). Including the temporal reader raised these to .928 and .950. Fatigue slope was still difficult (−.130 and .208). That check uses labels solely to test what information the readers retained. Symptoms may be predictable through correlated findings even if the questionnaire itself never appears in text.

Run `python -m scripts.estimator_lab.transport_sources lab/transport/source` on the completed transfer scores for the subgroup tables. The [scoring code](../scripts/estimator_lab/transport_sources.py) has no part in feature learning or treatment estimation. The development diagnostics come from [the reader comparison](pfn_representation_study_2026-12-19.md).
