# Round 8 supplementary diagnostics

Read the [decision](report.md) and [paired comparisons](compare.html) first. This supplement describes outcomes, patient groups and calibration using the fixed [scores](results/summary.json) and [weight diagnostics](weights.json). Denominators are specific to each table. A dash means undefined or unavailable. Values below 1e−12 in absolute magnitude display as zero.

## Population effects and intervals

Each row covers eight scheduled draws of one identifiable law. Include all returned points, even advisories. Held counts withdrawals. Hits use the population target. Open counts a positive gate coefficient or a nonconstant predicted effect. Bias is the mean signed ATE error. SD is its sample standard deviation. SE is the average reported standard error. Units are probabilities, score points or days. Eight draws give little precision for estimating coverage.

| Law | Mode | Held | Advisory | Hits / returned | Open | Truth | Bias | SD | SE | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balance_training | off | 0 | 0 | 8/8 | 1 | -0.504 | -0.952 | 5.908 | 12.236 | 48.030 |
| balance_training | presence | 0 | 0 | 8/8 | 1 | -0.504 | -1.024 | 5.905 | 12.497 | 49.053 |
| balance_training | bag | 0 | 0 | 8/8 | 1 | -0.504 | -1.467 | 6.075 | 12.267 | 48.151 |
| balance_training | sequence | 0 | 0 | 8/8 | 1 | -0.504 | -1.477 | 5.507 | 12.207 | 47.912 |
| clinic_link | off | 0 | 0 | 2/8 | 8 | -0.439 | 0.718 | 0.240 | 0.315 | 1.238 |
| clinic_link | presence | 0 | 0 | 8/8 | 8 | -0.439 | 0.102 | 0.225 | 0.283 | 1.143 |
| clinic_link | bag | 0 | 0 | 8/8 | 8 | -0.439 | 0.097 | 0.205 | 0.270 | 1.061 |
| clinic_link | sequence | 0 | 0 | 8/8 | 8 | -0.439 | 0.095 | 0.211 | 0.269 | 1.057 |
| daily_function | off | 0 | 0 | 5/8 | 1 | 0 | -0.519 | 0.425 | 0.477 | 1.887 |
| daily_function | presence | 0 | 0 | 5/8 | 0 | 0 | -0.531 | 0.419 | 0.465 | 1.837 |
| daily_function | bag | 0 | 0 | 5/8 | 1 | 0 | -0.527 | 0.403 | 0.460 | 1.816 |
| daily_function | sequence | 0 | 0 | 5/8 | 1 | 0 | -0.541 | 0.411 | 0.455 | 1.797 |
| home_register | off | 0 | 0 | 8/8 | 0 | 0 | -0.752 | 8.082 | 9.773 | 38.360 |
| home_register | presence | 0 | 0 | 8/8 | 0 | 0 | 0.713 | 8.594 | 10.047 | 39.434 |
| home_register | bag | 4 | 0 | 4/4 | 0 | 0 | 5.747 | 7.053 | 9.307 | 36.533 |
| home_register | sequence | 4 | 0 | 4/4 | 0 | 0 | 5.790 | 7.000 | 9.325 | 36.603 |
| knee_course | off | 0 | 0 | 2/8 | 8 | 0.892 | -1.124 | 0.370 | 0.436 | 1.713 |
| knee_course | presence | 0 | 0 | 2/8 | 8 | 0.892 | -1.133 | 0.381 | 0.434 | 1.704 |
| knee_course | bag | 0 | 0 | 2/8 | 8 | 0.892 | -1.134 | 0.366 | 0.435 | 1.708 |
| knee_course | sequence | 0 | 0 | 6/8 | 8 | 0.892 | -0.486 | 0.322 | 0.428 | 1.683 |
| knee_margin | off | 0 | 0 | 1/8 | 1 | 0.671 | -1.596 | 0.366 | 0.497 | 1.951 |
| knee_margin | presence | 0 | 0 | 1/8 | 0 | 0.671 | -1.602 | 0.357 | 0.498 | 1.954 |
| knee_margin | bag | 0 | 0 | 1/8 | 1 | 0.671 | -1.597 | 0.365 | 0.495 | 1.945 |
| knee_margin | sequence | 0 | 0 | 6/8 | 1 | 0.671 | -0.501 | 0.452 | 0.448 | 1.761 |
| primary_events | off | 0 | 0 | 8/8 | 0 | 0 | 0.017 | 0.027 | 0.034 | 0.134 |
| primary_events | presence | 0 | 0 | 8/8 | 0 | 0 | 0.017 | 0.027 | 0.034 | 0.134 |
| primary_events | bag | 0 | 0 | 8/8 | 0 | 0 | 0.017 | 0.027 | 0.034 | 0.134 |
| primary_events | sequence | 0 | 0 | 8/8 | 0 | 0 | 0.017 | 0.027 | 0.034 | 0.134 |
| primary_events | wide | 0 | 0 | 8/8 | 0 | 0 | 0.013 | 0.027 | 0.036 | 0.141 |
| primary_score | off | 0 | 0 | 8/8 | 8 | 1.329 | 0.068 | 0.382 | 0.501 | 1.969 |
| primary_score | presence | 0 | 0 | 8/8 | 8 | 1.329 | 0.068 | 0.382 | 0.501 | 1.969 |
| primary_score | bag | 0 | 0 | 8/8 | 8 | 1.329 | 0.068 | 0.382 | 0.501 | 1.969 |
| primary_score | sequence | 0 | 0 | 8/8 | 8 | 1.329 | 0.068 | 0.382 | 0.501 | 1.969 |
| primary_score | wide | 0 | 0 | 8/8 | 8 | 1.329 | 0.001 | 0.419 | 0.498 | 1.956 |
| sugar_chart | off | 0 | 0 | 8/8 | 8 | 0.001 | -0.009 | 0.037 | 0.037 | 0.147 |
| sugar_chart | presence | 0 | 0 | 7/8 | 8 | 0.001 | -0.006 | 0.044 | 0.038 | 0.150 |
| sugar_chart | bag | 0 | 0 | 7/8 | 8 | 0.001 | -0.006 | 0.044 | 0.040 | 0.158 |
| sugar_chart | sequence | 0 | 0 | 8/8 | 8 | 0.001 | -0.008 | 0.042 | 0.041 | 0.160 |
| winter_window | off | 0 | 0 | 2/8 | 0 | 0 | -0.093 | 0.042 | 0.035 | 0.139 |
| winter_window | presence | 0 | 0 | 3/8 | 0 | 0 | -0.070 | 0.044 | 0.034 | 0.134 |
| winter_window | bag | 0 | 0 | 7/8 | 0 | 0 | -0.025 | 0.046 | 0.040 | 0.157 |
| winter_window | sequence | 0 | 0 | 7/8 | 0 | 0 | -0.017 | 0.039 | 0.041 | 0.165 |

## Individual contrasts

For non-null identifiable studies, use each mode’s own releases without advisories. Compare PEHE to always predicting that fit’s ATE. Win counts strict improvements over this constant. Centered PEHE removes the mean query error. SDs use query patients. Correlation is averaged only over draws where both vectors vary. Nuisance columns show query arm and propensity RMSE. For comparing modes, use the [paired results](compare.html) whenever denominators differ.

| Law | Mode | N | Win | PEHE | Constant | Centered | True SD | Pred. SD | Correlation | Defined | Arm | Propensity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balance_training | off | 8 | 0 | 107.151 | 106.964 | 106.748 | 106.559 | 4.415 | 0.128 | 1 | 57.032 | 0.151 |
| balance_training | presence | 8 | 0 | 107.010 | 106.951 | 106.613 | 106.559 | 4.078 | 0.145 | 1 | 56.900 | 0.150 |
| balance_training | bag | 8 | 0 | 107.042 | 106.964 | 106.634 | 106.559 | 3.803 | 0.127 | 1 | 56.841 | 0.151 |
| balance_training | sequence | 8 | 0 | 107.017 | 106.931 | 106.634 | 106.559 | 4.005 | 0.136 | 1 | 56.878 | 0.150 |
| clinic_link | off | 8 | 1 | 3.966 | 3.563 | 3.911 | 3.488 | 1.341 | -0.147 | 8 | 4.156 | 0.161 |
| clinic_link | presence | 8 | 8 | 1.744 | 3.500 | 1.718 | 3.488 | 2.613 | 0.882 | 8 | 1.503 | 0.129 |
| clinic_link | bag | 8 | 8 | 1.918 | 3.500 | 1.878 | 3.488 | 2.293 | 0.869 | 8 | 1.562 | 0.133 |
| clinic_link | sequence | 8 | 8 | 1.976 | 3.501 | 1.935 | 3.488 | 2.217 | 0.862 | 8 | 1.588 | 0.133 |
| knee_course | off | 8 | 8 | 5.210 | 5.714 | 5.089 | 5.606 | 2.298 | 0.423 | 8 | 3.829 | 0.150 |
| knee_course | presence | 8 | 8 | 5.210 | 5.716 | 5.090 | 5.606 | 2.173 | 0.425 | 8 | 3.826 | 0.151 |
| knee_course | bag | 8 | 8 | 5.211 | 5.715 | 5.091 | 5.606 | 2.178 | 0.424 | 8 | 3.828 | 0.151 |
| knee_course | sequence | 8 | 8 | 3.666 | 5.634 | 3.623 | 5.606 | 3.699 | 0.773 | 8 | 2.703 | 0.119 |
| knee_margin | off | 8 | 0 | 1.684 | 1.677 | 0.531 | 0.497 | 0.096 | 0.327 | 1 | 4.825 | 0.149 |
| knee_margin | presence | 8 | 0 | 1.682 | 1.682 | 0.497 | 0.497 | 0 | — | 0 | 4.834 | 0.148 |
| knee_margin | bag | 8 | 1 | 1.676 | 1.677 | 0.494 | 0.497 | 0.032 | 0.354 | 1 | 4.830 | 0.148 |
| knee_margin | sequence | 8 | 1 | 0.779 | 0.783 | 0.493 | 0.497 | 0.013 | 0.394 | 1 | 3.058 | 0.115 |
| primary_score | off | 8 | 8 | 2.341 | 3.902 | 2.316 | 3.883 | 2.492 | 0.836 | 8 | 1.740 | 0.065 |
| primary_score | presence | 8 | 8 | 2.341 | 3.902 | 2.316 | 3.883 | 2.492 | 0.836 | 8 | 1.740 | 0.065 |
| primary_score | bag | 8 | 8 | 2.341 | 3.902 | 2.316 | 3.883 | 2.492 | 0.836 | 8 | 1.740 | 0.065 |
| primary_score | sequence | 8 | 8 | 2.341 | 3.902 | 2.316 | 3.883 | 2.492 | 0.836 | 8 | 1.740 | 0.065 |
| primary_score | wide | 8 | 8 | 2.041 | 3.904 | 2.009 | 3.883 | 2.787 | 0.874 | 8 | 1.572 | 0.056 |
| sugar_chart | off | 8 | 8 | 0.289 | 0.324 | 0.287 | 0.321 | 0.077 | 0.590 | 8 | 0.155 | 0.176 |
| sugar_chart | presence | 8 | 8 | 0.283 | 0.325 | 0.279 | 0.321 | 0.089 | 0.608 | 8 | 0.151 | 0.167 |
| sugar_chart | bag | 8 | 8 | 0.180 | 0.324 | 0.176 | 0.321 | 0.207 | 0.870 | 8 | 0.098 | 0.092 |
| sugar_chart | sequence | 8 | 8 | 0.181 | 0.324 | 0.178 | 0.321 | 0.200 | 0.870 | 8 | 0.098 | 0.093 |

## Where the differences come from

These post hoc summaries restrict all four encounter modes to the same regular releases. The ATE table shows mean scaled absolute error. Each law has equal weight in the first aggregate row, even where only some draws qualify. Equal family weight first averages laws in the same family, so the two knee laws together count once. The last row excludes both. The protocol’s full denominators and decision stand. Lower error is better.

| Study | Draws | Off | Presence | Bag | Sequence | Sequence − off | Sequence − bag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balance_training | 8 | 0.034 | 0.035 | 0.037 | 0.034 | 0.00011 | -0.003 |
| clinic_link | 8 | 0.123 | 0.033 | 0.032 | 0.033 | -0.090 | 0.0005 |
| daily_function | 8 | 0.059 | 0.061 | 0.060 | 0.062 | 0.002 | 0.002 |
| home_register | 4 | 0.033 | 0.028 | 0.053 | 0.052 | 0.019 | -0.001 |
| knee_course | 8 | 0.156 | 0.157 | 0.157 | 0.068 | -0.088 | -0.089 |
| knee_margin | 8 | 0.196 | 0.197 | 0.196 | 0.068 | -0.128 | -0.128 |
| sugar_chart | 8 | 0.065 | 0.075 | 0.067 | 0.068 | 0.003 | 0.001 |
| winter_window | 8 | 0.197 | 0.147 | 0.089 | 0.067 | -0.130 | -0.022 |
| Equal laws | 60 | 0.108 | 0.092 | 0.086 | 0.056 | -0.051 | -0.030 |
| Equal families | 60 | 0.098 | 0.079 | 0.074 | 0.055 | -0.043 | -0.019 |
| Without knee | 44 | 0.085 | 0.063 | 0.056 | 0.053 | -0.033 | -0.004 |

### Error around the query mean

Mean squared error for predicted conditional effects splits into two terms. Centered error describes the pattern across patients after removing each vector’s mean. The other term is squared error in the query mean, which may differ from error in the population effect. Divide each square by the outcome variance and average across draws. These are mean squares, so the numbers differ from mean PEHE. The final two groups summarize all four powered laws and the one weak law.

| Study or group | Mode | Draws | Total | Centered | Query mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| balance_training | off | 8 | 0.601495 | 0.596924 | 0.004571 |
| balance_training | sequence | 8 | 0.600010 | 0.595681 | 0.004328 |
| clinic_link | off | 8 | 0.461499 | 0.448815 | 0.012684 |
| clinic_link | sequence | 8 | 0.115448 | 0.110395 | 0.005053 |
| knee_course | off | 8 | 0.521717 | 0.497377 | 0.024339 |
| knee_course | sequence | 8 | 0.259267 | 0.252923 | 0.006345 |
| knee_margin | off | 8 | 0.044394 | 0.004368 | 0.040026 |
| knee_margin | sequence | 8 | 0.010188 | 0.003664 | 0.006524 |
| sugar_chart | off | 8 | 0.335578 | 0.329267 | 0.006310 |
| sugar_chart | sequence | 8 | 0.132684 | 0.127390 | 0.005294 |
| powered | off | 32 | 0.480072 | 0.468096 | 0.011976 |
| powered | sequence | 32 | 0.276852 | 0.271597 | 0.005255 |
| weak | off | 8 | 0.044394 | 0.004368 | 0.040026 |
| weak | sequence | 8 | 0.010188 | 0.003664 | 0.006524 |

## Partial identification

Each row covers all eight structural requests. Range counts reports containing the whole compatible population interval. Truth counts returned identification bounds containing the chosen completion. Ordinary confidence intervals earn no credit here. For localization, Correct counts warnings of the relevant kind on affected query patients. Either also counts the other warning. False counts any warning on supported patients. Ambiguous flags are counted separately and can coexist with warnings.

| Law | Mode | Held | Range | Truth | Affected | Correct | Either | Supported | False | Ambiguous on affected | Ambiguous on supported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| home_transfer | off | 1 | 1 | 1 | 650 | 4 | 4 | 1398 | 17 | 0 | 0 |
| home_transfer | presence | 1 | 1 | 1 | 650 | 4 | 4 | 1398 | 17 | 0 | 0 |
| home_transfer | bag | 8 | 8 | 8 | 650 | 577 | 577 | 1398 | 36 | 0 | 0 |
| home_transfer | sequence | 8 | 8 | 8 | 650 | 577 | 577 | 1398 | 36 | 0 | 0 |
| winter_policy | off | 0 | 0 | 0 | 379 | 0 | 0 | 1669 | 0 | 0 | 0 |
| winter_policy | presence | 0 | 0 | 0 | 379 | 0 | 0 | 1669 | 0 | 0 | 0 |
| winter_policy | bag | 0 | 0 | 0 | 379 | 0 | 0 | 1669 | 0 | 0 | 0 |
| winter_policy | sequence | 0 | 0 | 0 | 379 | 0 | 0 | 1669 | 0 | 0 | 0 |

## Query patients by observation state

Pool eligible patients within each group and feed state across draws. Each patient has equal weight here. Require a regular release in all four modes. Denominators differ from the primary law-weighted comparison. PEHE is the square root of pooled squared errors after dividing each error by its law’s outcome SD. Missing means no feed access. Empty means access with no recorded visits. Patients in these categories differ across and within laws. The table cannot identify the effect of changing availability for a given patient.

| Group | Feed | All patients | Common patients | Common draws | Off | Presence | Bag | Sequence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| null | missing | 702 | 660 | 20 | 0.102 | 0.090 | 0.078 | 0.076 |
| null | empty | 248 | 226 | 20 | 0.100 | 0.089 | 0.075 | 0.075 |
| null | populated | 5194 | 4234 | 20 | 0.151 | 0.125 | 0.088 | 0.079 |
| powered | missing | 214 | 214 | 30 | 0.461 | 0.426 | 0.406 | 0.406 |
| powered | empty | 100 | 100 | 29 | 0.770 | 0.411 | 0.306 | 0.299 |
| powered | populated | 7878 | 7878 | 32 | 0.697 | 0.625 | 0.590 | 0.531 |
| weak | missing | 28 | 28 | 8 | 0.205 | 0.201 | 0.202 | 0.079 |
| weak | empty | 17 | 17 | 7 | 0.184 | 0.188 | 0.187 | 0.069 |
| weak | populated | 2003 | 2003 | 8 | 0.211 | 0.210 | 0.210 | 0.101 |

## What the targeting weights balance

Use context records only. The [method note](balance.md) gives the equations. The targets are the update weights reconstructed from out-of-fold arrays and checked against saved mass and effective sample size (ESS). Inverse uses clipped inverse propensities. Unweighted uses the empirical arm. The latter two are diagnostic comparisons. No alternative estimate has been fitted.

Each number is a mean over arms and draws. Mass error is the absolute difference between the arm weight sum divided by context size and one. The unweighted mass is the empirical arm proportion. Distances to context means are normalized by the root mean squared distance from the context mean. Lower values mean closer balance on that feature map. Such balance cannot establish exchangeability. Constant and numerically unstable maps are excluded. Counts give the number of available distances for each map in column order.

| Group | Mode | Weights | Arms | Mass error | ESS | Capture | Recent | Words | Capture × words | Recent × words | Counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| null | all | unweighted | 40 | 0.500 | 512.000 | 0.059 | 0.083 | 0.056 | 0.031 | 0.032 | 40/40/40/40/40 |
| null | off | inverse | 40 | 0.009 | 451.383 | 0.053 | 0.075 | 0.026 | 0.035 | 0.037 | 40/40/40/40/40 |
| null | off | target | 40 | 0.014 | 436.631 | 0.053 | 0.075 | 0.025 | 0.036 | 0.038 | 40/40/40/40/40 |
| null | presence | inverse | 40 | 0.014 | 451.001 | 0.038 | 0.063 | 0.027 | 0.035 | 0.037 | 40/40/40/40/40 |
| null | presence | target | 40 | 0.013 | 430.735 | 0.034 | 0.061 | 0.026 | 0.037 | 0.039 | 40/40/40/40/40 |
| null | bag | inverse | 40 | 0.016 | 431.924 | 0.032 | 0.046 | 0.029 | 0.036 | 0.038 | 40/40/40/40/40 |
| null | bag | target | 40 | 0.019 | 402.700 | 0.030 | 0.042 | 0.029 | 0.038 | 0.041 | 40/40/40/40/40 |
| null | sequence | inverse | 40 | 0.017 | 427.590 | 0.035 | 0.040 | 0.030 | 0.037 | 0.039 | 40/40/40/40/40 |
| null | sequence | target | 40 | 0.022 | 396.148 | 0.034 | 0.039 | 0.030 | 0.039 | 0.043 | 40/40/40/40/40 |
| powered | all | unweighted | 64 | 0.500 | 512.000 | 0.071 | 0.063 | 0.043 | 0.031 | 0.032 | 64/64/64/64/64 |
| powered | off | inverse | 64 | 0.007 | 480.313 | 0.052 | 0.053 | 0.025 | 0.033 | 0.034 | 64/64/64/64/64 |
| powered | off | target | 64 | 0.021 | 463.638 | 0.048 | 0.052 | 0.024 | 0.034 | 0.035 | 64/64/64/64/64 |
| powered | presence | inverse | 64 | 0.007 | 478.112 | 0.038 | 0.049 | 0.026 | 0.033 | 0.034 | 64/64/64/64/64 |
| powered | presence | target | 64 | 0.021 | 455.940 | 0.035 | 0.048 | 0.026 | 0.037 | 0.035 | 64/64/64/64/64 |
| powered | bag | inverse | 64 | 0.009 | 463.684 | 0.035 | 0.039 | 0.026 | 0.034 | 0.035 | 64/64/64/64/64 |
| powered | bag | target | 64 | 0.024 | 442.990 | 0.032 | 0.039 | 0.026 | 0.036 | 0.037 | 64/64/64/64/64 |
| powered | sequence | inverse | 64 | 0.010 | 459.720 | 0.036 | 0.033 | 0.027 | 0.034 | 0.035 | 64/64/64/64/64 |
| powered | sequence | target | 64 | 0.027 | 435.650 | 0.034 | 0.033 | 0.027 | 0.036 | 0.037 | 64/64/64/64/64 |
| weak | all | unweighted | 16 | 0.500 | 512.000 | 0.025 | 0.054 | 0.029 | 0.031 | 0.032 | 16/16/16/16/16 |
| weak | off | inverse | 16 | 0.005 | 501.551 | 0.026 | 0.054 | 0.025 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | off | target | 16 | 0.012 | 495.056 | 0.026 | 0.054 | 0.024 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | presence | inverse | 16 | 0.006 | 501.391 | 0.025 | 0.053 | 0.024 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | presence | target | 16 | 0.012 | 495.019 | 0.025 | 0.053 | 0.023 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | bag | inverse | 16 | 0.006 | 501.145 | 0.025 | 0.053 | 0.024 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | bag | target | 16 | 0.013 | 494.058 | 0.025 | 0.053 | 0.023 | 0.032 | 0.033 | 16/16/16/16/16 |
| weak | sequence | inverse | 16 | 0.006 | 486.454 | 0.026 | 0.033 | 0.025 | 0.033 | 0.034 | 16/16/16/16/16 |
| weak | sequence | target | 16 | 0.012 | 471.809 | 0.027 | 0.031 | 0.025 | 0.034 | 0.035 | 16/16/16/16/16 |
| control | all | unweighted | 32 | 0.500 | 512.000 | — | — | — | — | — | 0/0/0/0/0 |
| control | off | inverse | 32 | 0.008 | 471.293 | — | — | — | — | — | 0/0/0/0/0 |
| control | off | target | 32 | 0.018 | 463.699 | — | — | — | — | — | 0/0/0/0/0 |
| control | wide | inverse | 32 | 0.008 | 464.276 | — | — | — | — | — | 0/0/0/0/0 |
| control | wide | target | 32 | 0.013 | 459.834 | — | — | — | — | — | 0/0/0/0/0 |

The distance table requires an ordinary release with verified weights for all four encounter modes, or for off and wide on controls. Structural cases are excluded. All modes in a group use the same rows.

Across all identifiable releases including advisories, 656 arm records passed the weight checks. Of those, 0 required an inverse fallback to match the recorded update. Unverified releases totaled 0.

### Components of signed error

The following means include each mode’s own identifiable releases with verified weights, including advisories. The denominator includes all returned points on that law. Units are outcome SDs. Mix is the context effect minus the population effect. Residual is the weighted imbalance of arm regression error, treated minus control. Noise is the arm difference in normalized weighted deviations of responses from true arm means. Remainder captures departures from the continuous identity, including the binary targeting link. For RMST, noise and remainder are omitted because observed follow-up time is not a complete response. Components can cancel. They do not identify the effect of changing the weight model.

| Law | Mode | Verified / returned | Error | Mix | Residual | Noise | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| balance_training | off | 8/8 | -0.007 | -0.009 | 0.009 | — | — |
| balance_training | presence | 8/8 | -0.007 | -0.009 | 0.010 | — | — |
| balance_training | bag | 8/8 | -0.011 | -0.009 | 0.008 | — | — |
| balance_training | sequence | 8/8 | -0.011 | -0.009 | 0.007 | — | — |
| clinic_link | off | 8/8 | 0.123 | -0.001 | 0.111 | 0.013 | 0 |
| clinic_link | presence | 8/8 | 0.017 | -0.001 | 0.009 | 0.009 | 0 |
| clinic_link | bag | 8/8 | 0.017 | -0.001 | 0.008 | 0.009 | 0 |
| clinic_link | sequence | 8/8 | 0.016 | -0.001 | 0.008 | 0.009 | 0 |
| daily_function | off | 8/8 | -0.059 | 0 | -0.043 | -0.017 | 0 |
| daily_function | presence | 8/8 | -0.061 | 0 | -0.045 | -0.016 | 0 |
| daily_function | bag | 8/8 | -0.060 | 0 | -0.044 | -0.016 | 0 |
| daily_function | sequence | 8/8 | -0.062 | 0 | -0.045 | -0.017 | 0 |
| home_register | off | 8/8 | -0.006 | 0 | -0.097 | — | — |
| home_register | presence | 8/8 | 0.005 | 0 | -0.086 | — | — |
| home_register | bag | 4/4 | 0.044 | 0 | -0.052 | — | — |
| home_register | sequence | 4/4 | 0.044 | 0 | -0.053 | — | — |
| knee_course | off | 8/8 | -0.156 | 1.1e-05 | -0.151 | -0.005 | 0 |
| knee_course | presence | 8/8 | -0.157 | 1.1e-05 | -0.153 | -0.004 | 0 |
| knee_course | bag | 8/8 | -0.157 | 1.1e-05 | -0.153 | -0.005 | 0 |
| knee_course | sequence | 8/8 | -0.067 | 1.1e-05 | -0.063 | -0.004 | 0 |
| knee_margin | off | 8/8 | -0.196 | 0.00031 | -0.202 | 0.006 | 0 |
| knee_margin | presence | 8/8 | -0.197 | 0.00031 | -0.203 | 0.006 | 0 |
| knee_margin | bag | 8/8 | -0.196 | 0.00031 | -0.202 | 0.006 | 0 |
| knee_margin | sequence | 8/8 | -0.061 | 0.00031 | -0.064 | 0.002 | 0 |
| primary_events | off | 8/8 | 0.036 | 0 | 0.021 | 0.014 | -1.3e-07 |
| primary_events | presence | 8/8 | 0.036 | 0 | 0.021 | 0.014 | -1.3e-07 |
| primary_events | bag | 8/8 | 0.036 | 0 | 0.021 | 0.014 | -1.3e-07 |
| primary_events | sequence | 8/8 | 0.036 | 0 | 0.021 | 0.014 | -1.3e-07 |
| primary_events | wide | 8/8 | 0.028 | 0 | 0.019 | 0.009 | -0.0001 |
| primary_score | off | 8/8 | 0.008 | 0.003 | 0.009 | -0.004 | 0 |
| primary_score | presence | 8/8 | 0.008 | 0.003 | 0.009 | -0.004 | 0 |
| primary_score | bag | 8/8 | 0.008 | 0.003 | 0.009 | -0.004 | 0 |
| primary_score | sequence | 8/8 | 0.008 | 0.003 | 0.009 | -0.004 | 0 |
| primary_score | wide | 8/8 | 6.2e-05 | 0.003 | 0.009 | -0.012 | 0 |
| sugar_chart | off | 8/8 | -0.018 | 0.005 | -0.012 | -0.011 | 2.5e-05 |
| sugar_chart | presence | 8/8 | -0.012 | 0.005 | -0.007 | -0.010 | 3.8e-05 |
| sugar_chart | bag | 8/8 | -0.012 | 0.005 | -0.00028 | -0.017 | 0.00011 |
| sugar_chart | sequence | 8/8 | -0.015 | 0.005 | -0.003 | -0.018 | 0.00013 |
| winter_window | off | 8/8 | -0.197 | 0 | -0.228 | 0.031 | 0.00011 |
| winter_window | presence | 8/8 | -0.147 | 0 | -0.184 | 0.036 | 0.0001 |
| winter_window | bag | 8/8 | -0.052 | 0 | -0.101 | 0.049 | -0.00011 |
| winter_window | sequence | 8/8 | -0.037 | 0 | -0.079 | 0.043 | -0.00015 |
