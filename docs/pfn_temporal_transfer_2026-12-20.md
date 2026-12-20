# Will the reader transfer to a new kind of history-dependent outcome?

December 20, 2026 · Exploratory transfer across synthetic cohorts

## Question

A history model can look good when the simulator uses summaries similar to those the model computes. This comparison tests other functions of time and value on the [22 transfer cohorts](pfn_transporting_curves_2026-12-20.md). We will fit the same estimator for every study without telling it how a history matters. The 18,989 synthetic people in these cohorts were used in earlier cross-cohort comparisons. They were separate from training the readers and from the six [sequence development cohorts](pfn_sequence_recovery_2026-12-20.md).

The main comparison is between **two four-coordinate representations per type of measurement**. One uses the estimated level, trend, curvature and scatter from the original population curves. One uses three principal components of the history on two clocks and short-term variability. Both use the same measurements, days, channel selection and text inputs. An additional reference omits these trajectory features. We will repeat the comparison for text alone and for text with a separate dated numeric record. The common features include the [full PFN numeric attention](pfn_numeric_scale_2026-12-19.md) in all settings. The two-clock model with eight coordinates was evaluated separately in the development study.

## Simulations and interpretation

We draw functions of pretreatment numeric records on **time before treatment**. They can depend on a localized period of unusually high or low values, the difference between burdens at two time scales, or a smooth random function of the measurement and its date. Effects can also depend on two or three measurement types together. Prognosis and treatment assignment share additional time-dependent factors. Some settings allow common drivers of prognosis, selection and treatment response. No encoder learns any of these functions directly.

For each cancer use two draws for each of the five heterogeneous families, one with smaller effects and one with larger effects. Add one zero and one constant effect. Use the original study framework for the three outcomes and two treatment assignment policies. That gives 72 underlying designs and 432 conditions before checks for follow-up. The patients, factual treatments, outcomes and scoring targets are paired across readers within a condition. The treatment estimator has access to one assigned treatment and one recorded outcome per context patient.

The primary evaluation population is the 499–500 patients in a different cohort of the same cancer. Check the additional 192 source patients separately. Report root mean squared error for individual and average treatment effects, both arm outcomes and grouped calibration. Also check variation recovered, false variation on controls, the randomized and selected treatment settings, and sensitivity to omitting each cancer. A study without follow-up support for its horizon in either arm is excluded for every method. No threshold or representation will be selected from the scores.

## How the simulated histories enter the response

For each type of measurement with at least three dates for 40% of the context patients, average values on a given day. Measure how long before treatment each reading occurred using the log of one plus the number of months. Divide by the 75th percentile in the context. Center and scale amounts using the context distribution after trimming extreme values to the 2nd and 98th percentiles. Apply the inverse hyperbolic sine to limit the influence of large values. These transformations belong to the [simulation](../scripts/estimator_lab/lagged_laws.py).

The simulator uses three ways of summarizing a history.

* **Burden in a time window** averages a smooth threshold function of the amounts with Gaussian weights centered on a randomly chosen period. This is a weighted average over observations. The records do not tell us the exact number of days a patient spent above a threshold.
* **Change between periods** compares two such averages in windows separated by a randomly chosen amount of time.
* **Random surface** averages a smooth function of both time and value with exponential downweighting of older measurements. Twelve sinusoidal terms have random directions, frequencies, signs and phases.

Each average is centered using observed values in the context. Add one to the sum of weights in its denominator to reduce the contribution from sparsely observed periods. A patient with no readings of that type gets the population reference. In pair and triple studies multiply centered summaries of different channels. The inputs to [treatment prediction](../scripts/estimator_lab/lagged_transfer.py) include none of the windows, coefficients, functions, channel choices or summaries used by the simulator. The full-sample record preparation checks its feature matrices against the earlier measurements. It can support different numbers of observed channels in different populations.

## Reproduction

Use the locked cross-cohort setup and the original cache of pre-index records. No original result scores are used in the comparison. The command to prepare each representation also recomputes the earlier curves. It stops if the feature values, shape or missingness pattern do not match. All treatment predictions in this comparison use the [same isolated regression solver](pfn_arm_solver_2026-12-20.md). The command can be partitioned across workers by the six cancer indices.

~~~bash
out=lab/reader_work/lagged
python -m scripts.estimator_lab.lagged_inputs "$cache" "$out"
run=(python -m scripts.estimator_lab.lagged_transfer "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~

## What would a second set of visits tell us?

A fourth representation asks whether the difference between patients can be distinguished from the variation in repeat measurements within a person. A few unusually high or low readings can reflect true differences, random error or both. This alternative was developed after specifying the response functions and before inspecting the treatment estimation results. The same pre-index data and treatment studies are used throughout.

The [new reader](../oci/representation_lab/distribution_history.py) takes the same measurement types, dates and numbers as the other readers. It places both dates and values on percentile scales within type, using context data only. At each date map these two percentiles $u,v$ to twenty smooth functions. Write $b_0(x)=1$ and $b_k(x)=\sqrt{2}\cos(k\pi x)$ for $k>0$. The coordinates are

$$
g_{k\ell}(u,v)=\frac{b_k(u)b_\ell(v)}{\sqrt{k^2+\ell^2}},
\qquad k=0,\ldots,4,\quad \ell=1,\ldots,4.
$$

The averages estimate how the distribution of a measurement changes with time. The factor in the denominator gives less emphasis to very rapid changes. Every feature involves the value. A simple reader uses the first three principal components of each patient's vector of averages across dates, estimated in context. The fourth feature is precisely the same short-term volatility measure as in the two-clock model.

### Predictable variation

Consider a working model in which the observation vectors for person $i$ are independent draws around that person's stable mean $\theta_i$, with a common within-person covariance $W$. Let $m_i$ be the number of dates. If the count is independent of $\theta_i$ and measurement noise, the covariance of patient averages is

$$
\operatorname{Cov}(\bar g_i)=B + E(1/m_i) W,\qquad B=\operatorname{Cov}(\theta_i).
$$

Estimate $W$ from the pooled deviations from each person's mean. Subtract the estimated noise contribution from the covariance of patient averages and replace negative eigenvalues of the difference by zero to get $\widehat B$. In this working model the optimal affine predictor of a person's centered mean, with known parameters, is $B(B+W/m_i)^{-1}(\bar g_i-\mu)$. This follows by multiplying the covariance of $\theta_i$ and $\bar g_i$ by the inverse covariance of $\bar g_i$ conditional on the count. Use the estimated matrices and a small ridge in this inverse. The second reader keeps the three leading components after this shrinkage, plus the same volatility feature.

This correction can be wrong. Visit frequency can depend on disease, time points can be serially correlated, and a short excursion can matter even if it will never recur. The primary comparison is the resulting patient-effect error against the two-clock model on the external patients. The uncorrected version separates a possible benefit of the representation from a benefit of shrinkage. Check both estimated arm outcomes, their grouped calibration, study averages and false variation. Keep the 432 conditions and all earlier exclusions. Repeat the six conditions of the first design for both original curve readers in each cancer, and require the same scores within $10^{-7}$ before accepting the results.

~~~bash
d=lab/reader_work/history_distribution
python -m scripts.estimator_lab.distribution_inputs "$cache" "$d"
compare=(python -m scripts.estimator_lab.distribution_comparison "$d")
key=$("${compare[@]}")
"${compare[@]}" --frozen "$key" --indices {0..5}
"${compare[@]}" --frozen "$key" --report
~~~

## Range of simulated settings

All 432 planned study fingerprints were distinct. Changing the treatment policy preserved the two underlying outcomes for each prediction patient. All six populations supplied 38 candidate measurement types to the simulator. The readers select their own smaller lists using context coverage alone. In the 360 heterogeneous conditions, each combination of smaller or larger effects and shared or separate drivers of selection and effect was represented 90 times.

| Outcome | Context average of the two expected outcomes | Average benefit among prediction patients | SD of benefit when it varied |
|---|---:|---:|---:|
| Binary | 10.2–84.1% | −17.2 to 10.1 points | 1.1–13.3 points |
| Continuous | −2.93 to 3.06 | −.79 to .47 | .064–.846 |
| RMST | 16.5–88.3% | −10.3 to 10.6 points | 1.6–13.8 points |

The ranges use the continuous noise scale and percentage of the RMST horizon. Benefit in this table means the signed contrast of treatment one minus zero. The average treatment probability ranged from .164 to .834. All 144 survival studies met the horizon support check. Half had independent censoring and half had censoring that depended on patient characteristics and treatment. Between 1.5% and 44.0% of outcomes ended early due to censoring. These checks describe the simulated designs, before assessing prediction accuracy.

## Independent functions of time and value

**The four population curve summaries transferred best among these choices.** On patients from a different cohort, adding these summaries reduced patient-effect error for all six cancers and all three outcomes, for text alone and for text with a dated numeric record. They also beat the four two-clock features on this measure in 15 of 18 comparisons for text and 17 of 18 for both sources. In each input setting the overall advantage persisted for all three outcomes after omitting any one cancer.

The rows average 144 simulated conditions per outcome with equal weight for each condition. The 144 reuse patients, so they do not constitute 144 independent populations. CATE and ATE are root mean squared errors for patient and group effects. The two arm columns measure prediction error against each patient's true conditional mean under that arm. Calibration is the root mean squared difference of predicted and true means in groups ordered by predicted outcome within each arm and study, pooled over arms. Lower is better in each error column. Gain measures the percentage of effect variation recovered compared with giving everyone the same effect, after removing each study's mean error. Binary units are percentage points, continuous units are noise standard deviations and RMST units are percent of the horizon.

| Outcome | Histories | CATE | ATE | Arm 0 | Arm 1 | Calibration | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Base | 7.20 | 3.13 | 10.69 | 10.92 | 3.22 | 3.8% |
| | Two clocks | 6.77 | 3.04 | 9.88 | 10.07 | 3.39 | 16.1% |
| | Population curves | 6.67 | 2.90 | 9.70 | 9.90 | 3.40 | 17.4% |
| Continuous | Base | .423 | .231 | .820 | .796 | .200 | 21.0% |
| | Two clocks | .361 | .169 | .687 | .672 | .165 | 35.9% |
| | Population curves | .346 | .158 | .647 | .635 | .157 | 40.5% |
| RMST | Base | 6.73 | 3.30 | 10.89 | 10.81 | 3.17 | 20.4% |
| | Two clocks | 6.23 | 2.82 | 9.63 | 9.39 | 3.04 | 28.4% |
| | Population curves | 6.07 | 2.82 | 9.35 | 9.11 | 3.05 | 33.1% |

The table uses both sources. Each baseline includes the PFN's numeric pathway on notes and a separate learned representation of the dated record. Adding the four curve summaries to **text alone**, using only numbers inferred from the notes, reduced CATE error from 7.28 to 6.69, .426 to .362 and 6.78 to 6.08, respectively. The largest extra benefit of supplying the actual numeric record was in predicting outcomes under each arm.

### What the averages conceal

* **Binary risk calibration.** With both sources, grouped error increased from 3.37 to 3.47 points in arm zero and from 3.07 to 3.34 in arm one. This occurred despite lower individual error and pooled slopes closer to one. For example the arm-one slope moved from 1.11 to 1.09. The group averages can reveal local discrepancies hidden by a single pooled slope. The grouped score also depends on which patients get grouped together and how many there are in each group.
* **Treatment selection.** With the population curves and both inputs, ATE error in the randomized cases was 1.81, .055 and 1.79, compared with 3.69, .217 and 3.57 under treatment selection. Adding curves improved those last three errors from 4.04, .322 and 4.33. The signed mean bias under selection increased in all three cases. Most of the error still differed across studies. A small overall signed bias gives limited reassurance about any one study.
* **Interactions.** With both inputs, the percentage of variation recovered for the localized burden of a single measurement was 35%, 75% and 77%. For two measurements acting together it was −0.5%, 22.8% and 0.8%. For the three-way product it was −0.8%, −0.3% and −0.9%. The confidence in the overall improvement does not extend to these three-way effects.
* **Invented differences.** In the 24 conditions per outcome with no variation in effect, the predicted patient differences nevertheless had root mean squared within-study standard deviations of 1.28, .032 and 1.19. For comparison, in the 120 heterogeneous settings the corresponding spreads were 2.85, .288 and 3.88, against actual spreads of 7.24, .437 and 7.20. In aggregate, useful prediction coexists with large unresolved individual variation.

The evidence favors retaining the small curve summaries when response depends on the pre-treatment trajectory. The [broader study](pfn_transporting_curves_2026-12-20.md) asks how to weight them when the investigator has no indication which part of a record will matter.

## What did modeling the distribution of readings add?

All 432 comparisons had support for the selected follow-up. The 36 replays returned exactly the original scores. Our proposed correction for differences in measurement count had mixed results. Compared with the two-clock representation, it improved CATE error in eight of 18 cancer and outcome comparisons from notes and 11 of 18 with separate measurements. Compared with using the very same distributional features without correction, the correction improved arm error in **zero of 18** and **two of 18**, respectively. The small sample of patients at each visit, serial correlation and genuinely short-lived changes are possible reasons the working model failed.

With the separate numeric record the **uncorrected** distributional summaries improved CATE in 12 of 18 comparisons, ATE in 14, arm prediction in 15 and grouped calibration in 14 compared with the original smooth curves. These are overall errors on the external patients.

| Outcome | Four features per series | CATE | ATE | Arms | Calibration |
|---|---|---:|---:|---:|---:|
| Binary | Population curves | 6.67 | 2.90 | 9.80 | 3.40 |
| | Distribution | 6.60 | 2.71 | 9.49 | 3.30 |
| | Distribution with correction | 6.69 | 2.73 | 9.63 | 3.31 |
| Continuous | Population curves | .346 | .158 | .641 | .157 |
| | Distribution | .344 | .153 | .625 | .149 |
| | Distribution with correction | .355 | .175 | .655 | .160 |
| RMST | Population curves | 6.07 | 2.82 | 9.23 | 3.05 |
| | Distribution | 5.91 | 2.54 | 9.00 | 2.85 |
| | Distribution with correction | 6.11 | 2.70 | 9.27 | 2.90 |

When the only measurements came from text, the uncorrected representation improved arm error in 14 comparisons and calibration in 13. For CATE and ATE the count was nine of 18 in each case. Even with separate measurements the distributional gains were modest. Switches between the three readers in this table matter less than whether a time-dependent signal is included in the first place. The [comparison with visit percentiles](pfn_visit_transfer_2026-12-20.md) tests whether a larger description of the fluctuations carries over across study designs.
