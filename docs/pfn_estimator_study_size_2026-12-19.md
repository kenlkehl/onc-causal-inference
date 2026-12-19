# Does more data reveal who benefits when the average effect is small?

An average near zero can arise for two different reasons. One treatment may have no effect, or a large benefit for some people may offset harm for others. This development test probes whether a model can distinguish those possibilities. It is a study of the treatment estimator with tabular measurements. No text reader is involved.

## Is a calibration fix enough?

In the repository's [clinical challenge](../oci/tabular_pfn/unified_challenge.py), 24 populations each have an observational and a randomized treatment policy. Each study has 1,280 context patients, 128 new patients and 32 or 500 shuffled columns with missing measurements. The simple binary characteristic whose sign determines treatment response can act alone or in combination with a second measurement. The response can follow a risk difference, risk ratio or odds ratio model. These choices are hidden from the estimator. At the extremes of the randomized design only about 6% of patients receive the less common treatment.

A failure on the sign-reversing binary cases motivated the analysis below. The intermediate model used a pool of 8,192 broad and 2,048 limited-support studies with the overlap adjustment for binary outcomes. The true within-study spread was **6.50 percentage points**, the predicted spread was **0.65**, and the correlation was **0.036**. Multiplying the predictions by ten would exaggerate errors on the wrong people.

Let $d$ be the true benefit and $p$ the prediction, each centered separately within its study. Use $E$ to average first over patients, then equally over studies. The reduction in squared error over a common benefit for any scalar $b$ is

$$
G(b)=\frac{2bE[pd]-b^2E[p^2]}{E[d^2]}.
$$

At its maximum this equals the squared correlation, provided the two variances are positive. Even choosing a multiplier after seeing all of the answers could explain only **0.13%** of variation in this example. The original gain was −0.29%. The same diagnostic on continuous outcomes gave a maximum of 22.08% versus an achieved 21.92%. For restricted survival it gave 23.15% versus 22.38%.

There is a second diagnostic on the frozen component predictions. Let $U$ contain orthonormal columns spanning the distinct directions in the centered patient effect vectors of the 14 component estimators. In a particular study the fraction of centered target variation that lies in this span is $\lVert U^T d\rVert^2/\lVert d\rVert^2$. This is an optimistic upper bound for any linear combination before bounding arm means. The code calculates the projection energy for evaluation only. It produces no adjusted predictor. Even if the truth were randomly shuffled within a study, the expected fraction would be $\operatorname{rank}(U)/(n_{query}-1)$, since the permutation covariance is isotropic on the mean-zero subspace. This matters with only 128 query patients.

The binary sign-reversal studies had **28.4%** of target energy in the component span versus **6.5%** expected by permutation, weighted by true variation. Some additional information may therefore exist in the collection of fitted effects. This figure assumes arbitrary positive and negative weights for every study chosen with perfect hindsight, and includes accidental alignment. It gives no lower bound on what could be learned with factual observations.

## Separate study size from dimensionality and treatment allocation

Reuse the 24 sets of population parameters. Draw a new group of 20,000 context and 512 prediction patients per population. Within each population use nested contexts of the first 1,280, 5,000 or 20,000 people. All are scored on the same 512 new patients. Draw 8, 32 or 500 measured variables with the original missingness. Eight is the narrowest available study, including a distractor. No variable roles or order information enter the fit. The original eight columns and their missingness are common to all widths. The identity and positions of the additional distractors can change with width.

Compare three policies on these people. The observational policy is the original covariate-dependent assignment. The randomized policy uses its population's prespecified intercept, corresponding to about 5.7%, 50% or 94.3% treated. The balanced policy uses 50% for everyone. The latter two use the same random uniforms. Where they coincide we fit once and carry the same result into both policy summaries. Each response uses the same patient-level uniform variate throughout. Assignment and the binary arm probability determine whether the event occurs. No training or context patient supplies two responses.

Evaluate an exact zero effect alongside the sign-reversing law. Report the variation in predicted benefit under the null. For sign reversals report the centered gain above, accuracy of individual and average effects, and arm errors. Separate questions apply to a categorical state expressed through text, where missing or ambiguous documentation can further reduce the recoverable signal.


## Reproduction

Use the [training instructions](pfn_estimator_rebuild_2026-12-19.md) for the final model. For the intermediate diagnostic, fit the same specification using the first 8,192 and 2,048 studies respectively. Apply the same binary overlap adjustment.

~~~bash
python -m scripts.estimator_lab.banks 0 --parts 1 --panel clinical --blocks 24 --broad
python -m scripts.estimator_lab.span_check clinical 24 lab/robust_8192_2048_or100_0_0.npz lab/span_clinical_dev
model=robust_16384_6144_or100_0_0
python -m scripts.estimator_lab.banks 0 --parts 1 --panel dose --blocks 24 --broad
python -m scripts.estimator_lab.banks --panel dose --blocks 24 --broad \
    --weights "lab/$model.npz" lab/robust_16384_6144.npz --out lab/dose_bfull
python -m scripts.estimator_lab.dose "$model" robust_16384_6144 common
python -m scripts.estimator_lab.span_check dose 24 "lab/$model.npz" lab/span_dose_final
~~~

## What happened as the study grew?

**In this simulation, 500 inputs did not prevent useful prediction with 20,000 people.** The model could recover about 59% of the variation in benefit under balanced randomization and 42% under the observational policy. It still struggled to distinguish true effects from noise in the small samples. The table holds the width at 500. It uses the final treatment model with training on 22,519 studies. Each line includes the same 24 populations and query patients. Errors and standard deviations are percentage points.

| Context | Treatment policy | CATE | ATE | Arm error | Predicted spread | Personalization gain |
|---:|---|---:|---:|---:|---:|---:|
| 1,280 | Half randomized to each arm in expectation | 6.46 | 1.84 | 8.66 | 1.19 | 7.6% |
| | Observational | 6.86 | 2.72 | 8.58 | .72 | 4.4% |
| | Randomized at varying rates | 7.08 | 2.90 | 9.07 | .62 | −.5% |
| 5,000 | Balanced | 4.86 | .92 | 6.55 | 4.12 | 45.1% |
| | Observational | 5.59 | 1.14 | 6.80 | 2.63 | 27.8% |
| | Randomized at varying rates | 5.98 | 1.05 | 6.91 | 1.96 | 16.4% |
| 20,000 | Balanced | 4.16 | .60 | 5.48 | 4.91 | 59.2% |
| | Observational | 4.94 | .52 | 5.70 | 4.82 | 41.7% |
| | Randomized at varying rates | 4.75 | .74 | 5.69 | 4.32 | 46.9% |

True spread was 6.44. Under balanced randomization, 22 of 24 populations had lower centered error at 20,000 than at 1,280. This occurred in 19 of 24 for each of the other two policies. Omitting one population at a time put the respective gains at 20,000 between 56.7% and 61.8%, 37.1% and 44.2%, and 42.5% and 49.7%. These are sensitivity ranges. Conditions share patients within a population.

Adding 492 columns mattered most at the smaller sample sizes. Under balanced randomization, narrowing the input to eight raised gain from 7.6% to 25.5% at 1,280 and from 59.2% to 61.7% at 20,000. Even at 20,000, learning a sign reversal that involved thresholding a second measurement was difficult. Gain under balanced randomization was 50.2% for thresholds and 83.5% for the single binary modifier after averaging across widths. These correspond to ten and four distinct populations. The sizes of the effects and baseline risks differed too.

**Apparent treatment differences still appeared when the true effect was zero.** At 500 inputs and 20,000 patients, the standard deviation of predicted effects under the null was .55 for balanced, .94 for observational and .20 for varying randomized assignment. The CATE errors were .80, 1.04 and .74 respectively. Average effect error alone hides some of this problem.

### Would rescaling the final prediction help?

At 500 inputs with balanced randomization, correlation between predicted and true within-study benefit rose from .30 at 1,280 people to .67 at 5,000 and .77 at 20,000. At 20,000 the gain would change from 59.16% to 59.17% if allowed to choose the best common rescaling factor in hindsight. With observational treatment it would change from 41.70% to 42.62%. Scale alone explains little of the remaining shortfall.

The [projection diagnostic](../scripts/estimator_lab/span_check.py) asks how much variation in the true benefit is present anywhere in the 14 component forecasts. Under balanced randomization at 20,000, even allowing a separate arbitrary linear combination on the scoring patients for each study explains 63.92% of the variation. The corresponding number for observational treatment was 55.75%. A predictor designed to improve on those numbers across these same patients must include new directions of variation or combine the forecasts nonlinearly. Using the score labels to measure the span makes this an optimistic diagnostic. The fitted combination never sees these labels.

## Limits from what the chart records

There are two separate costs. Learning to recognize the relevant feature in a study becomes easier with more data. Recovering its missing value for a particular new patient need not become easier.

The binary characteristic that determines the direction of benefit is independent of the patient's other measurements by construction. It was hidden for 14.1% of the query patients. For the paired binary case there is also a second independent indicator. Suppose we gave an ideal observer all parameters, all nonbinary measurements, the correct roles, and all visible sign indicators. Even that observer must guess the remaining signs. This gives a lower bound on expected MSE. The [calculation](../scripts/estimator_lab/dose_limits.py) is done outside the estimator. It outputs only summaries.

Write the effect as $a_i+b_i G_i$, or $a_i+b_i G_i H_i$ for a product of two signs. The coefficients are half the sum and half the difference of the two possible effects given the remaining patient information. This allows nonlinear links and varying absolute risk differences. Each binary column has exactly half positive signs among the new patients. If its $m$ missing signs must add to $s$, each has conditional mean $s/m$. For two distinct missing signs the conditional mean of their product is $(s^2-m)/(m(m-1))$, obtained by squaring their sum. Missing signs within a column are dependent. Given the masks, the two indicator columns have independent permutations.

Let $K$ be the resulting conditional covariance of the vector of effects for the $q$ query patients. The minimum expected MSE for patient benefit is $\operatorname{tr}(K)/q$, the minimum MSE for the average is $\mathbf{1}^\top K\mathbf{1}/q^2$, and the difference is the minimum centered MSE. [Tests](../tests/test_dose_limits.py) compare this calculation with enumerating every compatible sign vector. Pooling conditional expectations of squared errors and variances before taking their ratio gives these limits.

| Modifier | Populations | Minimum patient RMSE | Upper limit on gain |
|---|---:|---:|---:|
| Single binary | 4 | 2.55 | 84.8% |
| Two binary | 3 | 2.35 | 75.2% |
| Binary × smooth | 7 | 2.02 | 87.2% |
| Binary × threshold | 10 | 2.63 | 87.1% |
| All | 24 | 2.42 | 85.9% |

The analogous lower bound on average effect RMSE was just .092 points. **Excellent average effect prediction can coexist with appreciable uncertainty about which treatment helps an individual.** These are expected bounds under repeated masking-compatible sign assignments. A finite simulation can cross a bound by chance. Actual inference also faces missing nonbinary measurements, confounding and an unknown response function.

## Limits from weak treatment signals

We can isolate the search problem under especially favorable conditions. Reveal all complete measurements and the outcome laws except which of the exchangeable binary indicators determines the sign. Draw this identity uniformly among the possible columns or unordered pairs. The 500-input version includes 126 candidate binary columns, giving 7,875 pairs. We calculate an information bound under independent random shuffling and outcome draws, conditional on the other patient characteristics and assignments. The model never receives this information. The calculation concerns exact identification of the active sign variables, a different goal from minimizing CATE error.

At patient $i$ let $p_+,p_-$ be the two possible treated risks. Let $h$ be binary entropy in nats. The two signs have equal marginal probability. The additional information from one treated binary observation is bounded by

$$
h((p_++p_-)/2)-[h(p_+)+h(p_-)]/2.
$$

Averaging over random indicator columns gives this upper bound even when signs are dependent across patients. To see this, bound the entropy of the vector of responses given the observed covariates by the sum of marginal entropies, allowing the marginal mixture to average over signs. Conditional on the active identity and complete measurements the responses are independent. Controls contribute zero in this calculation because the known control risk is independent of the sign. This special assumption makes the bound optimistic. In actual studies the control risk is unknown.

Call the sum $I$ and the number of choices $M$. Any estimator's probability of error $e$ must satisfy $h(e)+e\log(M-1)\geq\log M-I$ by [Fano's inequality, Theorem 5.3](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/5d8f16adc3385c9ff2975b121bd620e4_MIT6_441S16_course_notes.pdf#page=54). Invert on $[0,1-1/M]$ to upper-bound the probability of success.

The entries count populations out of 24 where even this upper bound on exact identification fell below 50%.

| Context | Balanced | Observational | Randomized at varying rates |
|---:|---:|---:|---:|
| 1,280 | 6 | 12 | 12 |
| 5,000 | 2 | 6 | 5 |
| 20,000 | 1 | 2 | 3 |

At 20,000 under balanced randomization the bound was uninformative in 22 populations. That leaves room to improve. It does not prove near-perfect learning is possible. This exercise has at most two explicit modifiers drawn from a small class. Discovering three factors hidden in a distributed text representation can be harder.

Run the analytical calculations using the same 24 seeds.

~~~bash
python -m scripts.estimator_lab.dose_limits lab/dose_limits
~~~
