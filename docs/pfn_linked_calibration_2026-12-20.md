# Can a sample of linked histories correct a treatment comparison based on notes?

December 20, 2026 · Development study on synthetic records

When patients with a severe illness preferentially receive a treatment, the outcome in the treated group can reflect both the treatment and their initial severity. A reader that often misses the evidence of severity in the notes can leave some of that selection bias in a treatment estimate. Here we ask what would happen if a study could link a separate record of measurements for a **random subset** of its participants. A person receiving a new prediction still has notes alone.

## Why calibration against observed responses can miss the problem

Let $X$ denote the available notes, $W$ a richer record, $e$ the probability of treatment given the richer information and $m_a$ the mean potential outcome under treatment $a$ given that information. Assume the richer information suffices for adjustment and there is overlap. With $p=E[e\mid X]$, the difference in observed arm means given the notes exceeds the target $E[m_1-m_0\mid X]$ by the signed quantity

$$
\frac{\operatorname{Cov}(e,m_1\mid X)}{p}
+
\frac{\operatorname{Cov}(e,m_0\mid X)}{1-p}.
$$

For example, suppose a severity indicator is equally likely to be $-1$ or $+1$, is invisible in the notes, changes treatment probability from .30 to .70 and changes risk under **both** treatments from .40 to .60. The treatment effect is zero. The observed risks in the two groups are .46 and .54. A model that predicts those risks for everyone can be perfectly calibrated in the observed groups and still report an eight-point benefit on an outcome where higher is better. More patients alone do not eliminate this discrepancy.

## Estimating a correction without counterfactual labels

Each patient contributes a pretreatment chart, a treatment and a single observed outcome. For a given arm $a$, let $m$ be an estimate of the conditional mean for the arm and $s$ an estimate of the probability of receiving it. Consider the score

$$
D=m+\frac{1(A=a)}{s}(Y-m).
$$

Here $m,s$ are functions of the linked measurements and are fitted on other patients. If the corresponding true quantities are $m_*,s_*$, the conditional expectation of this score minus $m_*$ is $(m-m_*)(s-s_*)/s$. This product is zero if either estimate is correct. It can be large when both are poor or the probabilities are small. A more detailed record may itself omit confounders.

Compute a similar score $G$ from the text representation, again on patients excluded from fitting the models. Use all patients with notes to estimate the average of $G$ and a random linked sample to estimate the difference

$$
\widehat{\mu}_a=\bar G_{\rm all} + \overline{(D-G)}_{\rm linked}.
$$

For fixed scores in a held-out fold with uniformly sampled linkage, the expectation over the linkage draw equals the complete-data mean of $D$, even when $G$ is a poor adjustment score. In practice the models for $D$ have to be estimated from linked patients in the other folds. This identity alone cannot eliminate their errors.

If the linked fraction is $r$ in a fold of $n$ people, the sampling variance around that complete-data mean for fixed scores is $(1/r-1)S^2_{D-G}/n$, using the finite-population variance with denominator $n-1$. A simple mean of $D$ on the linked records has the same formula with $S^2_D$. For average effects the relevant scores here are the differences between arms. Whether we gain precision depends on how much residual variation is left. Sampling records preferentially when the chart is unclear would invalidate this simple formula.

## Test on learned measurements in clinical notes

The [historical reader](pfn_trajectory_confidence_2026-12-20.md) predicts the sign of a measurement summary relative to the median. The experimental input is twice the predicted probability of the upper half minus one. We use 216 such predictions per person, eight summaries for each of 27 kinds of dated measurements. The separate record supplies the actual signs in the same anonymous order, with zero for missing measurements. The signal comes from measurements documented before treatment. Neither set of features specifies which histories matter.

The [study driver](../scripts/estimator_lab/linked_studies.py) uses the same six pooled synthetic populations as the [interaction search](pfn_interactions_in_notes_2026-12-20.md). There are 20,480 patients in the study and 3,072 people to predict on. We split the study at random into four equal parts. In each part we link a random eighth or a random quarter, keeping the smaller sample inside the larger one. As a reference we also link the entire study. Every new prediction uses just the notes, even for this reference.

For each fold and input, the [estimator](../oci/representation_lab/linked_calibration.py) learns from the other three folds. It searches the single variables, pairs and triples jointly for associations with treatment and with observed outcomes within each arm. For each product the score sums the squared standardized associations along those three directions. The screening threshold uses a chi-squared reference with three degrees of freedom and a tail area of .05 divided by three times the number of terms at that order. This is a working sparsity rule. Correlation, regularization and sparse counts can change its distribution. Keep at most twelve terms per order. Use regularized linear regressions for assignment and outcome with an unpenalized intercept in each response arm. Clip probabilities to [.045, .955] for inverse weighting and [0, 1] for risks.

To estimate variation between patients, use the arm regressions fitted on the note features. Shift each arm to achieve the proposed mean among patients held out from their own regressions, with clipping at zero and one. Apply the same shift to new predictions. Average the predictions from the four fits. No mean is forced in the new patients.

| Method | Mean used to calibrate each arm | Source of patient-to-patient variation |
|---|---|---|
| Notes | Mean of the note score G | Note regressions |
| Measured | Mean of D among linked patients | Note regressions |
| Augmented | Mean of G plus the linked correction | Note regressions |
| Half | Halfway between Notes and Augmented | Note regressions |
| Transfer | As in Augmented | Regressions fitted on linked signs, applied to predicted signs |
| Subset | As in Measured | Same substitution as Transfer |

We also include the unadjusted observed mean for each arm. Transfer uses a product of predicted signs to approximate the expected product of actual signs. Calibration and conditional independence of the individual signs given the notes would help. They are strong assumptions.

## Prespecified comparisons

The [simulation](../scripts/estimator_lab/linked_conditions.py) uses 200 new parameter draws. Each has five versions of the factor influencing both treatment and baseline response, and two assignment policies. In the main analysis this factor is one measured sign, a pair or a triple. The other two versions use a smooth product with shifted cut points or a product of alternative trajectory measurements. The available signs can omit part of these confounders. One policy assigns treatment with probabilities depending on the shared factor and another predictor. The other randomizes at the same expected treatment frequency. Keep the risks, patients and underlying random numbers paired across policies.

Baseline risk, treatment probabilities, direction and magnitude of confounding and the size of the treatment effect all vary. There are forty draws each with zero benefit, a constant nonzero difference and one-, two- or three-factor modification. A modifier can share measurements with the confounder. The estimator gets neither the assignment policy nor these labels. All fitting uses observed data. [Tests](../tests/test_linked_calibration.py) check the product search by direct enumeration, random sampling, score identities, independent predictions for a new patient and the separation of fit and assessment.

**The main comparison is Augmented versus Notes on the average effect in new patients under selective treatment, with 5,120 linked records and the three sign-based confounders.** Also compare against Measured to separate the benefit of using all patients from having better measurements. Check the arm predictions and calibration, conditional effect error, whether Transfer improves within-study predictions and the behavior under randomization. The [analysis](../scripts/estimator_lab/linked_report.py) resamples parameter draws 2,000 times within each type of effect, retaining paired laws and policies. The resulting percentile ranges describe sensitivity to drawing new mechanisms on these same records.

The independent sampling of linked records, aligned measurement types and favorable representation of the primary confounders are intentional advantages. Real chart review may have none of these properties.

### Reproduction

Prepare the same product study inputs and verify the protocol before running the comparisons. The protocol used here is `0ae872e7768c9a4c90ca6b75662e692151566d1e5fd6de1f32a8bf5f22c738b1`.

~~~bash
d=lab/reader_work/linked
run=(python -m scripts.estimator_lab.linked_studies "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..199}
python -m scripts.estimator_lab.linked_report "$d" --frozen "$key"
~~~

## Findings

**A random sample of records with the right measurements corrected much of the bias in the average benefit. It did very little for identifying which patients benefit most.** We completed all 200 draws. Each row below pools 600 selective-assignment conditions from the three sign experiments at 5,120 linked records. The errors are root mean squares in percentage points. The average refers to the effect across the 3,072 new patients. Within-study error removes each study's average effect from both predictions and truth. Arm calibration compares estimated and true risks in up to ten groups per arm, keeping ties together and weighting by patient count.

| Method | Average effect | Patient effect | Within study | Risk A | Risk B | Calibration A | Calibration B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unadjusted | 9.12 | 12.14 | 8.01 | 16.32 | 16.35 | 4.64 | 4.74 |
| Notes | 4.37 | 7.60 | 6.22 | 10.48 | 10.59 | 2.59 | 2.79 |
| Measured | 1.39 | 6.38 | 6.22 | 10.30 | 10.36 | 1.71 | 1.73 |
| Augmented | **0.83** | **6.28** | 6.22 | **10.27** | **10.33** | **1.52** | **1.56** |
| Half | 2.22 | 6.61 | 6.22 | 10.31 | 10.39 | 1.81 | 1.93 |
| Transfer | 0.83 | 6.34 | 6.28 | 10.64 | 10.68 | 2.52 | 2.49 |
| Subset | 1.38 | 6.43 | 6.28 | 10.67 | 10.71 | 2.63 | 2.60 |

The change in average effect error for Augmented relative to Notes was −3.54 points [−3.93, −3.14] and relative to Measured was −0.56 [−0.65, −0.46]. The change in patient effect error relative to Notes was −1.33 [−1.57, −1.10]. All of that improvement to the displayed precision came from correcting the average. Transfer changed within-study error by +0.06 [−0.01, +0.14]. Its pooled arm error rose by 0.13 [0.07, 0.19] compared with Notes.

With linked records on one patient in eight, one in four and everyone, average effect error for Augmented was 1.05, 0.83 and 0.72 points. For Measured the corresponding errors were 1.94, 1.39 and 0.72. In the quarter sample, the difference between the two effect scores retained about 12% of the variance of the linked effect score. This is why the notes could help with precision even though using them alone gave biased estimates.

### When linkage failed

| Source of confounding | Notes | Augmented |
|---|---:|---:|
| One measured sign | 3.02 | 0.83 |
| Pair of measured signs | 4.30 | 0.83 |
| Triple of measured signs | 5.44 | 0.83 |
| Smooth interaction with shifted thresholds | 2.10 | 2.00 |
| Alternative trajectory summaries | 7.69 | 8.02 |

These are average effect errors with 5,120 linked records and selective assignment. For the last two mechanisms jointly, the change in error was +0.21 [+0.16, +0.26]. Randomized treatment with the first three mechanisms gave 0.70 for Notes and 0.73 for Augmented.

The practical lesson is to verify what the extra measurements can resolve. In the favorable cases they contained precisely the signs which could explain selection. If treatment decisions instead used changes over time absent from those measurements, even perfect linkage could leave substantial confounding. The experiment is evidence for a study design when such measurements exist. It does not establish that a particular clinical data source is sufficient.

## Can learning where confounding remains improve predictions for individuals?

The first correction shifted each treatment arm's mean by a constant. Consider a second case where the study records leave out some measurements for half the participants. The first group may have well measured prognosis, and the second much less. Under selective prescribing, the difference in observed outcomes between treatments could be biased more in the second group. A constant correction would leave this difference in place.

### A working model of information missing from the notes

A sign $W_j$ in a linked record takes values $-1,0,1$. Zero means that the measurement is missing. Using links from the training folds, estimate its conditional mean $u_j$ and second moment $v_j$ given the estimated sign in the notes. Use 16 equal-width bins and a separate bin for zero. Shrink deviations of the mean from the input and the estimated missing fraction toward zero with a weight of 32 patients. Restrict the moments to $|u_j|\le v_j\le1$.

For products of signs indexed by sets $S,T$, conditional independence given the reader estimates would give

$$
\operatorname{Cov}(W_S,W_T\mid X)=
\prod_{j\in S\triangle T}u_j
\left(\prod_{j\in S\cap T}v_j-\prod_{j\in S\cap T}u_j^2\right).
$$

Here $W_S=\prod_{j\in S}W_j$. A variable appearing in both products contributes its second moment to the expected joint product. All remaining factors appear once. The expression is exact for this working model. Real measurements can remain dependent after observing the chart.

The linked regressions predict treatment and both outcomes using sums of these products. Multiply the corresponding coefficients by this covariance and sum over the fitted terms. For treated patients, divide the result by the estimated treatment probability. For controls, divide it by the negative of the estimated control probability. This estimates the two biases in the first equation in this report. We use the underlying linear functions for the covariance and clip fitted probabilities, another approximation near the boundaries.

### Learning from a quarter of the patients

For each arm let $R$ indicate linkage, $r$ its probability and define

$$
Z=G+\frac{R}{r}(D-G).
$$

The mean over study patients equals the Augmented estimate. Under random linkage within held-out folds and with functions fixed outside each fold, $Z$ also has conditional expectation $E[D\mid X]$. This gives a noisy training target for variation across patients. Its use depends on the quality of the adjustment using the linked records.

The [model](../oci/representation_lab/conditional_linkage.py) has three possible shapes for each treatment arm.

1. Use the original regression on reader estimates.
2. Project the model from linked patients onto the estimated conditional moments of the measurements.
3. Subtract the predicted bias from the original regression on the reader estimates.

Use predictions made on separate folds. For the outcome midpoint and treatment effect separately, regress the corresponding components of $Z$ on these three proposals with a free intercept, nonnegative weights and sum at most one. Any remaining weight goes to a constant. Clip combined predictions to the feasible risk range and shift both arm levels by the same procedure used for Augmented. Repeat without the bias model to check what the explicit covariance calculation adds. The fitted coefficients use factual outcomes, so they must be evaluated on new patients.

### Comparison

The [experiment](../scripts/estimator_lab/linkage_heterogeneity.py) uses another 100 draws of the mechanism parameters with the original patients and 5,120 randomly linked records out of 20,480. For each draw retain the original note scores, then mask them unequally in a paired second comparison. Assign half the study patients and half the prediction patients at random to sparse records. For each of these patients independently retain each measurement type with probability one quarter, setting every score for the other types to zero. This simulates missing groups of readings after extraction. It does not simulate changes in the writing of the notes.

Treatment, factual outcomes and actual benefit stay fixed between the two comparisons. Each new prediction uses only the available note scores. The assignment to sparse records, measured signs of new patients, mechanism, chosen measurements and true arm outcomes are unavailable to the estimator. The [tests](../tests/test_conditional_linkage.py) check both bias signs against exact enumeration, equality with the earlier estimators, predictions independent of other new patients and the constrained fit.

Compare the three-shape blend with Augmented primarily on **within-study benefit error under selective treatment in the sparse-record comparison** for the three sign mechanisms. Also measure error in the contrast in mean benefit between the two documentation groups. Check performance with randomized assignment and the two alternative confounding mechanisms separately. Report 95% sensitivity ranges using 3,000 resamples of paired draws within effect type. Each resample keeps the paired methods and confounding laws together within each comparison.

The protocol digest is `4c8b88c380bd99244eeea78f4905a1c30ad581e1cfeccc3d20fac1df03b661e2`.

~~~bash
d=lab/reader_work/linkage
run=(python -m scripts.estimator_lab.linkage_heterogeneity "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..99}
python -m scripts.estimator_lab.linkage_summary "$d" --frozen "$key"
~~~

### What changed for individual patients?

**Most of the improvement went to patients with more complete records.** The primary blend reduced error in the differences among patients by .25 percentage points. The linked measurements already did most of what could be achieved for the average. A simpler blend that omitted the explicit bias formula performed at least as well on individual benefit and made fewer errors in the contrast between documentation groups.

The table summarizes 300 conditions with selective prescribing based on one, two or three signs and uneven documentation. The same 100 draws underlie the three versions of confounding. All entries are root mean squared errors in binary percentage points. Within removes the mean treatment effect in each study before computing error. Sparse and Regular are CATE errors in the two equally sized groups. Gap measures error in the estimated difference between their average benefits.

| Method | CATE | ATE | Within | Sparse | Regular | Gap | Arm error | Calibration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Notes | 9.79 | 6.76 | 7.07 | 10.33 | 9.21 | .44 | 13.64 | 3.76 |
| Augmented | 7.13 | .90 | 7.07 | 7.84 | 6.35 | .44 | 13.20 | 1.53 |
| Apply the explicit bias correction alone | 7.71 | .90 | 7.66 | 8.26 | 7.12 | 3.81 | 13.26 | 1.75 |
| Blend without the explicit correction | **6.87** | .90 | **6.81** | **7.79** | **5.80** | **.28** | 13.10 | 1.51 |
| Full blend | 6.88 | .90 | 6.82 | 7.80 | 5.81 | .56 | 13.10 | **1.49** |

The primary difference in within-study error for the full blend versus Augmented was −.251 points, with a paired resampling range of −.296 to −.210. Arm error fell by .107 points, calibration error by .043, and ATE error moved by less than .001. Because half the patients were in each documentation group, we can decompose the change in squared CATE error by comparing each group's contribution. **93% of the reduction came from the regular group.** The corresponding fraction for the simpler blend was 91%. These fractions concern improvements beyond the Augmented estimator. Both groups had benefited from correcting the overall average.

The simpler blend reduced within-study error by .263 points compared with Augmented [−.309, −.220]. Adding the bias term to it improved pooled arm calibration by .028 points but increased the error in the group gap by .279 [.120, .444]. With zero true effect, the simpler blend reduced the spurious standard deviation of patient effects from 1.82 to .51 points. It also increased the share of variation recovered for true three-way effects from 6.8% to 12.7%. Most of the person-to-person differences still eluded the estimator.

With all the original note scores available, within-study error for Augmented, the simpler blend and the full blend was 6.08, 5.64 and 5.65. Under randomized assignment with uneven documentation it was 6.98, 6.78 and 6.79. When the missing confounder was a change over time that the linked signs did not adequately describe, both Augmented and the full blend had roughly 8.6 points of average-effect error. The benefit of linkage still depends on what the extra measurements tell us about treatment choice.

For the next comparison I would keep the two-component blend. I would track accuracy separately for patients with fewer measurements, since an improvement in the pooled score can almost entirely bypass that group. The resampling calculations vary the simulated treatment questions and condition on these patients and these fitted readers.
