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
