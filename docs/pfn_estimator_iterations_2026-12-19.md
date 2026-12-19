# Can a neural network learn to fit an unfamiliar study?

This development experiment asks where treatment interactions go missing. Did the model see the right signals? Could it infer the treatment difference from them? Does an improvement carry over when patient characteristics are embedded in text? The answers matter separately. A perfect regression on the wrong inputs cannot find a missing interaction. A more inclusive search can overwhelm a small study with plausible noise.

## An interaction with no marginal evidence

Consider a binary outcome and three independent, equally likely signs $F,G,H$ among 32 or 500 measurements. The [test generator](../scripts/estimator_lab/challenge.py) uses

$$
P(A=1\mid X)=.5+.3FG,\qquad E[Y\mid X,A]=.5+.135GH+d(A-.5)FH.
$$

The patient effect is $dFH$. In the observational population,

$$
E[(2A-1)(Y-.5)\mid X]=(.081+d/2)FH.
$$

The first term comes from multiplying the assignment and baseline risk patterns. For $d=-.162$ it exactly cancels the treatment interaction. More patients cannot turn that particular score into a useful signal. The same test with the sign reversed is much easier. Only the evaluator has these equations.

With $e=E[A\mid X]$ and $m=E[Y\mid X]$, a different score satisfies

$$
E[(A-e)(Y-m)\mid X]=e(1-e)dFH.
$$

Here $e(1-e)=.16$. Fitting only the individual columns misses both nuisance interactions in the population. The [second search](../oci/learned_study/rescreen.py) fits each nuisance on one half of the study, allowing pairs and triples, then constructs additional scores on the other half. It exchanges halves and pools these scores to propose terms. Centering on an estimated constant effect helps when treatment has a large overall effect. With estimated nuisance models the equality above need not hold. The searches and subsequent regressions use the same outcomes, so ordinary inference after selection would be inappropriate.

In 24 settings with 2,048 or 5,000 patients, the first search retained a nearly perfect proxy for the correct pair in **0 of 24** cancellation cases. The additional scores brought that to **21 of 24**. Both recovered it in all 24 cases with the opposite sign. The [diagnostic](../scripts/estimator_lab/rescreen_probe.py) looks for squared correlation above .90 with the simulated effect in 512 new patients. It runs separately from the estimator. Repeating a simulated population with three values of $d$ makes 72 cases, with 24 independent draws.

## What is learned

The study supplies factual outcomes and treatments for its context patients, pretreatment measurements and an endpoint definition. The model estimates both arm means for each query patient. The fitted function for one query has no dependence on which other patients are queried. RMST uses the same [follow-up adjustment](../oci/estimator_lab/censor.py) as the ensemble. Unmeasured confounding or dependent censoring can invalidate a causal interpretation.

The [search](../oci/learned_study/search.py) examines all pairs and all triples of the working coordinates. It retains up to 128 main terms, 32 additional terms such as missingness and curvature, 32 pairs and 32 triples. A triple need not have a promising individual member or pair. It still has to win a competition with the other triples. A dense rotation can spread a true interaction across many products.

The [network input](../oci/learned_study/evidence.py) contains within-arm means, covariance matrices, cross-products with the observed response and measures of imbalance, redundancy and search size. There are no feature names, tags for causal roles or labels of the simulated laws. The order of a candidate term is available. The learned weights are shared across terms and treatment labels. We compare four ways of estimating all the coefficients.

* [Simultaneous updates](../oci/learned_study/network.py) recompute each term's association after subtracting the predictions of the other terms. A neural network chooses shrinkage separately for shared prognosis and differences. A step length based on joint prediction change limits the effect of updating correlated terms at once.
* [A small additive model](../oci/learned_study/posterior.py) uses eight components. In each component many possible terms compete for posterior weight, including the possibility of no contribution. The component can prefer effects common to both arms, effects specific to one arm or effects in opposite directions. The components are updated sequentially.
* [Joint regression](../oci/learned_study/coupling.py) chooses all the penalties together and solves for all coefficients simultaneously. Repeated passes let the network respond to how much evidence for each feature remains after accounting for all the others. This directly addresses multiple clinical measurements carrying the same information.

* [Paired regression](../oci/learned_study/mixture.py) evaluates each term under several possible relationships between its two arm slopes, including a very small effect, a common prognosis term, a treatment contrast and a slope in just one arm. It combines those possibilities and solves again jointly.

We compare with the [frozen ensemble](pfn_estimator_training_2026-12-18.md), which combines several more elaborate fits. It uses a different training sample and computational budget. The comparison tests the complete approaches.

## How the joint regression works

Write the slopes as $b_0=m-\delta/2,\ b_1=m+\delta/2$. Within each arm center measurements and responses, then divide by the observed response SD with a variance floor. Call the resulting designs $X_0,X_1$ and stacked responses $y$. Define

$$
Z=\begin{bmatrix} X_0 & -X_0/2 \\ X_1 & X_1/2 \end{bmatrix},
\quad K=L^{-1}Z^\top Z L^{-1},\quad a=L^{-1}Z^\top y.
$$

$L$ is a diagonal matrix of column scales with small variances floored. For a fixed vector of log variances $\ell$, a Gaussian working model on the scaled coefficients gives the mean

$$
z=(K+\operatorname{diag}(e^{-\ell}))^{-1}a.
$$

Here $g=\mathrm{sigmoid}(\ell)$, $D=\operatorname{diag}(\sqrt g)$ and $B=I+D(K-I)D$. The equivalent solve $z=DB^{-1}Da$ stays regular for duplicate columns because $B=I-D^2+DKD$ and every $g_j<1$. We cap $\ell$ at 5, so the smallest eigenvalue is at least $1/(1+e^5)$ in exact arithmetic.

For $s_j=g_j(B^{-1})_{jj}$, the posterior marginal has mean $z_j$ and variance $s_j$. Dividing its density by the prior density leaves a Gaussian likelihood in coordinate $j$ with natural parameters

$$q_j=z_j/s_j,\qquad J_j=1/s_j-e^{-\ell_j}.$$

Thus one factorization gives a conditional score and precision for every term, integrating over the other terms under their current priors. The next pass uses these summaries, with floors for weak directions and a pooled residual scale adjustment. The [tests](../tests/test_estimator_coupling.py) check this result against a direct patient-space calculation integrating out the other coordinates one term at a time. The Gaussian calculation is exact for fixed inputs and penalties. A selected dictionary, inferred variances and binary or censored observations make this a learning algorithm. $s_j$ is unsuitable as a clinical uncertainty estimate.

## Independent factual supervision

For each [synthetic training study](../scripts/estimator_lab/training_data.py) we use one extra randomized observation in each of 1,024 new people. The [randomized loss identity](pfn_estimator_training_2026-12-18.md) applies separately to the midpoint and difference between arms, both individually and in the average of these patients. The extra person supplies one treatment and one outcome, with complete follow-up for RMST. Only the loss can access these observations. The predictor in a new study receives none of them.

The loss uses weights 1 and 1.4 for the individual midpoint and difference, and 1 and 3 for their averages. All are in units of the factual context response SD before squaring. The bounded outcomes have an SD floor of .05 of their range. Training scores can be negative because constants independent of prediction have been dropped. We fit 3,584 study episodes and select an epoch using 512 other episodes. Context sizes range from about 850 to 6,500 and the initial training runs restrict the raw width to at most 128. Width 500 in evaluation tests extrapolation. CATE and both arm means on the development panels are scored separately against simulator means with no use of those means in the fitting loss.

## Why keep a pair of slopes together?

A small estimate of the difference between arms can have two very different explanations. The data may support essentially identical prognostic slopes in the two arms. Or the study may have too few patients in one arm to resolve a difference. In the latter case, deciding whether to borrow the slope of the larger arm guides both baseline risk and treatment effect.

For one feature use a two-coordinate version of the likelihood above. Write its log likelihood, up to a constant and working noise variance, as $q^\top b-b^\top Jb/2$. For each candidate prior covariance $V_k$ compute

$$
G_k=(J+V_k^{-1})^{-1},\qquad
r_k=\frac{q^\top G_k q}{2\sigma^2}
-\frac{1}{2}\log\det(I+V_kJ).
$$

The prior on the pair in this calculation is $N(0,\sigma^2 V_k)$. Under a Gaussian model with these fixed inputs, the posterior mixture weights are proportional to $\pi_k\exp(r_k)$. If $G=\sum_k w_kG_k$, the mean under those weights is $Gq$. Replacing the mixture by the single precision $G^{-1}-J$ preserves this *local mean*, since solving with the added precision gives $Gq$ again. It discards higher moments. When terms are independent in the likelihood, this gives the exact mean for fixed independent Gaussian mixtures and fixed noise.

In the experiment, the network also learns prior weights and a multiplier on the log evidence using context data. It exchanges these summaries between correlated features over three updates. The exact Gaussian identity guides the architecture. It does not guarantee posterior calibration. The [tests](../tests/test_estimator_paired_mixture.py) check agreement with explicit Gaussian mixtures, exchange of treatment labels, overlapping features and backpropagation.

## What fixed the cancellation?

Each column covers 24 cases. Gain is the percentage reduction in centered treatment-effect squared error relative to a constant treatment effect. The null column gives the spread of predicted effects in percentage points when nobody benefits.

| Model | Cancellation gain | Reinforcement gain | Null SD |
|---|---:|---:|---:|
| Simultaneous updates, first search | −0.6% | 96.2% | 1.02 |
| Same weights, second search | 57.2% | 96.2% | 1.03 |
| Simultaneous updates trained with second search | 55.4% | 96.2% | 0.96 |
| Eight components trained with first search, scored with second | 68.3% | 89.3% | 1.12 |
| Eight components trained with second search and truncated gradient | 61.6% | 88.7% | 0.78 |
| Joint regression | 60.7% | 90.4% | 1.04 |
| Paired regression | 78.4% | 91.2% | 1.07 |
| Ensemble | 88.7% | 96.5% | 0.02 |

The change in the search alone recovered 58 percentage points. Among the joint fits, keeping prognosis and treatment evidence together recovered a further 18 points. These are development results on the specific failure we set out to understand. Neither the task nor the architecture was chosen blind to this example.

## Does this help with other problems?

Use the same patient features and treatment assignments for each pair. The [hard challenges](../scripts/estimator_lab/challenge.py) span tabular and distributed inputs. The clinical challenges include missing measurements in 1,280 context patients. The [learned history reader](pfn_estimator_learned_inference_2026-12-19.md) supplies 128 coordinates from the notes of 4,096 context and 512 new patients in each of six development cohorts. Each entry compares **paired regression / ensemble**. Error is root mean square in percentage points for binary outcomes, reference noise units for continuous outcomes and percent of the horizon for RMST. The arm column pools errors in the two patient means. Calibration pools errors of mean predictions in within-arm groups of similar risk.

| Panel and outcome | Cases | Gain (%) | CATE | ATE | Arm | Calibration |
|---|---:|---:|---:|---:|---:|---:|
| Hard, binary | 216 | 59.9 / 70.7 | 8.41 / 7.52 | 4.62 / 4.53 | 10.50 / 9.07 | 4.21 / 3.80 |
| Hard, continuous | 216 | 53.1 / 67.0 | .33 / .29 | .21 / .20 | .59 / .45 | .17 / .16 |
| Hard, RMST | 216 | 62.9 / 75.9 | 8.26 / 6.80 | 4.61 / 3.96 | 9.43 / 7.76 | 3.92 / 3.36 |
| Clinical, binary | 192 | −16.8 / 1.8 | 5.61 / 5.14 | 3.37 / 3.08 | 7.78 / 8.00 | 3.73 / 3.83 |
| Clinical, continuous | 192 | 18.4 / 15.5 | .26 / .25 | .14 / .12 | .41 / .40 | .15 / .14 |
| Clinical, RMST | 192 | 15.0 / 15.8 | 5.87 / 5.86 | 2.87 / 2.89 | 7.68 / 7.83 | 3.56 / 3.62 |
| Histories, binary | 30 | 9.3 / 18.3 | 7.77 / 7.47 | 2.11 / 2.33 | 12.86 / 12.98 | 2.56 / 2.60 |
| Histories, continuous | 30 | 20.3 / 28.9 | .28 / .26 | .09 / .09 | .58 / .61 | .09 / .10 |
| Histories, RMST | 30 | 18.4 / 34.2 | 9.22 / 8.40 | 1.66 / 2.07 | 11.44 / 11.49 | 2.43 / 2.46 |

The paired calculation helps distinguish certain treatment interactions from baseline risk. Its gains on that controlled problem did not displace the ensemble on unfamiliar interactions. In the note cohorts it improved some average effects and arm estimates while recovering less of the between-patient differences. We also tested [training directly on the reader's outputs](pfn_estimator_history_training_2026-12-19.md).

## Reproducing the comparison

Use the same research environment as the [ensemble](pfn_estimator_rebuild_2026-12-19.md), with the cached estimator, patient inputs and comparison studies under `lab/`. The two training sets use the same simulated studies. Both parts are required for each set.

~~~bash
mkdir -p lab/iter
python -m scripts.estimator_lab.rescreen_probe lab/iter/screen.csv
for part in 0 1; do
    python -m scripts.estimator_lab.neural_moments lab/evidence/pilot "$part"
    python -m scripts.estimator_lab.neural_moments lab/evidence/rescreen "$part" --refine
done
learn=scripts.estimator_lab.neural_study_fit
python -m "$learn" lab/evidence/pilot lab/learners/initial --epochs 45 --rate .001
python -m "$learn" lab/evidence/pilot lab/learners/components \
    --components 8 --width 32 --steps 3 --epochs 26 --rate .002
data=lab/evidence/rescreen
python -m "$learn" "$data" lab/learners/refined --epochs 45 --rate .001
python -m "$learn" "$data" lab/learners/slots --components 8 --width 32 --steps 3 \
    --truncate --epochs 35 --rate .001
python -m "$learn" "$data" lab/learners/joint --joint --steps 3 --epochs 45 --rate .001
python -m "$learn" "$data" lab/learners/paired --paired --steps 3 --epochs 45 --rate .001

evaluate_panel () {
    local panel=$1 last=$2
    local work=lab/iter/paired
    local args=("$work/$panel" "$panel" $(seq 0 "$last") --variants paired joint refined
        --refine --cache lab/iter/cache)
    python -m scripts.estimator_lab.neural_study_eval "${args[@]}" --fit-reference
    python -m scripts.estimator_lab.neural_study_eval "${args[@]}" --report "$work/summary_$panel"
}
evaluate_panel cancel 23
evaluate_panel hard 11
evaluate_panel clinical 23
evaluate_panel charts 5
~~~

For the search comparison use `--variants initial components` with and without `--refine`, writing to separate directories. The trained second search can also use `--variants slots refined`. The reference in this experiment denotes the ensemble. For histories the two reader names are `correlated` for the learned histories and `reference` for hybrid features.
