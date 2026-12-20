# Can the hybrid correct one interaction while preserving its other predictions?

December 20, 2026 · Research design on synthetic development studies

The [cutoff experiment](pfn_learning_cutoffs_2026-12-20.md) showed that a search over interactions can help when a treatment changes effect at an unknown threshold. The experiment had randomized treatment and an unusually helpful measurement representation. The [hybrid](pfn_estimator_training_2026-12-18.md) generally predicts both arm outcomes and the average effect more accurately. This experiment asks whether it can preserve those strengths while correcting some of its patient differences. An important risk is adding variation when all the patients have the same benefit.

## Which part would change?

Write $h(x)$ for the hybrid’s original treatment difference. For one proposed product $z(x)$, let $b_h$ be the slope of $h$ on $z$ in the study. Take $\hat b$ as an estimate of the corresponding slope of treatment benefit, based on observed treatments and outcomes. The proposed correction is

$$
h^*(x)=h(x)+(\hat b-b_h)\{z(x)-\bar z\}.
$$

For example, an original estimate with too little variation along one interaction could keep its variation along other, unrelated dimensions. The average correction across the study patients is zero by construction. The mean can change among new patients if the distribution of $z$ changes. Bounding probabilities and survival time can also change that mean. This is a deliberately narrow intervention. It does little to remedy study-wide confounding.

The new forecast can depend on the study and that person's pretreatment data. Adding other patients to the query group leaves it unchanged up to numerical precision. The [implementation](../oci/representation_lab/contrast_search.py) obtains the hybrid's treatment differences on its own study inputs to describe its fitted function. Those values are in-sample. No accuracy claims are based on them.

## How is a slope estimated?

The [existing regressions](../oci/estimator_lab/adjustment.py) predict the probability of receiving treatment and the conditional factual outcome on three held-out folds. Let $r$ and $u$ denote treatment and outcome minus those forecasts. For restricted time, use the same working response and censoring assumptions as the hybrid. Put outcomes and forecasts in units of the observed working response standard deviation.

With true conditional expectations, consistency, conditional exchangeability and overlap,

$$
E[r u \mid X]=e(X)\{1-e(X)\}\tau(X),\qquad
E[r^2\mid X]=e(X)\{1-e(X)\}.
$$

The coefficient of a product in a residual regression therefore describes a projection of treatment benefit giving more weight to parts of the population with both treatments well represented. For a misspecified product it can differ from an equally weighted projection. The study supplies no true propensity values. Inadequate adjustment, censoring bias and incomplete patient histories can create spurious signals.

Write $w_i=r_i^2$, $a=\sum_i r_i u_i/\sum_i w_i$ and $s_i=r_i(u_i-r_i a)$. Center the product by its $w$-weighted mean to get $v$. The estimates use

$$
G=\sum_i w_i v_i^2,\quad S=\sum_i s_i v_i,\quad
b_h=\frac{\sum_i w_i h_i v_i}{G},\quad
V=\max\left(\frac{\sum_i s_i^2v_i^2}{G},\frac12\frac{\sum_i s_i^2}{\sum_i w_i}\right).
$$

The variance estimate uses squared residual scores from a constant-effect model. A floor limits extreme confidence for terms with few observations. The code also bounds the second variance ratio away from zero. For model averaging, treat $S$ as approximately normal with mean $G b$ and variance $GV$. With prior $b\sim N(0,d^2)$ this gives the shrunken estimate and log evidence ratio

$$
\hat b=\frac{S d^2}{V+Gd^2},\qquad
L=\tfrac12\{S\hat b/V-\log(1+Gd^2/V)\}.
$$

This working likelihood is approximate. It reuses data for nuisance estimation, feature selection, variance estimates and projection of the fitted model. Its weights do not provide a calibrated probability that a particular clinical interaction is causal.

Average corrections using the normalized prior times $\exp(L)$. A model with no correction has half of the prior. The rest is split equally among feasible orders one to three, then among unordered sets of distinct coordinates. For each coordinate choose the 25th, 50th or 75th percentile with probabilities .25, .5 and .25. Use the patient’s sign relative to that cutoff, averaging ties over their interval of empirical ranks. Binary inputs use their two levels. Missing values are neutral. Use equal weight for prior standard deviations .025, .075, .2, .5 and 1. A constant term makes zero correction. All branches use the same procedure regardless of assignment policy.

The weighted regression uses $w$-centering. The final correction uses the **unweighted** context mean $\bar z$ to preserve the mean proposal among the study patients. Each arm moves by half the difference in opposite directions, with the change restricted to keep both conditional means in range.

## Checks and intended comparison

Blockwise matrix multiplications accumulate each product’s evidence, forecast and normalization. The largest test so far evaluated 44,931,348 alternatives from 216 inputs and 4,096 artificial patients with 128 queries. It took 16.7 seconds on a shared RTX A6000 with low CPU scheduling priority and used 140 MB of peak tensor storage. These figures exclude the original hybrid, nuisance regressions and computing percentiles.

The [tests](../tests/test_contrast_search.py) compare against enumerating every alternative on small inputs, including every prior scale, sign reversal, ties, changing the query set and constant features. A deterministic test recovers a known three-way term while preserving an independent effect. The end-to-end examples check the original hybrid is reproduced and both arm predictions remain valid for binary, continuous and restricted-time responses. These are software checks.

Use the unchanged hybrid as the reference. The primary comparison is the full weighted correction. Also examine a half correction, a replacement using just the product estimates centered around the context mean benefit, and a constant benefit equal to that mean. Report CATE, ATE, centered variation, arm errors and grouped arm calibration. Keep truly constant, abruptly varying and smooth treatment effects separate. Compare selected and randomized assignments and under both explicit measurements and mixed vectors. Evaluate the procedure on development populations independently of the fixed kidney and melanoma reader study.
