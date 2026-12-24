# What variance does the pooled targeting step estimate?

24 December 2026 · V3.5 · Synthetic equations only

**Recommendation.** Retain the prespecified interval for the comparison. Add a separate fixed-nuisance standard error to both methods if comparing these linearizations. The derivative below is exact for the smooth targeting step. It does not establish coverage of a learned causal estimator. Replacing the interval would change the research method.

## Differentiate the reported point estimate

In [the targeting helpers](../../../oci/swarm_pipeline/unified_v3.py), let P average over context rows, H = I(A = a) w with the arm's **actual clipped weights**, and q = q(ε) be the updated prediction on every row. Freeze the initial predictions, weights and any pseudo-outcome as functions of the row. Allow the empirical distribution of whole rows to vary, including the covariate mix. Each arm solves one pooled equation.

    P[H(Y − q)] = 0       ψ = Pq       d = ∂q/∂ε

For an additive shift d = 1. For an interior logit shift d = q(1 − q). Under Pₜ = (1 − t)P + tδᵢ, differentiate the equation and then ψ, assuming P[Hd] > 0.

    ε′(0) = Hᵢ(Yᵢ − qᵢ) / P[Hd]
    Dₐᵢ = ψ′(0) = qᵢ − ψ + c Hᵢ(Yᵢ − qᵢ)       c = P[d] / P[Hd]

Use D = D₁ − D₀ row by row, retaining covariance. For iid sampling with externally fixed fits the plug-in variance is Σ(Dᵢ − D̄)² / [n(n − 1)]. This is a first-order approximation. The continuous factor is 1/P[H]. On the logit scale weight totals alone miss the association of H with d. A positive constant multiplying all final weights of one arm cancels from cH and the score root. Rescaling before clipping can change relative weights.

## Relation to the raw influence function

The centered raw formula in `_honest_tmle_ate_and_ci` sets c = 1. This differentiates P[q + H(Y − q)] with **q held fixed**, including its fitted shift. At a score root this functional equals ψ in value. The derivatives agree when P[Hd] = P[d]. This holds in population for w = 1/pₐ(X) with pₐ(X) = Pr(A = a | X). With correct arm regressions as well, the usual population ATE efficient influence function follows under identification and regularity. Even with exact probabilities, the empirical moments can differ. With w = k/pₐ the population factor is 1/k.

For a population P and fixed functions, ψ averages the shifted predictions over the original context population. If μₐ is the true conditional arm mean and Y is conditionally unbiased, the root implies

    ψ − Pμₐ = P[(1 − c pₐ w)(q − μₐ)].

Either correct targeted means or weights proportional to inverse probabilities suffice for zero population drift. Otherwise the standard error can accurately describe dispersion around a biased target. Even with zero drift, fitting one nuisance can contribute at first order if its counterpart is wrong. At fixed P, a change in the initial fit inducing δq at fixed ε, a weight change δH, and a pseudo-outcome change δY contribute

    δψ = P[(1 − cH)δq + c(Y − q)δH + cHδY].

Overlapping training folds preclude treating all fitted predictions as independent of the evaluation sample. Neither calculation includes general training variability, selection or censoring-model error.

## Numerical check

The [standalone check](tmle_variance_check.py) enumerates eight cells. A stratum with mass .20 has treatment probability .80 and the rest .10. Binary arm risks across common and rare strata are (.35, .70) and (.50, .96). The continuous outcome multiplies the binary residual around its true risk by 1.5. Fractional outcomes map 0 and 1 to .08 and .92. Identity fits use constant initial means and true inverse weights. The second identity case doubles treated weights. Binary and fractional fits use exact control weights and constant treated weights 1/.24, with initial logits offset so targeting recovers both conditional means. The last case uses constant predictions and marginal inverse weights in both arms.

Across the original law and a reweighted table with half as much relative treated mass, the largest error versus central differences was below 5 × 10⁻⁹. On the latter table the identity factors were .88 and 1.76. In the binary example each arm has P[H] = 1, yet c₁ = 1.906.

Changing a fitted input in the rare stratum also moves the population estimate at first order. Multiplying that stratum’s treated weight by 1 + t gives derivative .0736 in the identity case. Adding t to its initial treated logit gives derivative −.041126 in the binary case. Both derivatives agree with central differences to within 10⁻⁹.

| Case | True ATE | Fixed target | Empirical SD | RMS raw SE | RMS local SE | Local interval hit target | Hit ATE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Identity | .1720 | .1720 | .0689 | .0683 | .0684 | .947 | .947 |
| Identity ×2 | .1720 | .1720 | .0689 | .1269 | .0684 | .947 | .947 |
| Binary | .1720 | .1720 | .0417 | .0268 | .0414 | .944 | .944 |
| Fractional | .1445 | .1445 | .0287 | .0226 | .0285 | .946 | .946 |
| Both wrong, binary | .1720 | .4382 | .0284 | .0282 | .0282 | .946 | .000 |

These are 20,000 paired iid samples of 1,200 rows each. Intervals use 1.96 times the local SE. The experiment excludes pipeline fits, fold and boundary floors, and adaptive critical values.

## Implementation limits

Skip this diagnostic for absent arms, failed or boundary roots, clipped RMST fallback, or unstable derivative denominators. Report each c and P[H] and preserve continuous unit scaling and RMST horizon conversion. Keep the raw weights for balance diagnostics. A fully scale-invariant interval would also have to address fold variation, influence kurtosis and the pooled weight effective sample size used in the t critical value. The latter changes under arm rescaling even when each within-arm effective sample size stays fixed. Those interval choices require separate evaluation.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
~/thisenv/bin/python docs/swarm/round7/tmle_variance_check.py
```
