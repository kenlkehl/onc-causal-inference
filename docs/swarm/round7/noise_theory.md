# Sparse conditional effects with irrelevant predictors

24 December 2026 · Public development only · Supplement to the [theory review](theory.md)

**Keep the new expert optional.** Its main opportunity is to recover sparse modifiers when assignment and prognosis reveal useful covariates. It cannot reliably infer dense weak signals or recover a jointly omitted confounder. Compare it alongside the original expert using the same inner simplex, outer validation gate and population estimator.

This review used the prior V3.5 source, the public sparse score candidate and the public width exercise. The [reproduction script](../../../scripts/swarm/round7_noise_theory.py) evaluates standalone learners. The [paired results](noise_theory.csv) do not measure the complete pipeline or independently validate a promotion.

The public sparse linear exercise with a screened pilot gave centered errors of .345 and .444 before and after adding 200 nuisance columns. The proposed component gave .246 and .279. Most of the original expert’s extra squared error came from loss of direction. Partial regression and a shared prior account for most of the improvement in the ablation. The product exercise still has a substantial width penalty. With aligned confounding and both nuisances omitted, both learners falsely open the gate in all 64 wide draws.

## Is the error in the direction or its size?

For query truth t and prediction d, define T=sd(t), S=sd(d), L=sd(d−t) and C=(T²+S²−L²)/2. Then C is their covariance. For S>0 the best nonnegative oracle rescaling is a*=max(C,0)/S² and

    L² = [T² − max(C,0)²/S²] + [L² − T² + max(C,0)²/S²].

The first term is the remaining squared error even with oracle rescaling. For C≥0 the second term equals (S−C/S)². For C<0 it equals S²−2C. If S=0 there is no estimated direction. Record gate closures separately. These calculations require only the public width record fields true_sd, pred_sd and centered_pehe. They do not require the investigator to see individual predictions.

A second check uses only reported continuous-outcome validation losses. For each channel let L(a) be the paired mean loss change versus the constant path. Under a linear prediction path, L(a)=Qa²−2ba with Q=2[L(1)−2L(.5)] and b=[Q−L(1)]/2. Check the quarter and three-quarter predictions first. With Q appreciably positive, b/Q estimates the preferred amplitude along the current path. A materially larger R-loss amplitude than factual amplitude suggests the fixed-midpoint issue described in the first memo. Both above one suggest a short direction. Inspect vetoes by arm and the actual selection scores before attributing the discrepancy to amplitude. Bounding and log loss generally break this quadratic identity.

In V3.5 the inner simplex has a zero anchor and its nonzero weights sum to at most one. The quantity called gamma_eb is a sign check and SD cap. The outer gate then chooses among 0, .25, .5, .75 and 1. With five outer folds and three inner folds, expert fits used for different parts of this procedure see approximately 80%, 53% and 27% of the original rows. Marginal effects near the detection threshold at one size can disappear at another. The outer gate cannot recover a missing direction.

## What additional width costs even with ideal nuisance estimates

For 24 versus 224 eligible variables, the nominal prior masses per main feature drop by a factor of 9.33 and the per-product mass by 84 before response evidence. In a nearly unshrunk Gaussian likelihood this costs about 4.47 and 8.86 additional squared standard errors respectively. A selected product budget does not erase the underlying multiplicity.

For an illustrative calculation, suppose the only observations are independent normal coefficient estimates with noise variance η²=1/(512 × .18). Each true coefficient independently has probability k/p of being active, with active variance B²=.82²/k. These assumptions define a Gaussian sequence problem. They need not describe any actual evaluation. Setting H=B²/(B²+η²), the posterior mean of coefficient j is H times its estimate times its posterior inclusion probability. The expected total squared error is

    k H η² + k H² (B²+η²) E[Z² P(inactive | estimate=Z √(B²+η²))],

where Z is standard normal. The first term is the cost with known support. The second follows from conditioning the variance of the spike-and-normal posterior on inclusion. Numerical integration gives these root risks.

| Expected active k | 24 variables | 224 variables | Ratio |
|---:|---:|---:|---:|
| 3 | .252 | .306 | 1.21 |
| 5 | .309 | .384 | 1.25 |
| 8 | .361 | .463 | 1.28 |
| 24 | .433 | .630 | 1.45 |

This shows how an estimator minimizing expected squared error can have a substantial width penalty. It gives no bound for a different data law. Do not degrade clean predictions to improve a ratio. Report absolute errors for both widths.

## Proposed opt-in expert

[Implementation](../../../oci/swarm_pipeline/sparse_prior.py) · [Focused tests](../../../tests/test_round7_sparse_prior.py)

Use `sparse_prior_effect(X_train, X_valid, X_query, W, R, precision, treatment=A, outcome=Y)` wherever the original sparse candidate is fit. Keep one complete key including degenerate fallbacks. Here W=A−q and R=Y−m use the original cross-fitted propensity q and marginal prediction m. Y must be the matching training response in the same units, including any survival pseudo-outcome. Rebuild the entire procedure within each training complement. Only the final fitted feature map touches validation and query covariates. A and Y from those rows never enter a fit.

1. **Use evidence across tasks.** Standardize and bound the training features. For treatment and the outcome centered within treatment arms, compute squared marginal correlations multiplied by n. For each response take the larger of a linear score and .65 times a quadratic score. Add the two response scores to obtain sⱼ. Use rⱼ=max(0, 1−2 log(max(p,2))/sⱼ), with zero for an uninformative score. Define h=Σr/[2(2+Σr)] and normalize r to weights w. Retain at least 65% of each uniform main mass and add (2/3)h wⱼ. For products use a mixture favoring either or both parents, with a small separate allocation to squares. The prior still counts omitted terms, with a positive zero component. The score and constants are heuristics.
2. **Adjust the residuals together.** Select at most 24 shared main terms and 12 products. Screen products directly on the remaining assignment and prognosis signals. Both product scans have bounded width and can still miss a pure interaction above 384 features. Regress centered A and q separately on the common terms with ridge. For residuals a and u set γ=clip[(uᵀa+.25)/(uᵀu+.25),0,1]. Use γW+(1−γ)(A−mean A) as the candidate’s treatment residual. This retains q when it contributes assignment information beyond the shared controls. Partial out the constant contrast, then apply the same ridge residualization to the weighted response and weighted effect design using the common terms, q, m and an intercept. Applying the ridge residualizer to both is a regularized approximation to ordinary partial regression.
3. **Update the working noise.** The original single-effect solver keeps target energy divided by n as the noise variance. A strong fitted direction can therefore continue suppressing weaker ones. Each new sweep updates noise from residual energy plus the posterior variance of each fitted component. Since each nonzero coefficient has prior variance g times the noise variance, include its posterior second moment divided by g and add its inclusion probability to the denominator degrees of freedom. Bound this update and retain 10% of the original variance. The Gaussian posterior is used only for prediction.

For the prior bound, let the uniform masses for one main and one unordered product be 2/(3p) and 2/[3p(p+1)]. The two product distributions have entries wᵢwⱼ(2−1ᵢ₌ⱼ) and (wᵢ+wⱼ)/(p+1). Each sums to one over i≤j. Scale the original product masses by 1−.7h, add h/6 times the sum of these distributions and mix that result with 15% of the original product budget allocated uniformly to the p squares. The same factor 1−.7h scales the original main masses before adding (2/3)h wⱼ. Before screening, total mass is 1+.285h. With the .55 activation multiplier this is at most .629. Dropping terms leaves the unused mass on the zero component.

For the noise update, let D have unit-norm columns and let bₗ be the independent variational components after a sweep. Write fₗ=D E[bₗ] and let Sₗ be the sum of posterior coefficient second moments for component l. The expected residual sum of squares under this working model is ‖u−Σfₗ‖²+Σ(Sₗ−‖fₗ‖²), since at most one coefficient per component is nonzero. The prior contributes each scale-specific second moment divided by its g. Divide their sum by n plus the expected number of nonzero components, clip this variance into [.3,1.2] times its initial value and mix back 10% of the initial value. This does not account for the effective degrees of freedom consumed by selecting and fitting the common controls.

Changing the candidate’s treatment residual changes its objective. Even with correct arm means, a substituted q need not preserve the original R-loss target. Keep the original treatment residual in validation and retain the existing ATE and support procedures. The additional main and product controls cannot ensure exchangeability. A direct centered-treatment regression without propensity safeguards performed poorly on aligned confounded nulls during exploration and was discarded.

## Component results

Each cell averages the per-draw centered error over 64 draws. The arrow gives the result before and after adding 200 independent columns. The SE column is the Monte Carlo standard error of the paired difference between experts on the wide data. There is no correction for inspecting many laws. Draws are paired across widths, pilots and methods, and several laws share the same random inputs.

### Public width exercise

The labels score and prior refer to the original sparse expert and the proposed expert. Changes in direction and scale give the **increase in mean squared error** attributable to each term of the decomposition above. Those terms add to the change in the mean of squared per-draw errors, which generally differs from the change in the square of the means shown.

| Effect | Pilot | Score | Prior | SE | Score Δ direction / scale | Prior Δ direction / scale |
|---|---|---:|---:|---:|---:|---:|
| Sparse | sparse | .345 → .444 | .246 → .279 | .015 | +0.067 / +0.014 | +0.019 / 0.000 |
| Sparse | ridge | .355 → .538 | .247 → .277 | .018 | +0.119 / +0.049 | +0.016 / 0.000 |
| Product | sparse | .343 → .578 | .199 → .351 | .025 | +0.152 / +0.060 | +0.094 / +0.010 |
| Product | ridge | .335 → .644 | .198 → .342 | .027 | +0.242 / +0.049 | +0.089 / +0.008 |
| Dense | sparse | .623 → .732 | .573 → .662 | .007 | +0.123 / +0.023 | +0.082 / +0.030 |
| Dense | ridge | .620 → .756 | .576 → .662 | .008 | +0.150 / +0.036 | +0.088 / +0.020 |
| Zero | sparse | .074 → .045 | .066 → .058 | .006 | 0.000 / -0.004 | 0.000 / 0.000 |
| Zero | ridge | .073 → .051 | .068 → .059 | .006 | 0.000 / -0.003 | 0.000 / 0.000 |

The change in direction accounts for roughly 71–84% of the original expert’s increase in squared error on the six nonconstant comparisons. The wide results vary appreciably with the nuisance pilot. The proposed expert reduces the sensitivity to the choice between these two pilots. It improves absolute product error at both widths while leaving ratios of 1.76 and 1.73. On the sparse pilot, the product ratio even worsens from 1.69. Wide null dispersion also increases. Pure amplification cannot correct the lost direction, and the comparative gains say little about the full ensemble until its fitted weights and gate are examined.

### Independent synthetic families

For continuous outcomes let b be the midpoint of the two conditional means and t the contrast. The observed response is b+(A−.5)t plus independent standard normal noise. The binary examples apply the logistic function separately to the two arm predictors before Bernoulli sampling. The oracle pilot supplies e=P(A=1|X) and m₀=E[Y|X]. The noisy pilot perturbs a shrunken version of e and uses a shrunken noisy midpoint, transformed by the logistic function for binary responses. The pilot errors need not be independent of the true effect. The gate columns give the wide error after validation and the number of draws with a positive selected amplitude, both in score / prior order.

| Effect | Pilot | Score | Prior | SE | Gated score | Gated prior | Open score | Open prior |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | oracle | .458 → .584 | .409 → .437 | .014 | .645 | .543 | 61 | 62 |
| Shared | noisy | .412 → .525 | .272 → .300 | .021 | .537 | .298 | 62 | 64 |
| Disjoint | oracle | .345 → .435 | .346 → .420 | .008 | .455 | .446 | 64 | 64 |
| Disjoint | noisy | .352 → .451 | .279 → .351 | .013 | .451 | .352 | 64 | 64 |
| Mixed | oracle | .412 → .503 | .393 → .452 | .007 | .522 | .474 | 63 | 63 |
| Mixed | noisy | .436 → .537 | .327 → .375 | .012 | .532 | .371 | 64 | 64 |
| Weak | oracle | .326 → .367 | .306 → .317 | .004 | .378 | .330 | 37 | 53 |
| Weak | noisy | .330 → .375 | .290 → .304 | .004 | .383 | .362 | 28 | 31 |
| Dense | oracle | .680 → .756 | .680 → .743 | .002 | .760 | .750 | 60 | 60 |
| Dense | noisy | .685 → .761 | .649 → .719 | .005 | .762 | .720 | 60 | 62 |
| Product shared | oracle | .398 → .604 | .347 → .433 | .021 | .641 | .504 | 54 | 61 |
| Product shared | noisy | .417 → .591 | .244 → .319 | .024 | .586 | .316 | 58 | 64 |
| Product disjoint | oracle | .297 → .464 | .302 → .469 | .013 | .489 | .493 | 63 | 61 |
| Product disjoint | noisy | .343 → .525 | .239 → .353 | .019 | .522 | .353 | 62 | 63 |
| Square | oracle | .312 → .435 | .277 → .347 | .015 | .478 | .406 | 63 | 64 |
| Square | noisy | .346 → .455 | .228 → .289 | .020 | .457 | .290 | 63 | 64 |
| Nonlinear | oracle | .663 → .718 | .654 → .674 | .006 | .722 | .684 | 29 | 44 |
| Nonlinear | noisy | .672 → .720 | .633 → .656 | .007 | .719 | .655 | 30 | 55 |
| Null | oracle | .059 → .044 | .067 → .058 | .002 | .002 | .001 | 3 | 2 |
| Null | noisy | .063 → .047 | .064 → .055 | .002 | .001 | .001 | 2 | 2 |
| Binary | oracle | .132 → .151 | .132 → .153 | .003 | .161 | .161 | 37 | 32 |
| Binary | noisy | .116 → .139 | .109 → .135 | .003 | .142 | .140 | 54 | 55 |
| Binary null | oracle | .027 → .025 | .028 → .024 | .002 | .000 | .000 | 1 | 3 |
| Binary null | noisy | .021 → .017 | .026 → .020 | .001 | .000 | .000 | 2 | 3 |
| Aligned null | oracle | .067 → .047 | .068 → .054 | .002 | .002 | .003 | 2 | 3 |
| Aligned null | noisy | .075 → .054 | .076 → .065 | .004 | .004 | .005 | 5 | 5 |
| Aligned null | only_e | .126 → .074 | .124 → .077 | .006 | .003 | .004 | 3 | 4 |
| Aligned null | only_m | .057 → .040 | .058 → .044 | .001 | .001 | .003 | 1 | 4 |
| Aligned null | omitted | .978 → .975 | .977 → .977 | .008 | .902 | .916 | 64 | 64 |

Here shared means that the modifiers also affect assignment or prognosis. Disjoint modifiers do neither in the midpoint parameterization. The largest gains appear on shared support. With oracle nuisances and disjoint product modifiers there is no evident improvement. The dense and nonlinear errors remain substantial, and binary results provide little evidence of an advantage. For the wide weak signal with oracle nuisances, validation accepts the proposed expert on 53/64 draws versus 37/64 for the original expert. Null acceptance counts vary appreciably at this sample size and cannot certify a false-opening rate.

**Why oracle pilots may look worse in this check.** For a fixed midpoint m, the conditional minimizer of factual squared loss on the arm path m+(A−.5)d is d=t+4(e−.5)(b−m). With m=m₀=b+(e−.5)t this becomes 4e(1−e)t. A noisy approximation to b may therefore admit a less attenuated effect in the gate. In training, a smooth low-dimensional midpoint can also be easier for the shared controls to approximate than a marginal mean containing propensity by effect interactions. The following sensitivity check separates these choices.

### Sensitivity to the outcome model

The [centering check](noise_center_sensitivity.csv) uses a separate set of 64 draws. Keep the covariates X, assignment A, effect t and noise fixed. Write f for the same low-dimensional prognostic function in both settings. The first response is f+(A−.5)t plus noise and the second is f+(A−e)t plus noise. In the first, the midpoint of the arms is simple. In the second, the true marginal mean is simple. Each fit sees only 512 training rows. The sparse and ridge pilots are estimated separately in each setting, exactly as for the public width exercise. No gate is applied.

| Effect | Pilot | Simple midpoint, score | Simple midpoint, prior | Simple marginal mean, score | Simple marginal mean, prior |
|---|---|---:|---:|---:|---:|
| Shared | oracle | .402 → .530 | .354 → .380 | .402 → .530 | .361 → .384 |
| Shared | sparse | .523 → .665 | .276 → .293 | .525 → .675 | .528 → .551 |
| Shared | ridge | .510 → .688 | .276 → .292 | .557 → .767 | .531 → .562 |
| Disjoint | oracle | .358 → .439 | .359 → .435 | .358 → .439 | .365 → .436 |
| Disjoint | sparse | .415 → .511 | .299 → .356 | .455 → .561 | .447 → .519 |
| Disjoint | ridge | .414 → .611 | .293 → .361 | .470 → .715 | .453 → .525 |
| Product shared | oracle | .406 → .574 | .371 → .445 | .406 → .574 | .373 → .438 |
| Product shared | sparse | .514 → .701 | .217 → .292 | .579 → .729 | .517 → .569 |
| Product shared | ridge | .500 → .646 | .215 → .291 | .584 → .735 | .522 → .572 |
| Product disjoint | oracle | .328 → .521 | .325 → .508 | .328 → .521 | .325 → .503 |
| Product disjoint | sparse | .450 → .618 | .231 → .320 | .487 → .658 | .443 → .621 |
| Product disjoint | ridge | .448 → .681 | .227 → .302 | .497 → .767 | .447 → .626 |
| Dense | oracle | .679 → .752 | .671 → .730 | .679 → .752 | .672 → .732 |
| Dense | sparse | .695 → .768 | .638 → .700 | .706 → .776 | .703 → .757 |
| Dense | ridge | .695 → .781 | .635 → .697 | .713 → .797 | .703 → .756 |

For the oracle pilot the original residuals are identical in both settings. The new expert also uses Y and the estimated marginal mean, so its predictions can change. Its gains with estimated pilots are much larger when the arm midpoint is simple. With the disjoint product and screened pilot its wide error is .320 in the first setting and .621 in the second. A public exercise generated using a simple midpoint can overstate gains in other applications.

### Which changes account for the gains?

The [component ablation](noise_ablation.csv) uses 32 new draws at 224 columns per row. All entries are pre-gate centered errors. Beginning with score, updated changes only the working variance update. Adjusted adds the shared controls and joint partial regression while keeping the original assignment residual. Shared adds the new prior while retaining that residual. Prior additionally estimates γ. These are sequential comparisons and can depend on the order of changes.

| Simple function | Effect | Pilot | Score | Updated | Adjusted | Shared | Prior |
|---|---|---|---:|---:|---:|---:|---:|
| midpoint | shared | ridge | .734 | .733 | .419 | .307 | .301 |
| midpoint | disjoint | ridge | .611 | .603 | .405 | .413 | .390 |
| midpoint | product shared | ridge | .613 | .617 | .483 | .355 | .300 |
| midpoint | product disjoint | ridge | .669 | .662 | .417 | .435 | .381 |
| midpoint | dense | ridge | .777 | .777 | .709 | .693 | .682 |
| marginal | shared | ridge | .791 | .792 | .684 | .533 | .575 |
| marginal | disjoint | ridge | .689 | .687 | .558 | .565 | .595 |
| marginal | product shared | ridge | .713 | .717 | .695 | .566 | .598 |
| marginal | product disjoint | ridge | .750 | .749 | .594 | .609 | .633 |
| marginal | dense | ridge | .795 | .797 | .748 | .728 | .738 |
| midpoint | null | ridge | .070 | .074 | .043 | .047 | .052 |
| midpoint | aligned null | ridge | .907 | .910 | .893 | .892 | .973 |
| midpoint | shared | oracle | .570 | .558 | .559 | .387 | .385 |
| midpoint | disjoint | oracle | .471 | .458 | .454 | .463 | .464 |
| midpoint | product shared | oracle | .600 | .586 | .593 | .420 | .419 |
| midpoint | product disjoint | oracle | .493 | .475 | .491 | .510 | .498 |
| midpoint | dense | oracle | .730 | .728 | .728 | .713 | .710 |
| midpoint | null | oracle | .046 | .047 | .051 | .050 | .054 |
| midpoint | aligned null | oracle | .042 | .043 | .044 | .047 | .048 |

With the fitted ridge pilots and nonconstant effects the variance update alone changed each error by less than .01. Shared controls account for a large fraction of the improvement with simple midpoints. Transferring the prior helps when support overlaps, but slightly worsens all four ridge comparisons with disjoint modifiers along this path. Estimating γ reduces error by .005–.054 with a simple midpoint, and increases it by .010–.042 with a simple marginal mean. There is also a clear adverse result under confounding. The ridge pilot misses the aligned null, where the proposed expert raises the error from .907 to .973. The shared variant that retains W still has error .892.

The CSV includes the reverse checks. Uniform removes the shared prior from the proposed expert. Fixed restores the original variance without removing the other changes. Half sets γ=.5. Raw fits the proposed learner using training means for both nuisance pilots. Reported Monte Carlo errors are paired against prior. The raw column still uses only training means on the rows labeled oracle. On the shared product with a simple arm midpoint it has lower error than the proposed expert, .292 versus .419. On the aligned null the same shortcut gives .979 versus .048.

A separate offset check adds 2A to Y and 2W to R, holding the assignment pilot and precision fixed. Offset SD is the within-draw standard deviation of the resulting change in the centered predictions, averaged over draws. Exact invariance need not hold because the new residual may differ from W and the common regression regularizes q and m. The centered variant first subtracts ψW from R and ψA from Y, where ψ=WᵀR/WᵀW for the unit precisions here. After a treatment-specific offset c, ψ increases by c and both corrected inputs are unchanged. This variant was diagnostic only and is absent from the proposed expert. The largest row mean of offset SD was 0.00125. The correction reduced that maximum to 5.5e-16. The largest absolute change in the mean centered error between corrected and original variants was 0.0000073. These observations concern the isolated learner with fixed inputs and unit precision.

### A failure of both experts under joint omission

For any fixed pilot pair q and m, the conditional least-squares minimizer of the original residual loss is

    d_R = [e(1−e)t + (e−q)(m₀−m)] / [e(1−e) + (e−q)²].

This follows by dividing the conditional expectation of (A−q)(Y−m) by that of (A−q)². When both nuisance errors are aligned, data splitting alone leaves the resulting predictable bias in training and validation.

On the aligned null set h=sign(X₀X₁), e=.5+.3h and b=.85hX₂+.7X₄, with t=0. The only_e pilot uses q=e and m=0. The only_m pilot uses q=.5 and m=b. Joint omission uses q=.5 and m=0. In this last case d_R=1.02X₂+.84hX₄. The false linear term is easy to recover, despite random sign patterns in h. The validation gate opens on all 64 wide draws for both experts. Each one-correct pilot sharply reduces the spread in this example. This calculation concerns the original residual loss. Substituting an estimated residual or adding shared controls can further change its optimum. A screen for predictable residual assignment or prognosis can flag a risk, but cannot rule out higher-order omitted structure.

### Discarded correction for residual assignment

The [correction experiment](noise_correction.csv) used 32 draws and a single calibration step. Among the selected common controls, search nine decile cuts for a large correlation with A−q. If n times the squared correlation exceeds 2 log[9p(p+1)], add .95 times the fitted centered two-group difference to q and clip to [.02,.98]. Use it only in the candidate fit. The validation gate always uses the original q. Under joint omission let h be a function of covariates, e=.5+.36h and b=1.1hX₂+.7X₄. Again q=.5 and m=0.

The sign product of two coordinates was detected on every draw, but validation still opened on 21/32 after correction. A product of three signs evaded detection entirely and all 32 draws opened. For a sinusoidal omitted factor 28/32 opened after correction. The smooth additive and clipped-linear examples already had very small gated spread before correction. No correction fired in the noisy synthetic signal and null examples. Changing one nuisance along a single fitted split did not provide reliable protection against joint misspecification.

## Exploratory settings and discarded options

The [pilot log](noise_pilots.csv) preserves the aggregate centered errors for each trial, including adverse results. These are historical development results from earlier prototypes. The replay commands below apply to the final component comparisons. All pilots used 512 training rows and draw numbers starting at zero. These comparisons overlap one another and motivated the final design.

- **p16.** The initial synthetic screen used 16 draws for each of ten continuous laws with 0 or 200 added columns. The non-null arms had an additional constant contrast of .25. The nuisance choices were oracle, noisy and constant training means. In this early exploratory generator the noisy assignment pilot used a simulated population mean of the true propensity, including the synthetic query covariates, in its shrinkage term. The final generator uses a fixed .5 target. The baseline had fixed variance. The alternatives included an update from posterior residual energy alone, a 60% maximum shared-support mixture, both changes together, an extra 35% allocation to squares within products, a partial regression on common main terms and a raw centered-treatment version. On the 200-column null addition with naive pilots the shared prior alone raised dispersion from .490 to .784. Shared controls subsequently lowered it to .059 in this example.
- **width24.** On 24 paired public width draws with sparse and dense ridge pilots, this exercise compared the fixed-variance score, the current variance update, a 50% maximum shared mixture with a 10% allocation to squares, partial redistribution of the uniform mass using a .33 multiplier, adjustment on main terms, and raw centered treatment with that adjustment. Pilot fits used their own three-way splits. For the wide null with the dense ridge pilot the plus variant raised dispersion from .048 to .069.
- **variant12.** Twelve draws each covered the wide public panel, synthetic alternatives and five confounded nulls. The latter varied the common omitted factor across a sign product of two or three features, a dense projection, a threshold or a factor with a constant outcome multiplier. Compare base to simple main controls, orth with additional products, aug with both supplied predictions as controls, direct using centered treatment and raw response, augdir adding the two predictions to direct, hybrid with a 50/50 treatment residual, and adaptive with a fitted residual coefficient and no shrinkage toward one. On the aligned null even with oracle pilots, direct produced .976 centered error versus .054 for base and .084 for adaptive. Under complete omission, adaptive still produced .976, .985 and .780 on the aligned, triple and dense cases. The final coefficient uses a small ridge toward one.

## Scope, caveats and reproduction

All comparisons use the centered query error sd(predicted effect − truth). Pre-gate dispersion is observable even on a null. A low dispersion is not a confidence interval. The ablations estimate changes along a particular sequence of modifications. Interactions can alter the ranking along other paths. The exploratory search included fixed versus updated variance, marginal prior transfer, partial regression, raw centered treatment and mixtures of treatment residuals. Trial choices used earlier exploratory draws. The final panel uses the same problem families with separate draws. No complete V3.5 fits or anti-cheating probe draws were used for this analysis.

The final synthetic panel has 512 training rows, 640 independent validation rows and 512 independent query rows per draw. The validation check runs the existing fixed-midpoint rule with a known zero population contrast, each candidate’s single learned direction and the specified marginal outcome predictor. It does not include the learned midpoint, nested simplex, training-size shift, fold dependence or population ATE error of V3.5. The public width panel has 512 training rows from the context and 400 queries. Its two nuisance pilots are three-fold logistic and linear ridge regressions, with and without a joint main-feature screen. The pooled outcome fit includes treatment and predicts at the estimated propensity. No query responses are available for that panel, so its gate columns are blank.

Run the [primary simulations](../../../scripts/swarm/round7_noise_theory.py) and [ablations](../../../scripts/swarm/round7_noise_ablation.py) from the public source root with fresh CSV paths. The ablation script temporarily replaces individual helper functions within its own process. Run that script alone in its process.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
~/thisenv/bin/python -m pytest -q tests/test_round7_sparse_prior.py
~/thisenv/bin/python scripts/swarm/round7_noise_theory.py --public-width \
    --draws 64 --start 200 --out noise_theory_replay.csv
~/thisenv/bin/python scripts/swarm/round7_noise_theory.py --center-sensitivity \
    --draws 64 --start 800 --out noise_center_sensitivity_replay.csv
~/thisenv/bin/python scripts/swarm/round7_noise_ablation.py \
    --draws 32 --start 1400 --out noise_ablation_replay.csv
~/thisenv/bin/python scripts/swarm/round7_noise_ablation.py --correction \
    --draws 32 --start 1200 --out noise_correction_replay.csv
```

The public width function was loaded from its published source with only its schema, scrubbing and numerical dependencies available during review. The normal project import in the script uses the same function. Ten focused tests passed, including reversal, affine changes, tied budgets, independent queries, training centering, empty inputs and prior mass accounting. These controls do not substitute for end-to-end invariance, false-opening and release checks.

The coordinator independently reran all four commands with single-threaded numerical libraries. Both ablations and the centering sensitivity file matched byte for byte. In the primary simulation 11 floating-point fields across six rows differed by at most 1.39 × 10⁻¹⁷. The original tables are preserved. Use a numerical tolerance of 10⁻¹² when checking replay.
