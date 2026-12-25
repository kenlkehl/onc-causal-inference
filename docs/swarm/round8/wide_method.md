# Screening wide baseline measurements

**Public development only.** The optional [screen](../../../oci/swarm_pipeline/wide_screen.py) chooses a shared subset of manual measurements for the assignment, outcome and effect learners. I recommend keeping it experimental. A weak modifier can disappear on a smaller training split, and retaining a confounder gives no assurance that the fitted model captures its effect.

This work used the supplied V3.5 public export, the Round 7 noise theory note and public width function, the public high-dimensional noise probe source, the five prototype logs and the two supplied pilot helpers. The coordinator also reported the five probe results for the first joint version during development. The prototype passed zero of five and the first joint version passed one of five. These probes were exposed development material. I used separate invented examples to compare methods. The screen receives numerical training features, assignment and response. It uses no study names, source-column ordering, designated signal counts, covariate names or generator metadata.

## How the screen works

Let n be the number of training observations. Retain the original block when its width is at most max(32, ceil(√n)), when n is below 20, or when either arm has fewer than four observations. On wider inputs, exclude constants from the search. Keep every varying column if that already suffices to reach the narrow range. Let p denote the number of varying columns.

1. **Build three score directions.** Center and standardize each measurement, clip to ±5 and standardize again. Center the response within arms before applying the same scaling and clipping. Fit a logistic model for assignment and a linear regression for the response using a common set of controls. Both regressions use a unit ridge penalty on control slopes. Leave the intercept and response model's constant treatment coefficient unpenalized. Start with no controls. Write w for the assignment residual and r for the response residual. Center and Gram–Schmidt orthonormalize the columns w, r and (A−½)r in that order, setting negligible directions to zero. The last direction looks for differences in arm slopes after removing common prognosis. It can recover modifiers even if their pooled association with the outcome is small. It can also respond to a misspecified prognostic model.
2. **Combine evidence.** For one unit-RMS feature, project onto those directions. Under a working model of independent Gaussian noise, a noise feature has approximately unit score variance for each direction. Given squared scores s and dimension M, set L = 2 log M and c = log L. Retain a feature when the sum of max(0, sᵢ − c) is at least L − c. A single channel must reach L on its own. A second channel costs c extra units of squared score. This is a search penalty motivated by Gaussian extremes. Correlation, adaptive fitting, small samples and leverage all limit its calibration. It provides no testing guarantee.
3. **Refit the controls.** Use assignment and prognosis with M = 4p to select main terms. Refit, scan those two channels once more, and use all three directions to scan nonlinear terms. Add newly selected mains, product parents, squares and products to the last pilot. Fit the pilot again and run a final joint main-term screen with M = p. The returned mask addresses original columns only. Product terms help select controls and are never appended to the downstream input by this module.
4. **Guard against weak and dense evidence.** For a search above the narrow range, reduction requires a joint main score reaching the stricter M = 16p criterion in at least one pass, or a detected square, product or correlated pair. After the last pilot, take the score matrix of the m columns outside the accumulated controls. Clip each signed score at ±√(2 log p). If the largest eigenvalue of its three-by-three cross-product exceeds m + 3.5√(2m), keep everything. This can capture many modest effects along a common assignment and prognosis direction. It can also preserve an entire noisy block. Retain the full block when selected column count or the number of accepted quadratic terms exceeds max(6, ceil(√n)).

**Nonlinear terms.** Center factors after clipping to ±2. Score every square with M = 16p. Check all distinct pairs up to a computational limit of 384 columns. Above this limit rank columns by total squared marginal score, excluding a tied group that straddles the cutoff. The penalty still counts the full search. Use M = 8p(p−1) for products, with a second check at M = 16pk for products involving at least one of k already supported controls. Divide product scores by the empirical standard deviation of the product and exclude near-constants. Independently, for pairs with absolute correlation above 0.5 and below 1−10⁻⁸, align signs and test the standardized difference with M = 16 times the larger of p and the number of such pairs. This can rescue a large low-variance contrast with two weak marginals. The cap can still miss pure pairs.

**Fit boundary.** The first joint implementation reused an outer imputer in inner splits. The integrated revision refits the manual scaler, imputation regressions, missing indicators and mask on each explicit inner and nested subtraining set. A [test](../../../tests/test_round8_wide_screen.py) changes excluded values and missingness and checks the resulting training values and mask. The intervention activates based on the supplied manual width, before indicator expansion. Each base learner's own tuning uses its current dictionary. Other modalities retain their existing feature preparation. The direct balancing model sees the full outer manual block, and empirical support retains its raw input. Propensity-based diagnostics may still change. Survival bypasses the screen.

Reason names are unchanged. `narrow` and `small` denote the initial bypasses. `weak` includes a block of constants or inadequate support for a subset. `diffuse` covers the aggregate check and count limits. `unstable` preserves all columns on a pilot arithmetic failure. `reduced` identifies an applied mask. A successful mask need not detect all relevant variables.

## Why training depth matters

In an illustrative Gaussian sequence model let a single pure modifier have standardized coefficient 0.36 with unit error SD and balanced treatment. Approximate its score by Z distributed normally with mean 0.36√n/2 and variance one. Compare it to 192 independent standard normal noise scores. Conditional on Z, the number of larger absolute noise scores is binomial with 192 trials and probability 2Φ(−|Z|). Integrating that binomial CDF against the density of Z gives the following probabilities.

| Rows | Rank first | Rank among top three |
| ---: | ---: | ---: |
| 192 | .334 | .508 |
| 384 | .705 | .848 |
| 576 | .899 | .964 |

Even ideal independent scores give less separation at smaller training sizes. This example assumes a specific noise model for illustration. The screen does not use the signal amplitude, noise count or ranks from this example.

## Paired component comparison

The [simulation](wide_sim.py) uses 64 fresh draws per family numbered 600–663, 432 training observations and 400 independent queries. Clean runs have 32 original measurements. Wide runs add 200 independent measurements. Assignment, response and query truth match across widths. An independent random sign, scale and permutation change the representation of the features. Each mask is fit inside the training portion of its own comparison.

The simple regression used to evaluate the masks fits a midpoint and treatment interactions with ridge penalties. It adds products among at most 16 high-scoring main features after a separate training-only score check. With d terms it penalizes midpoint slopes by 0.25d and treatment slopes by 1.6d. The intercept and overall treatment term are free. For binary outcomes the proxy still uses squared loss on the observed scale. It cannot reproduce the full V3.5 ensemble, overlap checks, treatment-effect gate or uncertainty estimates.

In the [paired results](wide_results.csv), PEHE is the mean across draws of the root mean squared conditional-effect error on queries. ATE error uses the absolute difference between query averages of predictions and truth. The paired columns give candidate minus row mean error and its Monte Carlo standard error. Positive differences indicate worse performance for the candidate. `cv_gain` measures average squared factual loss saved by the proxy's variable effect compared with using its constant coefficient at the same fitted midpoint. `cv_positive` is the fraction of draws with positive saved loss across three folds. This check carries no formal significance interpretation. `coverage` and `confounding` require all parents of each designated term to survive. `extra` counts retained added noise columns only among reduced fits. Full-block fallbacks count toward coverage and are reported separately.

The first five numeric columns are mean PEHE. Clean uses all 32 original columns. Wide uses all 232. The other three columns use masks on the wide input. The standard error is for the paired difference between the candidate and unfiltered wide. The last column reports the fraction of candidate fits that kept all columns.

| Example | Clean | Wide | Prototype | First joint | Candidate | Paired SE | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed | 0.469 | 0.612 | 0.438 | 0.413 | 0.412 | 0.018 | 3% |
| Disjoint | 0.461 | 0.632 | 0.506 | 0.477 | 0.469 | 0.015 | 0% |
| Shared | 0.480 | 0.622 | 0.340 | 0.353 | 0.355 | 0.015 | 3% |
| Product | 0.900 | 0.915 | 0.917 | 0.706 | 0.685 | 0.026 | 3% |
| Curved | 0.765 | 0.873 | 0.851 | 0.548 | 0.579 | 0.027 | 6% |
| Binary | 0.180 | 0.156 | 0.149 | 0.159 | 0.155 | 0.004 | 2% |
| Diffuse effect | 0.540 | 0.900 | 0.907 | 0.867 | 0.866 | 0.010 | 41% |
| Diffuse null | 0.403 | 0.423 | 0.519 | 0.426 | 0.417 | 0.011 | 61% |
| Correlated null | 0.450 | 0.607 | 0.636 | 0.306 | 0.304 | 0.021 | 0% |
| Aligned null | 1.164 | 0.812 | 1.400 | 1.284 | 1.293 | 0.024 | 0% |
| Independent null | 0.390 | 0.256 | 0.249 | 0.263 | 0.254 | 0.006 | 89% |
| Variable midpoint | 0.481 | 0.673 | 0.440 | 0.436 | 0.436 | 0.025 | 5% |
| Variable marginal mean | 0.534 | 0.676 | 0.504 | 0.517 | 0.520 | 0.021 | 2% |
| Variable null | 0.394 | 0.289 | 0.298 | 0.347 | 0.334 | 0.013 | 3% |
| Two-level inputs | 0.468 | 0.672 | 0.402 | 0.377 | 0.385 | 0.018 | 2% |

**Sparse effects.** The mixed example retained the weak assignment modifier in 89% of draws and the pure modifier in 67%, versus 69% and 47% with the prototype. In the product example, 65% of designated interactions retained both parents. The fully disjoint interaction survived in only 45% of draws. Results depend on how the downstream learner uses the selected terms. The proxy can do better than its clean version because the clean fit keeps all 32 original measurements and the screen can discard irrelevant original measurements too.

**Diffuse effects.** The candidate retained the entire block in 41% of draws. Across all draws it kept 50% of designated modifiers, compared with 13% for the prototype. PEHE still rose from .540 clean to .866 after adding noise. This is a substantial unresolved width penalty.

**Confounding.** The strongly correlated pair survived on every draw. Mean absolute query-average error fell from .539 unfiltered to .108 with the candidate. In the diffuse null the candidate retained 81% of confounders, with error .261 versus .335 unfiltered and .100 clean.

**Binary and null outcomes.** Wide and screened binary PEHE differed by less than .001. The independent null kept the full block on 57 of 64 draws. Under the variable null, reducing the inputs increased PEHE from .289 unfiltered to .334 while reducing query-average error from .146 to .088.

**Adverse result under the aligned null.** The screen kept both parents of the assignment product on all 64 draws. The proxy's mean PEHE was 1.293 versus .812 unfiltered. Variable effects improved three-fold factual loss on 63 of 64 draws despite a true zero effect. The sign of the product predicts assignment and multiplies a third measurement in the outcome. Restricting the proxy to a linear and quadratic adjustment leaves a strong conditional association. Retained inputs and validation gains alone do not rule out residual confounding.

### What the invented examples cover

The script fixes the random stream from 491723, draw number and family position. Independent noise, scale, orientation and column order use 882569, draw number and width. Continuous outcomes use independent unit Gaussian noise. Assignment uses a logistic link with probabilities compressed to [.03, .97] and a draw-level intercept with SD .27. The treatment effect scale varies by a factor drawn uniformly from [.8, 1.2].

- The mixed, disjoint and shared linear families vary the overlap of the assignment, prognosis and modifier sets. The mixed treatment contrast has a weak assignment parent, a pure modifier and a shared prognostic parent. The product family combines a shared parent with an entirely separate product. The curved case uses a quadratic confounder and a separate square modifier. The binary family applies a logistic link separately to each potential-outcome mean. Its modifier coverage counts designated logit interactions, while query errors use risk differences.
- The diffuse examples spread the effect or the common assignment and outcome signal across the original 32 measurements. The correlated null uses a standardized difference with correlation drawn uniformly from [.86, .99]. The aligned null shares the sign of a product between assignment and prognosis and also multiplies that sign by a third covariate in the response. The independent null has no measured predictors of assignment or outcome.
- The variable families vary the number of correlated predictors, their overlap with modifiers, the amplitude and the orientation of confounding. They use either a simple midpoint, a simple marginal mean or zero treatment effect. The ordinal example uses two-level measurements with differing prevalences, including for the added noise. All generator indices are confined to data construction and evaluation.

### Development record

The [script](wide_sim.py) retains the prototype and the first joint method for replay. Pilot methods replace individual functions temporarily inside the simulation process. Run the script separately from production work. Early comparisons overlap and motivated later choices. All simulation families remain development material.

1. An initial 20-draw check of the first 11 families at 384 rows and 192 columns used draws 0–19. Mixed modifier coverage rose from .717 to .850 and disjoint coverage from .383 to .633. The ridge proxy still gave a mean absolute query-average error of .567 on the aligned null. The prototype screened treatment and prognosis separately at √(2 log(2p)), followed by an interaction score using their residual product at √(2 log p). The first joint version used the new score directions with separate dimension counts of 4p for squares, 2p(p+1) for products and four times the larger of p and the eligible pair count for correlated differences. It checked each channel separately for diffuse signal at m + 3√(2m) and used no extra requirement to activate reduction.
2. The [threshold pilots](wide_pilots.csv) compared final counts p/2 and 2p, a joint squared norm cutoff 2 log(p log p), and four variants favoring assignment or combined assignment and treatment slopes. At 448 rows, broadening to p/2 raised mixed modifier retention from .907 to .921 and increased mean proxy PEHE from .353 to .373. Giving assignment special priority showed inconsistent gains.
3. The [activation pilots](wide_guard.csv) tried the 16p main-score requirement or any detected parent, an extra-channel penalty log n, fourfold larger nonlinear dimension counts, a pilot with treatment interactions penalized by n/8 and an adaptive requirement for isolated interaction scores. They also combined the higher nonlinear penalties, activation rule, log n cost and interaction pilot. At 288 rows the stricter nonlinear penalty plus activation reduced the frequency of screening under the independent null from .817 to .133. It reduced product coverage from .317 to .233. This motivated a separate opportunity for products involving a supported parent.
4. The [posterior comparison](wide_posterior.csv) added a seven-component mixture over nonempty channel subsets to the revised screen. The alternative Gaussian score variance was 1 + 2 log p. Prior expected count was log p or one plus the number of supported main controls. The decision used equal omission and inclusion losses or a threefold omission penalty. At 480 rows equal losses cut mean retained added noise in reduced mixed fits from .913 to .391, while pure modifier recovery fell from .792 to .625. I kept the simpler joint decision.
5. The [centering comparison](wide_center.csv) replaced A−½ with w or the equal blend of both in the interaction score. At 384 rows the blend improved mean PEHE from .528 to .518 under a simple marginal mean and worsened it from .491 to .503 under a simple midpoint. Neither replacement consistently improved the comparisons. The final screen uses A−½ and remains vulnerable if incorrect prognosis creates apparent slope differences.

## Numerical checks

Sixteen focused tests cover split isolation, activation, arm swaps, feature transformations, degenerate inputs, ties, squares beyond the pair limit, correlated differences and diffuse evidence. A further 96 draws from the stream keyed by 832415 passed simultaneous row and column permutation, independent sign and scale changes from 10⁻¹²⁰ to 10¹²⁰, assignment reversal and an affine response change with a treatment-specific offset. The masks agreed after undoing permutations. The counts were 90 reduced, four weak and two diffuse. The standalone checks also compute the Gaussian rank example. A replay of the first case and row count of each historical pilot CSV matched all reported fields.

## Reproduction

Run from the public source root with fresh output paths. The first 11 case names are specified explicitly for the historical posterior comparison. They reproduce the original order in the generator.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
~/thisenv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_round8_wide_screen.py
script=docs/swarm/round8/wide_sim.py
~/thisenv/bin/python -B "$script" --checks
~/thisenv/bin/python -B "$script" --draws 72 --rows 256 448 --fit \
    --cases mixed disjoint shared binary iid_null \
    --methods prototype joint broad strict uniform priority assignment reliance shared \
    --out replay_pilots.csv
~/thisenv/bin/python -B "$script" --draws 60 --start 100 --rows 288 512 --fit \
    --cases mixed disjoint shared product binary iid_null aligned_null \
    --methods prototype joint guard bic sparse adjusted adapt combined --out replay_guard.csv
~/thisenv/bin/python -B "$script" --draws 72 --start 220 --rows 256 480 --fit \
    --cases mixed disjoint shared product curved binary diffuse_effect diffuse_null \
        correlated_null aligned_null iid_null \
    --methods prototype joint candidate slab symmetric empirical --out replay_posterior.csv
~/thisenv/bin/python -B "$script" --draws 36 --start 360 --rows 384 --fit --cv \
    --cases variable marginal variable_null ordinal mixed disjoint \
    --methods prototype joint candidate empirical orthogonal blend --out replay_center.csv
~/thisenv/bin/python -B "$script" --draws 64 --start 600 --rows 432 --width 232 --fit --cv \
    --paired --methods unfiltered prototype joint candidate --out replay_results.csv
```
