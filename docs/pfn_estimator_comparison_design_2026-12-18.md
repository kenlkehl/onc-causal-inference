# Design of the PFN estimator comparison

December 18, 2026 · Written before scoring any comparison model

## Decision

Can any of the three changes improve individual treatment effect predictions on new synthetic populations, recover interactions when there is adequate evidence and avoid inventing benefit in null or purely prognostic cases? This is an engineering comparison. It cannot validate the identification assumptions in clinical records. The independent [mathematical analysis](pfn_estimator_theory_2026-12-18.md) and [first pilot](pfn_v5_pilot_2026-12-18.md) motivate the three factors.

## Matched adaptation

Use the original v4 step 5,500 checkpoint, SHA-256 `4f81404c858ed840303050a0a7e98d2c927211d1d07d3d0c1829e434dd07cbcc`, with the AdamW optimizer state intact. Use the v5 prior for all adaptation. Hold the learning rate at the inherited value 0.0002434353 and clip the global gradient norm at 1 per 12-study update. Use 64 updates per fit, 128 queries and log-uniformly sampled contexts from 1,000 through 5,000. Training uses BF16 attention and evaluation uses FP32 attention. Keep the mixed ridge implementation. Apply the regular role hint process during training. Do not supply any hints, oracle data, assignment regime indicators or hidden variable labels for evaluation.

For each of three training sequences (18460820, 28136400, 33176200), run all eight binary combinations of the factors below. An additional comparison uses pure normalized MSE with the original numerical weights. Sequence 18460820 reproduces the draws in the previous pilot. Use per-study digests of all covariates, outcomes, treatment, role hints and oracle quantities to verify pairing. Only the order of jobs on the two local GPUs is flexible. Use the final fit in every cell without early stopping or checkpoint selection.

### Factor 1. Pure MSE for both effect losses

The final effect and the auxiliary ridge effect share a context-defined normalization. If $R$ is the mean squared normalized error for one study, the usual loss is $R+0.5\sqrt{R+0.0001}$. Its gradient relative to pure MSE is multiplied by $1+0.25/\sqrt{R+0.0001}$. This upweights studies with small current errors. Replace this function by $R$ in both terms.

The fixed coefficients in the main comparison match the root mean square **parameter gradient norm per study** at the starting checkpoint. Separate [calibration](../scripts/pfn_estimator/calibrate.py) on 144 independent training-like studies (63000102–63000245) gave the following multipliers.

| Term | Default coefficient | MSE multiplier | New coefficient |
|---|---:|---:|---:|
| Final CATE | 0.85 | 2.73236 | 2.32251 |
| Auxiliary regression CATE | 0.35 | 3.03233 | 1.06132 |

These are global constants. They do not depend on the current study, its outcome or the model's current error. They match each term separately before clipping. They do not match individual update directions, gradient cancellation within a batch or the influence of AdamW moments. The unscaled MSE comparison checks sensitivity to the weighting decision. The outcome histogram, treatment propensity and variable role loss weights remain fixed.

### Factor 2. Preserve adjusted means after attention

Use the [explicit point estimate](../scripts/pfn_estimator/estimator.py) given by each adjusted regression arm plus its learned calibration shift. Preserve this mean after adding the attention logits. In continuous outcomes use centered units of the context SD. In bounded outcomes invert the logit offset, including the extended RMST tail map. Replace the two outer histogram levels with 0 and 1 for binary and normalized RMST, and −12 and +12 centered SD units for continuous outcomes. Retain the 127 interior levels. Project targets just inside the support by a numerical margin of 0.00001 when needed. Record the clamping rate, label truncation count and maximum moment error.

Given completed logits $l_j$, levels $v_j$ and desired mean $m$, the projected probabilities satisfy

$$
p_j \propto \exp(l_j+\lambda v_j), \quad \sum p_j v_j=m.
$$

This is the minimum KL divergence to the original softmax under that constraint. Find the scalar root by bisection and differentiate the moment equation implicitly using $\partial E[v]/\partial\lambda=\operatorname{Var}(v)$. Split each in-support training label across its two adjacent **outcome** levels using linear weights with the same expectation. The attention path still shapes the distribution. It cannot override the adjusted point prediction. This tests the readout, endpoint support and label construction as one design. The solver and its learned calibration shifts may themselves be biased.

### Factor 3. Bayesian selection of candidate interactions

The [working posterior](../scripts/pfn_estimator/bayes.py) replaces the neural pair multiplier. The upstream all-pairs screen, its shortlist and the downstream ridge fit stay in place. The ranking procedure still sees only a shortlist of products in the last stage.

For each candidate standardized product, fit two arm-specific slopes of the standardized leave-one-out outcome residual on the product. Include an intercept and both lower-order variables within each arm. Restrict the fit to patients with both variables observed. Estimate a variance using a leverage-adjusted sandwich (HC3) with a regularized model-based floor. A pair with fewer than 16 complete patients in either arm, less than eight effective product observations, or near-zero residual product variation gets no additional coefficient. The effective count is $(\sum q_i^2)^2/\sum q_i^4$ after projection on the lower-order terms. These support rules are design choices.

Let $b$ be the two slopes, $V$ the two estimated variances on the diagonal and $S_h$ a prior covariance. The marginal likelihood under hypothesis $h$ is the bivariate normal density at $b$ with mean zero and covariance $V+S_h$. Average over three possible contrast SDs (0.15, 0.4, 0.8 residual SD units) with equal weights. With $M=P(P-1)/2$ pairs in the original table, the odds relative to no pair are as follows.

| Residual slopes under the hypothesis | Prior odds |
|---|---:|
| Neither arm has a product term | 1 |
| Common prognostic product $(g,g)$ | $0.75/M$ |
| Only one arm has a product $(d,0)$ or $(0,d)$ | $0.125/M$ each |
| Common midpoint and contrast $(g-d/2,g+d/2)$ | $0.10/M$ |

The independent zero-mean normal coefficients have SD 0.5 for $g$ and the mixture above for $d$. Use the sum of the last three individual posterior probabilities as the probability $p$ of a contrast. Map this to a ridge multiplier $\min(1,\sqrt{\lambda_{min}p/(D(1-p))})$, with $D$ the sum of squares of the product times residualized treatment, and $\lambda_{min}$ the smallest learned treatment penalty. This targets retention $p$ for an isolated column at the smallest penalty. Larger penalties shrink more. The nuisance model, context-dependent residual imputation under censoring, incomplete measurements, upstream selection, correlated products and CV mixture make this approximate. A large posterior score is evidence under this working likelihood. It is not a clinical probability or a guarantee on the rate of false discoveries.

## Evaluation

The [case generator](../scripts/pfn_estimator/panels.py) builds 1,788 cases. The digest list of inputs and targets has SHA-256 `a281a83d359c4972b79491431921bc79aea65359ef5dbcbf5cfb8bbdc9bf8cce`. Score all fits on the same patients and treatment assignments. The sealed studies remain untouched.

| Source | Cases | Purpose |
|---|---:|---|
| Previous pilot | 660 | Development comparison including the exact assignment reversals |
| Fresh independent incomplete-record studies | 576 | Primary transfer check. 24 new base populations, two assignment designs, four laws, three outcomes |
| Fresh clean controls | 216 | 12 seeds with weak, strong, main and null effects, 500 columns, 2,048 context patients |
| Fresh v5 prior | 120 | In-distribution error on unseen studies |
| Structural controls | 216 | 12 seeds, six mechanisms, three outcomes, 500 columns, 2,048 context patients |

The independent panel includes missingness, skewed noise, nonlinear prognosis, correlated inputs, log-odds, risk difference and relative risk laws, and arm-dependent censoring. Cases share the same base patients across related contrasts. The independent equations are reused from development with new coefficients and populations. This is a check on generalization to draws from those equations, not transport to a new clinical site. Evaluate the oracle effects of the underlying full attributes, including when some attributes are obscured. This adds error irreducible from the visible record alone.

In the structural controls, one pair can be prognostic only, a common cause of treatment and prognosis, an instrument, or a joint prognostic and treatment feature. A fifth case has only a main modifier with selection on a prognostic variable. The sixth adds correlated proxies, missingness and heavy-tailed distractors under a prognostic null. Survival controls allow distinct early and late hazard effects. Measure both the average effect error and mistaken patient variation since a spuriously large constant estimate can have zero within-study deviation.

## Analysis

Use study-weighted CATE RMSE and within-study squared error relative to flattening each model's predictions at their own study mean as the main transfer measures. Also show arm RMSE, null false heterogeneity, average effect RMSE, projection of centered predictions on true effects, and calibration of centered truth on estimates. In the exact binary null summarize half the change of the average estimated effect after reversing assignment. For the study family with fixed known effects, check preservation of real effects as well as nulls. Report binary errors in risk percentage points, RMST as percentage points of the normalized horizon, and continuous outcomes in noise SDs.

Calculate paired differences on identical evaluation seeds. Average squared errors before taking square roots. Resample whole populations with replacement and keep all variants paired. Show variation across the three training sequences separately. Factor contrasts average squared errors across the other factors before taking roots. Interpret intervals as descriptive, conditional on the parent checkpoint, training setup and study family. There is no adjustment for multiple comparisons. In particular, the three training sequences share their original initialization and optimizer history.

A change is promising for further work if its benefit on independent cases is reproducible, improves patient differentiation and protects negative controls. A large gain on a single easy mechanism alone is insufficient evidence to restart production.
