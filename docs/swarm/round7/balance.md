# Nonlinear refitting of the phrase candidate

**An optional experimental change.** The inverse-weight prediction criterion improved on all 12 initial development draws and worsened on five of six supplemental assignment-only draws. The population estimates were mixed. One confounded null still had a large positive estimate. Good factual prediction, calibration and effective sample size cannot establish adequate confounding control.

Set `use_phrase_adjustment=True, use_phrase_balance=True` in V3.5, or call `fit_phrase_candidates(..., balance=True)`. The second switch defaults to false. Enabling it requires phrase adjustment. It changes the existing phrase candidates. The Riesz library, support checks, targeting routine and estimand stay in place. Other components can react indirectly to the changed nuisance predictions.

**Version of the experiment.** The tables below describe the pilot before removing duplicated product terms. Use revision `686a266d` to replay that version. Subsequent Round 7 source excludes the same pair from the second product search when it already appears in the assignment model. The original screening threshold is unchanged and the signed interaction can still use the inherited term. This fix does not remove distinct pairs whose columns happen to be highly correlated.

## Why try this

Let p be the true treatment probability, q its estimate, μₐ the true arm mean and mₐ its estimate. On fresh observations with inverse fitted probability weights, the conditional drift of a pre-target AIPW contrast is

    (1 − p/q)(m₁ − μ₁) − (1 − (1−p)/(1−q))(m₀ − μ₀).

A shared omitted interaction can make both errors large in the same patients. A raw product can be predictive and still extrapolate too aggressively when one of its factors saturates. A nearly correct ranking can also produce poor inverse weights when the fitted log odds are too extreme. The [theory memo](theory.md) describes the more general identity for the actual Riesz weights. Neither identity predicts the realized error of a targeted, stacked estimate.

### Algorithm

1. Keep the existing [phrase adjustment](adjustment.md) screens. Record the two parent columns of every screened product. No new variables compete in the search for main effects or signed treatment interactions.
2. For selected pairs from the compact numeric, structured and latent statement matrix, retain the original product and add a version formed after applying tanh(2x/s) to each parent, where s is its training SD. The input has already been centered and missing measurements map to zero. A factor near zero keeps its sign and a factor one SD from zero has nearly saturated. Skip constant or linearly redundant versions and products involving the wide lexical dictionary. Standardize on training rows and retain the existing five-SD extrapolation cap.
3. Refit assignment with these additional columns. Form z, the standardized fitted log odds, and two standardized functions, tanh(1.5z) and |z|. Project out the training intercept and linear z from each. These terms let the slope change in the tails without simply adding a second copy of the linear predictor. Refit the logistic ridge jointly with the two residual columns. All assignment fits use X and A alone. This is a working model with no monotonicity or exact balance guarantee.
4. Use the original screen's training residuals and variances to preserve its outcome and treatment-interaction choices. Add bounded versions of the common prognostic products, including the main effect of a selected modifier. Refit the pooled model once. Additional columns use the existing main-effect ridge penalty of 64, multiplied by the pilot noise fraction for continuous outcomes. Binary fits retain the existing 0.25 multiplier for their loss convention. The treatment main effect and signed terms keep their original penalties.

[Implementation](../../../oci/swarm_pipeline/phrase_balance.py) and [call sites](../../../oci/swarm_pipeline/phrase_adjustment.py) use the current training complement only. Fits and scores generated inside a complement can use their own labels. They are training features, without a claim of internal unbiasedness. Each inner complement, nested subfit and outer refit builds them afresh. Held-out and query rows use the fitted transformation independently. The RMST call has y=None and only changes assignment. No event, censoring time or pseudo-outcome is used by this refit. The existing small-sample and rare-arm fallback remains active.

## Exposed development comparison

Source began at `ab45964c` with the phrase candidate and the coordinator's assignment-based wide-column cap. The [replay script](balance_checks.py) uses the factual study returned by `scripts.swarm.round7_development.get_draw(...)[0]`, canonicalizes units and makes five treatment-stratified folds with seed 17, corresponding to estimator seed zero. It omits the other candidates, stacking, Riesz fitting, neural encoders, transport, support decisions, query effects and deployment gates. These are standalone comparisons of nuisance fits, including the existing TMLE helper. No full-pipeline performance follows from these results.

The [draw-level archive](balance_development.csv) includes all four variants on draws 0 and 1 of R4_01 and R5_01, 02, 06, 07 and 08. The table averages each diagnostic over the same draws. Binary log loss and continuous RMSE divided by the observed outcome SD each have six draws. The other columns use all 12. The balancing loss, averaged over arms, is the mean of Iₐ(wₐ−1) − (1−Iₐ)log(wₐ−1) with wₐ the inverse fitted arm probability. The last column takes the smaller within-arm Kish effective sample size divided by the size of that arm.

| Variant | Assignment log loss | Binary log loss | Continuous normalized RMSE | Balancing loss | ESS fraction |
|---|---:|---:|---:|---:|---:|
| Plain phrase fit | .51329 | .52812 | .39400 | .13415 | .24418 |
| Bounded products only | .51130 | .52632 | .39460 | .12918 | .24872 |
| Assignment curve only | .51156 | .52812 | .39400 | .10056 | .39243 |
| Both refinements | .50952 | .52632 | .39460 | .09496 | .39685 |

Both refinements improved assignment loss on 9 of 12 draws, factual outcome loss on 7, balancing loss on 12 and the ESS fraction on 11. The sum of absolute residual calibration moments rose from .01771 to .01970. The average continuous outcome prediction deteriorated slightly.

The next table reports standalone ATE estimates with a 1.5% propensity clip and explicit inverse weights. That path through the existing TMLE helper caps weights at 50. The final column repeats the comparison with the earlier 3% clip. Values stay in their original units. Reference values are rounded public targets from the [earlier adjustment report](adjustment.md). They were already known. We used factual prediction and inverse-weight diagnostics for development and never selected by treatment direction, closeness to a null, or agreement with any target.

| Study | Draw | Reference | Plain | Both | Plain → both at 3% |
|---|---:|---:|---:|---:|---:|
| R4_01 | 0 | .0000 | .0309 | .0191 | .0323 → .0191 |
| R4_01 | 1 | .0000 | .0354 | .0188 | .0370 → .0188 |
| R5_01 | 0 | .0000 | −.0853 | −.0228 | −.0548 → −.0194 |
| R5_01 | 1 | .0000 | .1700 | .1345 | .1648 → .1316 |
| R5_02 | 0 | .0000 | .0703 | .0725 | .0732 → .0725 |
| R5_02 | 1 | .0000 | .0462 | .0351 | .0464 → .0351 |
| R5_06 | 0 | .0578 | .0778 | .0712 | .0641 → .0649 |
| R5_06 | 1 | .0578 | .1048 | .0936 | .1151 → .0936 |
| R5_07 | 0 | .0726 | .3672 | .3288 | .3808 → .3371 |
| R5_07 | 1 | .0726 | .1983 | .2437 | .1999 → .2266 |
| R5_08 | 0 | .4256 | .4094 | .3556 | .4209 → .3832 |
| R5_08 | 1 | .4256 | .3622 | .3255 | .3537 → .3159 |

The null on R5_02 draw 0 stayed far from zero relative to its raw SE of .0280. Both R5_07 estimates remain well above the reference and both R5_08 estimates moved farther from it. The direction of small improvements on some draws changes with the clip. Smaller estimated uncertainty does not account for residual confounding.

### Sensitivity to the targeting call

The first reporting-script replay used the propensity-only route for the 1.5% comparison. That bypassed the explicit-weight cap. The absolute difference in the estimate reached .01403 across the 48 cells. The table keeps the pilot convention and original values. The archive adds `tm_no_cap` and `se_no_cap` for the propensity-only route under the same probability clip. At 3% the inverse weights cannot exceed 33⅓. The balancing loss, ESS, AIPW and unnormalized IPW diagnostics all use probabilities clipped to 1.5% without the extra cap. This discrepancy affected reporting alone. The production estimator was unchanged.

### Other assignment-only development draws

A [supplemental check](balance_assignment.csv) used X and A alone on R5_03 and R5_04 with RMST endpoints and R5_05 with a binary endpoint, draws 0 and 1. It used the same five training splits and passed y=None. This check followed development of the component and did not prompt a fit change.

Assignment loss improved on only two of six draws, balancing loss on one and ESS fraction on one. R5_03 draw 0 went from .750 to .492 in ESS fraction. R5_04 draw 0 went from .439 to .266. This is meaningful counterevidence, particularly for the assumption that nonlinear calibration protects against extreme weights. These checks provide no evidence about censoring adjustment, follow-up support or RMST accuracy.


## Independent synthetic examples

The [example archive](balance_independent.csv) uses seven constructed relationships, 12 training seeds numbered 0–11, n of 240 or 960, and 2,048 fresh evaluation covariates per fit. Inputs comprise seven normal columns and a fair sign rendered as a one-word statement, with 14% of signs replaced by observed missingness. Missingness maps to zero in the data-generating relationship. The examples vary the shape of a shared predictor. Several include a real, varying treatment effect. The saturating examples also mix a second assignment mechanism into the treatment probability. They illustrate one use for the refit and cannot establish its prevalence or generality.

After prediction we used the known means and probabilities at the evaluation covariates to average the pre-target drift above. The table averages the absolute value of this mean over seeds. This is conditional drift for the pre-target score, with Monte Carlo integration error. It excludes noise from a realized validation outcome, nuisance stacking and targeting.

| Shared relationship | n=240 plain → both | n=960 plain → both |
|---|---:|---:|
| Sign step | .1063 → .0653 | .0980 → .0400 |
| Arctangent | .3301 → .0833 | .3334 → .0237 |
| Truncated product | .0799 → .0387 | .0619 → .0068 |
| Raw product | .0401 → .0330 | .0061 → .0063 |
| Additive | .0904 → .0892 | .0187 → .0192 |
| One-sided quadratic | .1709 → .1692 | .1493 → .1397 |
| Noise only | .0112 → .0124 | .0028 → .0027 |

The one-sided quadratic still had substantial drift. Without signal, assignment RMSE increased from .0886 to .0929 at n=240 and from .0472 to .0487 at n=960. In larger raw-product and additive examples drift also increased slightly. Unmodelled structure, latent causes missing from the observations, insufficient overlap and selected terms fitting noise remain concerns.

## Development history and limits on interpretation

The [exploration archive](balance_search.csv) records 192 settings and five corrected diagnostics. Each row summarizes paired changes against the unrefined component across the same 12 public draws. Negative changes favor a loss, positive changes favor ESS. Counts use a numerical tie tolerance of 1e−7. This was a broad development search on exposed data. Only the four variants in the final component comparison were replayed using the complete production selector and exact pair identities. The earlier probes used cached training-fold designs, occasionally approximated a fit and are unsuitable for claims about a deployable estimator.

- **Fixed** varied the assignment or outcome slope penalty by factors of ⅛, ½, 2 and 4. It added pilot probabilities, logits, inverse probabilities and prognostic indices to the outcome model. It also compared median splits, tanh, square, capped cube and a tanh plus absolute-value basis on all columns, assignment-selected interactions or pilot indices. Halving assignment penalties raised mean log loss by .00155 and balancing loss by .01866. An exploratory `short` slice included the last base column when no interactions were selected. The five `recheck` rows restrict the slice to selected interactions even then. Neither slice is used by the estimator.
- **Shape** transformed the compact matrix, the full pair search or an added compact dictionary. Choices included soft saturation, signs, training ranks and a mixture of ranks and raw values. Replacing all inputs with tanh at scale 1.5 worsened the continuous normalized RMSE by .06173. In a descriptive check we also scored residual associations with compact and lexical products, powers, thresholded factors and triple products on R4_01, R5_02 and R5_07. These checks used out-of-fold residuals and a shared illustrative feature map, without a claim of independent validation.
- **Refine** held the original support fixed and added functions of the product, its parents or both. It tried signs, ranks and tanh at scales 1.5 and 3. A second group varied fitted-logit terms alone or with the bounded products. The exploratory code matched raw products to compact pairs by training correlation. Production records the actual selected indices, excludes lexical terms and removes redundant products.
- **Tan** tried calibration on selected products, the raw assignment design, compact transformations of the pilot log odds, quantile indicators and combinations. It compared the existing exponential balancing loss with a linear quadratic-weight fit. Designs used only X and A. The anchor for training was a one-step case-deletion approximation conditional on the full training support. Trial anchors included the inverse pilot, half its log odds and a constant. This procedure did not evaluate the nested Riesz stack. The anchored raw design with penalty .05 increased balancing loss by .15786. A low-dimensional logit recalibration from a constant anchor reduced it by .03967. This motivated the compact assignment correction and left Riesz untouched.
- **Pilot** compared projections of the fitted-logit terms, using ordinary or Bernoulli-variance-weighted residualization or no projection. It also checked removal of nearly collinear bounded products, residualization against their raw versions, ridge penalties 32, 64 and 128, and soft inclusion of up to six additional compact products weighted by the squared training scores. The latter had limited predictive benefit and added another adaptive selection step. Ordinary projection reduced the slope displacement seen with the unprojected curves. A clipped linear basis had slightly better mean assignment loss than the chosen smooth curve, by about .00023. We kept the smooth transition and standard main-effect penalty. Neither choice has a unique theoretical optimum.

The pilot and production archives use `ll_a` for treatment log loss, `ll_y` for the endpoint-specific factual loss, `tan` and `ess` as defined above. The search table splits the outcome loss into binary and continuous columns. `ae` is the mean treatment residual times standardized fitted log odds. `my` is the corresponding outcome moment with standardized factual means and residuals measured in outcome SDs. `cal` sums their absolute values. `co` is the correlation of the residuals. In the production archive `tm` and `se` are the TMLE estimate and raw standard error, and `tm3` and `se3` their 3% sensitivity. `dr`, `plug` and `ipw` report the pre-target AIPW, plug-in and unnormalized IPW contrasts. In the synthetic archive `er` and `mr` are propensity and pooled arm RMSE. Drift uses the fresh-covariate formula above.

### Reselection of an adjustment term

The pooled fit already contains assignment-selected products. The outcome bank can select the same product again. If this happens, a bounded version can enter through both the assignment and the outcome selections. The code drops a bounded copy of a raw parent product only when it is redundant with that raw product. It does not deduplicate across screens.

This is an unintended penalty change. For two identical columns with the same ridge penalty λ, fitting a total coefficient b at minimum penalty puts b/2 on each column and costs half as much as a single coefficient b. This may help an unusually strong shared predictor and can also relax regularization in sparse cells or spend a slot on a redundant term. The pilot source and results above retain this behavior. A future revision could exclude repeated common effects at the outcome screen while keeping a signed interaction eligible, then evaluate that choice separately.

The [training-only check](balance_overlap.csv) repeated the raw and bounded fits on the 60 public training complements used for the first comparison. In 29 complements both screens supplied raw terms, and in 25 both supplied bounded terms. There were 62 assignment and 113 additional raw terms, with 57 and 109 bounded terms respectively. No overlap reached an absolute training correlation of .99. The largest absolute correlations across the two sets were .749 for raw and .782 for bounded products. The file counts additional terms matching at a maximum pointwise difference of 1e−10, either sign at absolute correlation above 1−1e−10 and near matches above .99. A maximum of zero denotes no pair or zero correlation.

A stress example confirmed that repetition is possible. Use NumPy default RNG seeds 0–3, 720 rows, a standard normal column and an independent fair sign, with no lexical columns. For their product g, draw assignment with probability expit(1.5g) and set both binary arm outcomes to the indicator g>0. In all four training fits the outcome screen reselected the assignment product and the refit added its bounded version twice. The public checks cover the outer training complements only. Smaller nested fits may behave differently.


## Verification

Run from the project root with a single CPU thread per math library and offline model access.

```bash
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q tests/test_phrase_adjustment.py tests/test_phrase_balance.py
python docs/swarm/round7/balance_checks.py
python docs/swarm/round7/balance_checks.py --development
python docs/swarm/round7/balance_checks.py --assignment-only
```

The combined public suite passed 20 checks in the component workspace. The [new tests](../../../tests/test_phrase_balance.py) cover numerical orthogonality, informative nonlinear interactions, treatment reversal, outcome rescaling, nominal recoding, arm rarity, tiny samples, outcome-free assignment, constant predictors, a pure signed product, singleton and reordered queries and the presence of unrelated unfamiliar measurements. The extended [nested tests](../../../tests/test_phrase_adjustment.py) perturb outer and inner labels on fixed partitions with two and three inner folds. They replace the other learners with constant comparators and stop before targeting.
