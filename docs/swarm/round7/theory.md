# Round 7 theory review of UnifiedCausalPipelineV35

24 December 2026 · Public prior source and reports · Development proposals

**Test two changes independently.** Make the arm predictions reflect the same treatment residual used in the effect loss. Give the nuisance and effect libraries a sparse product candidate whose inputs need no marginal signal. The first addresses attenuation in the gate. The second addresses omitted adjustment variables and effect modifiers. Neither establishes identification. Keep population withholding and patient warnings separate.

I read the [previous decision](../round4/report.md), [audit response](../round4_response/report.md), [theory note](../round4_theory.md) and active estimator code. The [checks](theory_checks.py) use public helper functions on constructed tables and independent synthetic features. [Results](theory_checks.json) concern components only. There were no full pipeline fits or benchmark inputs.

## 1. Population drift and spurious variation are different failures

Let X contain the observed pre-treatment history. For iid patients, identifying the context ATE and conditional means requires consistency, exchangeability conditional on X and both arms represented with positive probability on target support. A conditional effect at a query also needs applicable context support and stable conditional outcome laws. Unmeasured information in missing notes may violate exchangeability even with a predictive missingness indicator. Restricting to overlap changes the population. For RMST assume independent censoring given X and A and observable follow-up wherever survival contributes to the restricted integral.

Fix training fits. Write pₐ for true treatment probability, Iₐ for its indicator, μₐ for true arm mean, mₐ for its estimate and wₐ for a fitted inverse weight. On fresh data the conditional AIPW estimate minus truth is

    E[mₐ + Iₐ wₐ (Y − mₐ) − μₐ | X] = (1 − pₐ wₐ)(mₐ − μₐ).

A conditional pseudo-outcome bias hₐ adds pₐ wₐ hₐ. The code targets on the same pooled out-of-fold observations used for reporting. Continuous targeting adds a weighted mean residual with denominator Σ Iₐ wₐ. Binary targeting solves an intercept score on the logit scale. The displayed identity is for the pre-target score. It cannot reconstruct a realized targeted error. The influence-function variance and fold floor do not detect a common drift. Measure balance under the actual arm weights as well as inverse fitted propensities. The final targeted estimate uses the Riesz weights when available, whereas the inner effect residuals use fitted propensities.

For e=p₁, q=ê, W=A−q, R=Y−[(1−q)m₀+q m₁], τ=μ₁−μ₀ and v=e(1−e), the unrestricted squared R-loss target satisfies

    τ_R − τ = (e−q)[(1−q)(μ₀−m₀) + q(μ₁−m₁)] / [v + (e−q)²].

This follows by expanding E[WR | X] and E[W² | X]. Using the same q in the marginal outcome and treatment residual cancels the term proportional to (e−q)²τ. Perfect arm means suffice here even with a wrong propensity. The equality need not hold for capped pseudo-targets, restricted learners, or the gate using a flat baseline.

**Two binary nulls.** Take U,V,X independent fair signs, g=UV and e=.5+.25g. Both arm risks equal .5+.25g. With q=.5 and constant factual arm means, the active targeting helper returns a risk difference of .25. Supplying either correct nuisance restores zero in this exact table. Replace both arm risks with .5+.25gX. The marginal estimate now equals zero even with both nuisances omitted. Yet a false direction .25X improves the factual and R losses at q=.5, and both gate versions below select full variation. Correcting e closes both gates. This demonstrates why a flatness rule cannot repair population drift and why a correct ATE cannot establish conditional validity.

## 2. Align the gate with the conditional effect objective

In [unified_v3.py](../../../oci/swarm_pipeline/unified_v3.py), `_fit_pooled_midpoint_inside_tr` trains against Y−(A−½)τ₀ for a constant contrast τ₀. Stage 6 holds that midpoint fixed while adding (A−½)αd to factual predictions. `_select_deployed_rule_oof` also checks R loss using (A−q)αd. Its baseline residual reduces exactly to Y minus the factual flat arm prediction.

Suppose e is constant, outcomes continuous, τ₀=E[τ], d=τ−τ₀ and the transformed-outcome conditional mean is learned perfectly. Then the flat residual is (A−e)d plus mean-zero noise. Arm standardization adds no shift in this example. The expected changes at amplitude α are

    factual MSE change = (α²/4 − 2vα) E[d²]
    R-loss change      = v(α² − 2α) E[d²].

The factual optimum is 4v. At e=.10 this is .36. The correct full direction worsens factual MSE by .07 E[d²]. The separate arm condition can reject even the smallest available positive amplitude.

**Proposed option.** Add an opt-in `propensity_centered_midpoint` to V3.5 and thread it to `_fit_outer_fold_universe`. Immediately before the positive-alpha call to `_reconstruct_deployed_arms_fold`, define c=mean(delta_in) on the outer training complement. Apply the following map independently to the training, validation and query arrays.

    d_c = d − c
    Bα  = B₀ + (½ − q) α d_c
    τα  = τ₀ + α d_c

Use the matching triples (bc0_in, e_in, delta_in), (bc0_va, e_va, delta_va_s) and (bc0_q, e_q, delta_q_s). Leave stored inner predictions, calibration, the zero path, moment projection, gate thresholds and population targeting unchanged. Before projection the change to arm a is (a−q)αd_c. For continuous outcomes the moment projection adds the common shift α mean_train(q d_c). Precentering prevents a constant candidate offset from creating a varying prognostic correction. Treatment reversal flips d_c and ½−q together. Use the same fold reference for every query.

The table evaluates the actual reconstruction and selection helpers with oracle directions. Each exact distribution has 4,000 rows and equally common X=±1. Continuous Y=(A−e)X+ε with balanced ε=±.15. Binary risk is .5+.2(A−e)X. These examples have no binding box constraints. Both outcome types gave the same choices.

| Treatment probability | .05 | .10 | .20 | .35 | .50 | .90 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed midpoint, chosen α | 0 | .25 | .75 | 1 | 1 | .25 |
| Propensity-centered, chosen α | 1 | 1 | 1 | 1 | 1 | 1 |

The advantage can disappear with poor propensities, near-boundary risks, or a learned midpoint closer to the true average of arm means. For continuous outcomes with constant e and exact centering the factual and R criteria coincide under the proposed map. They provide little independent corroboration. Test false openings under misspecified prognosis and assignment. Do not weaken the gate simultaneously. Keep RMST separate until the pseudo-outcome and support paths are validated.

## 3. Detect sparse products before marginal screening

`_scan_2way_pairs` normally evaluates only 32 marginal winners. `_modality_balanced_screen_cols` disables auxiliary backfill with a single compact block. `text_embed_set` and `text_lexical` lie outside the usual compact matrix. Increasing the rank of one pooled kernel alone cannot ensure that a modifier reaches the R learner.

Use a separate candidate, with fold-local centering, bounded scaling, minimum nonzero support, and removal of near-duplicates. Preserve strong linear and centered-square terms. Score products of centered columns Z directly. For centered score vector g, write M=ZᵀZ/n, D=Zᵀdiag(g)Z, Q=Zᵀdiag(g²)Z and Z₂=Z⊙Z. The exact denominator squared for a centered, self-normalized product score is

    H = Z₂ᵀdiag(g²)Z₂ − 2 M⊙Q + M⊙M Σ g².

Rank by |D|/√H. A second option is √n times absolute sample correlation, replacing H by (Z₂ᵀZ₂−n M⊙M) mean(g²). Skip degeneracies, handle ties canonically and process upper-triangular blocks to avoid an n by p² array. Work is quadratic in p. On very wide inputs prioritize structured-by-text blocks and a bounded, training-selected dictionary. Record what was excluded. Use a threshold of order √(2 log number_of_pairs) as a screening heuristic and cap the retained count. Do not assign a calibrated test level to this threshold.

A public experiment used 128 draws per cell, 240 independent rows, 160 columns, randomized W=±.5 and R=WβZ₁Z₂+N(0,1). It uses the existing Rao score and pair helper for the prior screen. Direct screens keep at most the strongest pair above 4.348. Counts below are true-pair detections. The prior count permits any qualifying hit among its screened pairs.

| Independent features | β | Prior scan | Full self-normalized | Full correlation |
|---|---:|---:|---:|---:|
| Fair signs | .5 | 6 | 30 | 32 |
| Fair signs | 1 | 8 | 128 | 128 |
| Standard normal | .5 | 4 | 2 | 23 |
| Standard normal | 1 | 12 | 84 | 127 |

At β=0 the direct correlation screen admitted some pair on 20 sign and 15 normal draws. Self-normalization admitted 19 and 2 respectively. A Gaussian product has fourth moment 9. Under strong signal, self-normalization can suppress genuine products through this high fourth moment. Correlation can give extreme rows too much leverage. Require out-of-fold evaluation of the resulting learner.

### Integration boundaries

- For an R candidate use g proportional to w_prec W(R−Wψ) with ψ=Σw_prec WR/Σw_prec W². Refit on selected columns with a lightly penalized ridge on the design W times the features and an unpenalized W column, avoiding division by W. Center predictions by the training mean. Add a complete candidate key and fallback to `_fit_cate_experts_set` at the inner, refit and nested subfold calls. The existing simplex and outer gate should determine its contribution.
- For assignment screen on centered A. For pooled prognosis consider the union of assignment and within-arm centered Y directions. Fit a common prognostic basis plus a treatment main term and separately regularized treatment interactions. Integrate in `_fit_propensity_models_set` and `_fit_pooled_s_outcome_candidates`, including small-sample return keys. Avoid requiring either factor to predict treatment alone. For missing modalities retain presence and zero unavailable standardized products. Fit sentence axes on each complement if using them directly.
- Keep direct Riesz balancing features free of outcomes and supervised representations. Refit transforms, screens, scaling and any adaptive cutoffs inside the corresponding training complement, including each held-out inner subset. Do not slice a screen selected on a wider labeled sample. Preserve fixed-fold perturbation checks for held-out A and Y, treatment reversal, affine scaling, column permutations and singleton queries.

## 4. Support and implementation findings

Treatment trees use only the manual matrix. The single-token test skips after a previous violation, stops after the first accepted token and omits its query mask. The context and query lexical matrices share the context vocabulary. Propagate every accepted context rule to matching queries, independent of the study decision. For mixed rules consider label-free token incidence and absence, note availability, and manual or longitudinal measurements. Distinguish missing from measured zero. Count context mass by union over rows. Query batches must never determine the study decision.

One way to scan continuous thresholds without paying a separate penalty at each cut is to order members of a fixed context feature group by a second measurement. Under independent assignment and a declared lower probability δ for the missing arm, the probability of no such arm in the first m members is at most (1−δ)^m. These zero-count prefix events are nested. Test the longest pure prefix with this bound, including tied measurements together, and adjust over all groups, columns, directions and arms. The construction requires label-independent features and order or independent confirmation. With δ=.05 and family error .05, one fixed one-sided check needs 59 observations and 1,000 checks need 194 each. This tests a floor. Finite data cannot distinguish every small positive probability from zero. A marginal Fisher test measures allocation differences and can flag genuine confounding with adequate overlap.

For RMST, deaths before the horizon resolve the restricted outcome. Treating them as withdrawals falsely signals exhaustion. Examine censoring survival and remaining event survival within relevant arms and groups, record the earliest supported horizon and bound unresolved tails separately. The empirical fraction censored among people without observed deaths is generally different from one minus censoring survival. Keep broad bounded-outcome ranges separate from sampling intervals and from model-based subgroup sensitivity analyses.

**Reproducible query defect in prior code.** `project_midpoint_preserving_arms` short-circuits when both reference and evaluation spreads are negligible. With 20 reference pairs (.5,.5), target means (.5,.5), and evaluation pair (.4,.6), the contrast is zero alone and .2 alongside (.5,.5), in both bounded and continuous modes. A conservative fix makes the flat-reference decision solely from reference spread. The ordinary closed gate already uses the constant projection directly.

## 5. Decision criteria and reproduction

Compare fixed and centered reconstruction crossed with the direct product candidate on matched public development draws. Report context ATE error, interval coverage and width, centered conditional error, improvement over each method’s own constant, null openings, active candidate weights, and study and patient support misses and false alarms. Check paired noise additions and changes to clean-data performance separately. Retain cases with abstention in release counts. A component gain alone cannot justify default promotion.

Use the estimator source at `ab45964c` to reproduce this historical diagnostic. Copy this memo’s script into that clean export and run from its root. The projection repair intentionally changes the query results in later versions.

```bash
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/thisenv/bin/python docs/swarm/round7/theory_checks.py
```
