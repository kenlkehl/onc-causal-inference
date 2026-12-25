# Can encounter × text balance repair null coverage?

**Worth a separate test.** Directly balancing a timing × text interaction can reduce bias when it predicts both assignment and residual prognosis. It can cost precision when it predicts only assignment. The [four-mode comparison](protocol.md) keeps the weight learner fixed and cannot isolate Gemini's proposed calibration change.

## Which learner sees the interaction?

In full V3.5 at `8c421fb6`, [the outer fit](../../../oci/swarm_pipeline/unified_v3.py#L11217) distinguishes the propensity supplied as an anchor from the direct arm-weight correction.

- **Propensity and outcomes.** [`build_mkl_tensor_feature_dicts`](../../../oci/swarm_pipeline/round3_components.py#L922) multiplies nonlinear kernels for manual, longitudinal and encounter blocks separately by centered sentence-set kernels when available. The spectral features can enter [`e_mkl_tensor`](../../../oci/swarm_pipeline/unified_v3.py#L9114) and the [binary or continuous pooled `m_mkl_tensor_pool`](../../../oci/swarm_pipeline/unified_v3.py#L9682). Either candidate can get zero weight. This pooled candidate is absent from RMST outcome fitting.
- **Direct weights.** [`fit_calibrated_riesz_sl_arm`](../../../oci/swarm_pipeline/round3_components.py#L1253) mixes inverse anchor, temperature, linear and kernel candidates, reverting to the clipped inverse anchor for small training sets. Linear and kernel corrections start from up to 24 varying compact columns ranked by marginal association of the column or its centered square with assignment. These can include encounters and compact text summaries. A joint radial kernel on those columns can capture interactions. Up to 16 all-sentence axes enter additively on the log-odds scale **after** this map. No explicit encounter × sentence-set product enters here. The nonlinear link and the anchor can still induce interactions in weights. The anchor can inherit outcome-informed propensity screening. Inner weights clipped to [1, 10] also enter [final non-RMST outcome stacking](../../../oci/swarm_pipeline/unified_v3.py#L11812).
- **What survives.** Encounter maps are refit for the calibration splits. [Prediction features](representation.md) replace undefined measurements by training means. The separate wide experiment restores all manual columns for direct calibration, still with [outer-fold imputation](../../../oci/swarm_pipeline/featurizer_v2.py#L2508). The 24-column screen can discard missingness flags or either operand of a product. Re-standardization largely cancels scalar variance caps. Neither an imputed value nor a zero sentence feature establishes an observed negative finding.

## What to measure

For complete continuous outcomes write $P_n$ for the context average, $H_a=1\{A=a\}\hat\alpha_a$ for the **actual clipped out-of-fold** weight including the arm indicator, $m_a=P_n H_a$ and $\Delta_a(f)=P_n[(H_a/m_a-1)f]$. For initial regression $q_a$ and $\mu_a(W)=E[Y^a\mid W]$ given baseline history $W$, [the continuous update](../../../oci/swarm_pipeline/unified_v3.py#L7755) gives exactly

$$
\hat\psi_a-P_n\mu_a
=\Delta_a(\mu_a-q_a)+P_n[(H_a/m_a)(Y-\mu_a)].
$$

Subtract arm 0 from arm 1 and add $(P_n-P)(\mu_1-\mu_0)$ for population error. If $\mu_a-q_a=\beta_a^\top z+r_a$, Cauchy–Schwarz gives

$$
|\Delta_a(\mu_a-q_a)|\le
|\beta_a^\top\Delta_a(z)|+
\sqrt{n/\mathrm{ESS}_a-1}\,\|r_a\|_{P_n,2},
\qquad \mathrm{ESS}_a=\frac{(\sum_i H_{ai})^2}{\sum_i H_{ai}^2}.
$$

At an interior [linear calibration optimum](../../../oci/swarm_pipeline/round3_components.py#L1070) in the exponential region the slope equation is $P_{\mathrm{train}}[(H_a^\circ-1)z]=\lambda b$, with correction slopes $b$, penalty $\lambda$ and training weight $H_a^\circ=1\{A=a\}(1+\exp(-\eta))$ at fitted logit $\eta$, before clipping or mixing. Regularization, stacking and transfer to held-out rows leave room for imbalance. If population error tends to a nonzero constant while interval width tends to zero, coverage vanishes.

`riesz_balance_residual_arm*` measures only $m_a-1$. Rescaling an arm's weights leaves this continuous point estimate unchanged, while the reported influence values use unnormalized weights. The [general balance diagnostics](../../../oci/swarm_pipeline/unified_v3.py#L15423) compare arms using inverse propensities. For a direct check use `_oof_audit_arrays` on released fits, verify arm mass and ESS, and compare each arm to context on prespecified, consistently defined timing, availability and product features. Anonymous encounter slots can represent different terms across folds.

## One invented null

Let $X,T$ be independent fair signs. Every patient has the same seven visit dates and setting counts. Only days since the latest C visit vary in the fitted map, 20 versus 5, encoding $X$. Two artificial sentence vectors encode $T$. Set $S=XT$, $P(A=1\mid X,T)=1/2+S/4$, $Y^0=Y^1=S$ and $q_0=q_1=0$. The marginal scores of both signs vanish, yet $E[S\mid A=1]-E[S\mid A=0]=1$.

[The probe](balance_probe.py) repeats the exact 16-row table 15 times, crossing five outer fold labels with three inner labels (240 rows). Every design supplies the sentence set. Compact text adds a copy of $T$. Noise adds 32 independent normal columns, at least 24 of which outrank both signs in every training split. Tensor appends the existing `mkl_encounter_x_tall` block to the direct design **before** screening in this probe only. Anchors are 0.5 except in the last row, which calibrates from the exact propensity.

| Direct design | Max absolute mass error | Max absolute $\Delta_a$ on $X,T$ | Null estimate | Noise SD |
|---|---:|---:|---:|---:|
| Bag + compact text | 0.00000 | 0.00000 | 1.00000 | 0.12910 |
| Age + sentence set only | 0.00000 | 0.00000 | 1.00000 | 0.12910 |
| Age + sentence set + tensor | 0.00014 | 0.00000 | 0.09761 | 0.14557 |
| Age + compact text | 0.00052 | 0.00000 | 0.22724 | 0.14137 |
| Age + compact text + noise | 0.02394 | 0.00683 | 1.00377 | 0.12937 |
| Same noisy design + tensor | 0.09182 | 0.02884 | 0.64889 | 0.13433 |
| Same noisy design + exact anchor | 0.02287 | 0.00573 | −0.01448 | 0.14987 |

Noise SD is the exact conditional standard deviation $\sqrt{1/\mathrm{ESS}_0+1/\mathrm{ESS}_1}$ if we instead set both outcomes equal to independent unit-variance noise across patients and keep these weights and regressions fixed. Better balance of the assignment predictor then costs precision. In the noisy example the tensor reduces the null error even as both reported discrepancies grow.

**Two limits with zero initial regressions.** If half the feeds disappear independently, exact inverse probabilities given observed history leave a gap of 1 in the missing half and 0 elsewhere, hence 0.5 overall. This example deliberately violates observed-history exchangeability in the missing half. Treatment still depends on the unobserved product. The gap comes from the weighted outcome residual, and balancing observable recording indicators cannot remove it. The identifiable challenge requires a different assumption. Separately, retain all feeds and change assignment probabilities to 0.99 and 0.01. Exact balance of $S$ requires a 99-fold within-arm weight ratio. Direct weights in [1, 50] imply a population gap of at least $2(99-50)/(99+50)=98/149$.

This component check uses fixed anchors, one noise realization and no encoder or outcome fit. It estimates no coverage rate. Assess interval misses and widths directly, subject to [identification and follow-up assumptions](theory.md).

```bash
export PYTHONPATH=. CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
python -B docs/swarm/round8/balance_probe.py
```

## Additional descriptive analysis of the locked predictions

This section was specified after the invented examples, before the generator was opened. It adds no comparison arm or gate. [The calculator](weight_diagnostics.py) reads verified prediction archives only after the official scores have been committed. Its quantities are secondary diagnostics. The oracle arm means used here must never reach a learner.

For each identifiable point estimate compare each assigned arm's weighted mean to the full context, including evaluation of omitted inputs for the off comparator. Consider three weight vectors.

- Uniform within the arm
- Inverse of the out-of-fold predicted probability of the observed arm, capped as for the direct weights
- The recorded out-of-fold targeting weights, clipped as in the actual target update. Reconcile both arm mass and ESS with the estimator. Check the inverse-probability fallback if they disagree. Flag unreconciled cases as missing.

For each map define the distance as the Euclidean norm of the discrepancy of weighted and context-average features, divided by the root mean squared Euclidean distance from the context mean. In kernel form, with normalized arm weights minus uniform full-context weights $d$ and centered Gram matrix $K$, this is $\sqrt{d^\top Kd/(\mathrm{tr}(K)/n)}$. Omit maps with average variance at most $10^{-12}$. Constant maps carry no balance information. Center common terms before forming inner products to avoid cancellation. Also omit a product if centering retains at most one hundred-thousandth of its raw second moment. The latter guard prevents scaling up roundoff in nearly constant product matrices.

1. Capture measures distinguish unavailable and empty feeds. Add log one plus visit count, log one plus age of the most recent visit, missing setting fraction, and missing and empty fractions for each coding system. Visit-dependent values default to zero without visits. Standardize nonconstant columns in context.
2. For each setting, diagnosis and procedure, keep separate namespaces and use $1/(1+t/30)$ for its most recent observation $t$ days before baseline. Divide by the square root of the number of distinct terms for the patient. This checks recency-weighted content and loses much of the original chronology.
3. Use unit-length word-presence vectors from all notes, case folded with Unicode word tokens. Empty vocabularies yield zero vectors, as do absent visit terms. These are observable proxies. They measure neither semantic similarity nor clinical status directly.
4. Form the two products of the centered word map with centered capture and centered recent content respectively. Multiply the two Gram matrices entry by entry and center the result.

Report mean distances across arms and draws, distinguishing controls, structural cases, withdrawals and advisories. A smaller distance or higher ESS cannot demonstrate adequate confounding adjustment. Rare words and sparsity can make the distance sensitive to sampling variability. The diagnostics use a common observed vocabulary across context patients and no query patients. The vocabularies used to learn the estimator remain split-specific.

Also compute the signed difference of the two $\Delta_a(\mu_a-q_a)$ terms in outcome-scale units. For continuous outcomes check the exact identity above, including the context versus population difference. For binary outcomes retain the difference between the actual nonlinear update and this normalized linear projection as a separate remainder. For survival do not substitute observed event or censoring times for adjusted outcomes. Report only the pre-targeting diagnostic and the actual error there. An association with interval misses does not assign causality to a particular feature or weight learner.

[Checks](check_weights.py) use an exactly balanced factorial table with an imbalanced product, an unsupported weight record and an invented continuous example from the public worker checks. An ideal inverse-probability correction removes the product discrepancy on the table. Run the following in the estimator snapshot.

```bash
python -I -B docs/swarm/round8/check_weights.py --fit
```
