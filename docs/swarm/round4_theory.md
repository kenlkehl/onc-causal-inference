# Round 4 theory memo for bf06c950

Scope is a source review of the frozen pipeline and prior theory notes. The predictions below precede any new evaluation. All proposed ranks and penalties are engineering choices.

## 1. Why an apparently balanced null can have apparent heterogeneity

Assume independent patients, consistency, conditional exchangeability given baseline X, treatment overlap and, for RMST, independent censoring given X,A with positive follow-up to the required horizon wherever event survival is positive. Fix training-fold fits. Write p_a=P(A=a|X), I_a=1{A=a}, μ_a=E[Y|X,A=a], d_a=μ_a−μ̂_a, b_a=1−p_a α̂_a. For a fresh patient,

    E[Y(a)] − E[μ̂_a + I_a α̂_a (Y−μ̂_a)] = E[b_a d_a].

This identity is exact for fixed AIPW fits, including clipped weights. It describes the remainder mechanism for TMLE. Its direct application to data-adaptively targeted fits on those same held-out rows is only approximate. For RMST pseudo-outcomes, a nonzero conditional pseudo-outcome bias adds a further error term. By Cauchy–Schwarz the magnitude is at most ||b_a||₂ ||d_a||₂. Root-n inference ordinarily needs the product to be o(n⁻¹ᐟ²) plus regularity, variance and censoring conditions. Overlap violations, slow rates, shared omitted features and informative censoring can defeat this. A fold variance floor cannot detect shared drift.

With e=P(A=1|X), m=E[Y|X], W=A−ê, R=Y−m̂, the conditional unrestricted R-loss minimizer is

    τ_R = [ e(1−e)τ + (e−ê)(m−m̂) ] / [ e(1−e) + (e−ê)² ].

Under a null, a common omitted interaction can leave a spatially varying product of errors. Calibrating only α̂ does little to that mechanism. A perfect propensity removes this drift. If only m is correct, an imperfect propensity can still attenuate true heterogeneity. The formula is a population reference for unclipped R loss, with the pipeline's capped targets, shrinkage and model restrictions adding approximation error.

## 2. Priorities for a small intervention

1. **Center both factors before tensor truncation.** In round3_components.py, build_mkl_tensor_feature_dicts, K_struct × K_text_centered is a Schur product. Writing the structured feature as mean + deviation reveals a mean ⊗ centered-text component that duplicates text even after centering the final product. Use double_center_masked_kernel on each structured nonlinear Gram and its evaluation rows with the corresponding all/novel note masks before the Schur product. Retain final centering and additive blocks. Cost is quadratic centering with no new eigenproblem. PSD follows from the tensor feature map. Dependent modalities need not yield orthogonality to all additive functions. This helps only if a retained direction captures the omitted interaction. If additive text was using that duplicate capacity or the centered product is nearly diagonal, the change may hurt.
2. **Let treatment interact with the actual multimodal axes.** The pooled MKL outcome candidate in unified_v3.py uses the same twelve screened raw interaction columns as other pooled models. In a continuous additive fit, the MKL main effect cancels in the arm contrast. Within the MKL version of _with_s add a separate ridge block, s × Z, with s=2A−1 and Z a small fixed number of leading columns per text and tensor block. Use the same fitted map with s=±1 in each arm. The new block flips as a whole under treatment swap. The existing t_plug_stack then has access to this contrast without extra decompositions. An alternative is a dedicated fold-specific R-ridge fit on these axes, keeping the existing gate. Neither approach creates information absent from baseline features.
3. **Optional targeted balance.** If residual balance still implicates interactions, try a separately selectable Tan candidate with a low-rank rowwise product of available structured and sentence factors, centered on training rows with notes and zero elsewhere. Normalize training block scale, keep the anchor, inner selection, ESS and clipping guards. Avoid marginal A-only screening of both factors for zero-marginal products. The existing Zl_t has this limitation. With ridge, clipping, solver bounds and nonlinear continuation, exact balance is not guaranteed. Do not optimize observed ATE toward zero.

For every new fit, learn scales, masks, basis, screening, regularization and model selection inside the current training complement, including each inner complement. Keep query predictions row independent. Test fixed-fold perturbations of held-out A and Y, treatment reversal, affine outcome transforms, missing text and duplicate query batches. Preserve existing paths when the new modality is absent.

## 3. A signed diagnostic for aligned residuals

For each outer holdout of size m≥2, retain a modest vector z of training-standardized baseline axes, including interaction directions. Let G_a be a training estimate of E[I_a z zᵀ] plus a fixed positive ridge, and define on validation rows using pre-target OOF fits

    B_i=(1−I_ai α̂_ai) z_i,  D_i=I_ai(Y_i−μ̂_ai) z_i
    U_a=[(Σ B_i)ᵀ G_a⁻¹ (Σ D_i) − Σ B_iᵀ G_a⁻¹ D_i] / [m(m−1)].

Solve by Cholesky. No pair matrix is required. With iid held-out rows independent of training, the conditional expectation is E[b_a z]ᵀ G_a⁻¹ E[p_a z d_a]. In the population unregularized case, this is E[b_a times the arm-weighted linear projection of d_a onto z]. It recovers the signed correction in section 1 if d_a lies in that span and the Gram is invertible. Off-diagonal pairing removes same-row noise. Aggregate U_1−U_0 by fold size in the original outcome units. The sign is truth minus fitted AIPW. Report fold values, conditioning, and optionally the aggregate in units of the reported SE.

This is a descriptive sensitivity diagnostic. Treatment-stratified folds, overlapping training cohorts, ridge, finite training Grams and residual directions outside the span preclude an exact bias or confidence claim. A near-zero value cannot certify exchangeability. Do not subtract it by default, widen intervals by its absolute value, or gate treatment effects with it.

## 4. Support and a falsifiable evaluation

Separate lack of observed overlap from proof of structural zeros. An optional conservative test uses a fixed small family of X-only cells, including both tails of selected label-free interaction axes. Conditional on all X and independent assignments with p_a≥δ, observing at most k arm-a rows in a cell of size m has probability bounded by the Binomial(m,δ) lower tail. Adjust over every cell and both arms. This tests the declared floor, never exact zero. It requires label-independent construction or independent validation. Pooling adaptive overlapping OOF proposals does not meet that condition. For RMST, distinguish early deaths from exhausted follow-up. Report material unsupported mass and a shorter supported horizon or bounded-outcome range separately. A good propensity fit cannot recover missing event follow-up.

Predictions to check against the frozen baseline with matched draws and law-level summaries follow.

- Under shared, observable product confounding, centering should reduce overlap between truncated text and interaction subspaces and reduce median absolute ATE error. Compare held-out treatment log loss, arm residual loss, signed alignment, coverage and interval width. A subspace change without better residuals or ATE error is evidence against the proposed mechanism.
- For adequately powered multimodal modifiers the treatment-product block should improve held-out R loss and centered CATE error, with no systematic increase in null openings. Report both deployed and pre-gate dispersion. A gain driven solely by extra openings on nulls fails this prediction.
- With no text, the guarded representation changes should give exact parity. With only additive signal, sparse notes, noise, rare arms or poor support, no gain is predicted. Monitor worst-law losses, effective sample sizes, false abstentions, interval width and coverage conditional on reporting alongside the reporting rate.

The efficient influence function provides a local asymptotic precision reference when identification and nuisance conditions hold. No uniform finite-sample optimality follows for the representation, gate, or sensitivity diagnostic.
