# Does the way a history is encoded change the treatment comparison?

December 18, 2026 · Experimental plan fixed before simulation

## Question

If a patient’s underlying clinical state is recoverable from a 32-dimensional representation, can a model use it when the information is dispersed across coordinates? This experiment isolates how the downstream estimator uses its inputs. It says nothing directly about how reliably clinical histories encode that state in practice.

## Patients and outcomes

Generate 24 independent populations. Each has one user-specified binary feature W and a 32-dimensional synthetic representation. It contains two independent, equally likely signs C and D. Other dimensions are noise. Draw the two signs and 29 independent standard Gaussian variables, scale the latter to a sphere of radius √29, and apply a fixed isometry into the 31-dimensional subspace perpendicular to the vector of ones. Multiply by √(32/31). This gives each patient a 32-dimensional, zero-mean, unit-variance vector, similar to a layer-normalized output before affine scaling.

- In the aligned representation, one coordinate determines C and the sign of another determines D. Use the first two contrasts from the reversed Helmert matrix.
- In the distributed representation, both C and D are spread over all 32 coordinates through an orthogonal change of basis using a normalized Hadamard matrix without the constant row. The inverse recovers every original value. Check the shared subject Gram matrix on a subset and recovery of the latent signs. No treatment or outcome is used to choose either basis.

Compare context sizes 1,280, 5,000 and 20,000 on the same 128 query patients. Use one random number per patient for treatment and another for binary response. Keep them fixed across all conditions. Use seven studies per size.

1. Randomized null with treatment probability and response risk both 0.5.
2. Randomized heterogeneity with response risk 0.5 + (treatment − 0.5) × 0.12 × H, for each of H = C, W × C and C × D. Orient signs in alternating directions across seeds.
3. Confounding without benefit. Use treatment probability 0.5 + 0.30 × H and identical response risks in both arms of 0.5 + 0.135 × H, for the same three choices of H. The expected unadjusted difference is 16.2 percentage points.

## Comparisons

Use the same observed inputs for every method. Only the simulation and scoring functions have access to the latent variables, regime, true propensity, risks or effects.

- Fit the original [standalone explicit learner](pfn_estimator_classical_design_2026-12-18.md). It can screen pairs before adjustment and uses the soft effect weights.
- Compare a simple estimator treating the 32 learned dimensions as a group. Candidate regressions for a scalar response are the intercept alone, W, all 32 columns together, their products with W, and a quadratic model. The quadratic uses the squares of projections onto the two leading eigenvectors in absolute eigenvalue of a residual-weighted second moment. Regress with an intercept and a common ridge penalty of one on slopes. Choose a candidate by aggregate three-fold held-out squared loss. Fit propensity and marginal outcome on the training portion of each of three outer folds and predict the excluded patients, then estimate benefit by the same procedure on the residuals with R-loss. Average query nuisance predictions across folds. Clip propensity and reconstruct arm predictions as for the explicit learner. Also apply this effect stage to the original learner’s residuals, and retain the joint estimator’s common-effect estimate. Using whole blocks should be invariant to rotations, subject to numerical error and non-unique eigenspaces.
- Run the actual multimodal head’s hybrid conditioning and prediction code on the synthetic representations at 1,280 and 5,000 context patients. Use the unmodified v5 baseline adaptations for all three training sequences. Use one explicit column and all 32 learned columns, with the preset’s screening policy. Bypass chart encoding. These are tabular checkpoints evaluated at the input to a proposed multimodal head. No multimodal training is implied.

All choices are diagnostic. The statistical comparator is tailored to the families under investigation. The group regressions assume that a useful direction may be distributed across coordinates and that some pair effects have low rank. They are not intended as a general model of arbitrary interactions.

## Analysis

Compare treatment-effect RMSE, bias, within-study RMSE and recovery of variation relative to a common effect. For nulls report absolute errors. Pair by population, size, regime and held-out patient sample. Retain the squared difference in predictions between encodings where available. Resample the 24 populations with replacement 5,000 times, averaging over trained networks before resampling. Report within-method changes under rotation. Conditioning on fitted networks understates uncertainty about training from scratch.
