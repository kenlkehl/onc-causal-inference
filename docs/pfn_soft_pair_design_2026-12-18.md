# Testing soft evidence weighting against selecting a pair

Exploratory theoretical comparison, December 18, 2026. These experiments use new independent binary designs. They do not update the PFN. They test what information can be recovered under stated statistical models. The practical nuisance screen is evaluated separately on the frozen PFN weights.

## Known randomized outcome model

Each variable is an independent fair sign. There are 500 columns and 124,750 equally likely pairs. Allocate half the patients to each treatment. The control risk is 0.5. Treated risk is $0.5 + d X_jX_k$. Half the prior has exactly zero effect. Otherwise the sign is random and the magnitude is uniform over 0.036, 0.06, 0.08 and 0.12. Treatment assignments are independent of outcomes. Only the treated outcomes carry information about $d$ or the pair.

Generate 1,000 independent blocks. Within each block use the same pair, sign, covariates and outcome uniforms across the five magnitudes and the three nested cohort sizes of 1,280, 2,048 and 5,000. Randomize the pair independently in each block. Compute integrated squared error analytically on a new population of independent fair signs. Report prior-weighted error, results by strength, null behavior, and paired uncertainty across blocks.

Compare a zero effect, restricting candidates to products of the 20 most marginally associated variables, a conservative best-pair score test with least-squares refitting, choosing the most probable pair or the null, evidence-weighted averaging without the null, full Bayesian averaging with the null, and retaining one, eight or 32 terms of the posterior mean. For the last approach the global normalizer is preserved. Check renormalization over a restricted shortlist separately. The true law is supplied as a prior, never the realized pair, sign or strength.

## Joint observational model

Use a separate binary study with the same 500 features and 2,048 context patients. Explicitly model whether the pair predicts treatment, outcomes, both, or neither. Treatment can have a common effect, a product interaction or no effect. Use exact integrated Bernoulli likelihoods for cells with independent beta priors. Compare a global posterior over pairs and the no-pair case to a hard choice, soft truncation, dropping assignment evidence, a marginal screen, and the crude estimate. Include correct specifications and deliberate violations with two different important pairs. Assess mean bias, false heterogeneity and patient-level error on the clean target population. These are diagnostic stress tests, not a calibration claim for this prior.

## Follow-up on multiple roles

The first 300 observational simulation blocks exposed a failure of the one-pair assumption when treatment choice and treatment response depended on different pairs. The follow-up uses new blocks 300–599 with the same earlier 11 mechanisms plus two stress cases. In both additions two disjoint products predict treatment and prognosis. In one the true effect is a constant eight percentage points, and in the other it switches between ±12 points with the first product.

Assign equal prior probabilities to three statistical models. The first shares one candidate identity between assignment and outcome. The second gives the two tasks independent candidate identities. The third allows two disjoint pairs to jointly predict treatment and prognosis. This last model uses four separate assignment cells and either four prognostic cells common across treatments or eight separate outcome cells. Those two response patterns get equal prior mass. All Bernoulli probabilities have independent Beta(2,2) priors in their groups. Keep the earlier model's optional links and outcome partitions for the first two models.

Evaluate the first two models exactly over all pairs. For the third, use the union of the strongest eight pairs under each of the assignment, outcome and shared scores, and retain the original prior mass per two-pair structure. Check sensitivity to 32 per list. The omitted structures' likelihood contributions are left out of this approximation, which can bias model probabilities. The two larger lists remain approximations. Include the separate one-pair predictors as controls and report both null behavior and error on actual effects.
