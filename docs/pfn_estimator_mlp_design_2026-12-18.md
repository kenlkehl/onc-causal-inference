# How much can a per-study neural R-learner recover?

December 18, 2026 · Exploratory checks specified after the initial PFN controls and before scoring either new neural comparison

A multilayer perceptron (MLP) can represent interactions. Two separate difficulties are learning which interaction matters from a finite study and estimating the outcome and treatment regressions used to remove confounding. This study separates the two. All fitted networks start from new weights and use one study at a time.

## The user's proposed estimator

Use the same 1,452 cases and numerical units as in the [standalone comparison](pfn_estimator_classical_design_2026-12-18.md). For each of three stratified outer folds predict both $e(X)=E[A\mid X]$ and $m(X)=E[Y\mid X]$ with a shared network on the training portion. The outcome model takes only pretreatment features. For survival use the same fold-specific arm Kaplan–Meier working outcome as in the classical competitors. This is a test of one implementation of the imputation assumption.

Use standardized features with missing indicators and clipping, two hidden layers of widths 64 and 32, SiLU activations, 20% dropout, AdamW with learning rate 0.003 and weight decay 0.01, batches of up to 256, and at most 48 epochs. Optimize cross-entropy for treatment and for binary outcomes, scaled squared error for the other outcomes. Select checkpoints separately for treatment and outcome by Brier score or squared error on a validation subset of the training portion. Include the intercept-only prediction. Clip propensity predictions to [0.05, 0.95]. Average the three query nuisance predictions.

On the out-of-fold residuals $r=A-\hat e(X)$ and $s=Y-\hat m(X)$ fit an independent MLP using squared loss $(s-rg(X))^2$. Fit a free intercept and initialize the remaining prediction to zero. Use three validation folds, choose a checkpoint by residual loss within each split and average the resulting three query predictions. Include an intercept-only candidate. Refit the common intercept on all the context residuals after fixing the heterogeneous part. Also report the constant $\sum rs/\sum r^2$ alone. The validation splits tune a prediction rule using only the context. Shared fitted nuisances make their errors dependent. They do not provide an independent test of performance. Only the separately generated queries serve that purpose.

Use the same arm reconstruction and clipping as for the other residual regressions. Separately assess whether clipping induces errors. Compare prediction of individual effects, the mean effect, within-study heterogeneity and arm means. Examine the confounded null, pure modifier and main-effect cases, as well as the less structured studies. This configuration represents one plausible workflow. Its results cannot establish a limit for all neural estimators or all hyperparameters.

## A case with exact nuisance regressions

In a distinct experiment draw independent fair signs $X$ and a uniform pair $J$ with product $Q_J$. Assign treatment $A$ with probability 0.5. Sample a binary outcome with conditional mean

$$P(Y=1\mid X,A) = 0.5 + (A-0.5)d Q_J.$$

Here $e=m=0.5$ is known for every hypothesis. Therefore $Z=(2A-1)(2Y-1)$ has mean $dQ_J$ given $X$ and the R-loss is exactly $(Z-g(X))^2/4$. Neither nuisance function gives away the product. The control risk is unknown. The [different example with control risk fixed at 0.5](pfn_soft_pair_design_2026-12-18.md) contains more information about $d$.

Use 96 independent blocks. For each, compare $P=32,500$ at $n=2,048$ and $5,000$, plus $P=500$ at $n=20,000$. Vary $|d|$ over 0, 0.036, 0.08 and 0.12. Use the same sign, uniforms, signal columns and query patients as variables and patients are added. Simulate $Z$ directly from the above law. The prediction target is the conditional effect for 1,024 independent query patients. Use the same MLP architecture and stopping protocol as the second stage above, with the true zero intercept supplied to all estimators in this experiment.

- Fit on the full set of ordinary inputs.
- Fit after appending the true product, keeping every distractor. This supplies extra information.
- Fit on just the two active columns, without the product. This also supplies extra information.
- Compute the exact posterior mean using all pairs and the correct prior, and the posterior mean given the pair identity. Put probability one half on the null, divide the rest equally among the three nonzero amplitudes and draw the sign uniformly. Use the true prior probabilities to combine risks. The exact posterior optimizes this combined risk. It need not be best in any one strength category.

Report errors and fractions of effect variance recovered relative to zero. Compare widths and sample sizes within block. For the predictions linear in orthonormal products, integrate squared error exactly over new covariates. For the MLP use the independent queries. Hold architecture and settings fixed across scenarios. Repeat runs on shared data do not constitute independent evidence. No clinical claims or production changes follow from this experiment.

## Comparing frozen PFNs with the information bound

This follow-up was added after the two MLP experiments started and before looking at their model errors or scoring any PFN on the symmetric studies. The [prediction bounds](pfn_r_learner_theory_2026-12-18.md) motivated the selection of study sizes. Use the first 32 blocks, both widths and the two sizes within the adaptation range (2,048 and 5,000). This is 512 studies per fitted network. Test the same three PFN configurations as in the [standalone comparison](pfn_estimator_classical_design_2026-12-18.md) on all three training sequences. Evaluate all 1,024 query patients. Report treatment-effect, centered and mean errors, and variance explained versus zero with paired uncertainty over blocks.

To turn the simulated $Z$ into ordinary factual records, draw fair independent $A$ with a fresh random stream, reuse it across all conditions in a block and set $Y=(1+(2A-1)Z)/2$. Recode the covariate signs to 0/1. Verify the reconstructed responses, shuffled signal indices, counterpart simulations and the exact posterior error for each study. The PFN receives an ordinary treatment, outcome and covariate table. The oracle R-learner is told that $e=m=0.5$ and that the population treatment effect is zero. The full posterior is also told the possible mechanisms and their frequencies. Report these information advantages explicitly. A method can exceed the average-law bound in some finite samples. It cannot do so in expectation with that same information.

## How much variation is lost because patient features are missing?

For sign-reversing studies on the earlier 24 fresh incomplete-record populations and the 24 nested randomized populations, evaluate a privileged estimator which knows the mechanism, parameters, all prognostic features and every variable except unrecorded values of the main balanced binary group and its binary interaction partner. Use the known query margins to integrate those two variables exactly. Decompose the expected within-study squared error conditional on the remaining information. The result is a lower bound on unavoidable error for predictors with still less information, in expectation over the unknown entries. Report this separately from study-level sampling uncertainty and from model performance on the realized queries. This calculation does not fit a model or make the missing variables available to any of the competitors.

## Can a prior over clinical variables narrow the search?

A separate sensitivity analysis tests a possible use of external knowledge. This is an artificial cue whose reliability is specified by construction. It is independent of all realized treatment and outcome draws given the active pair. Actual study hints may have different properties. This calculation does not use the PFN's role head.

Use the symmetric prior above at 500 columns and 2,048 or 5,000 patients. Use 512 new independent blocks starting at 10000. In each consider a proposed list of 20 variables, giving 190 in-list pairs. The probability $r$ that both required variables are included is either the chance rate $190/124750$, 0.2, 0.8 or 1. Given inclusion, choose uniformly among such lists. Given a miss, choose uniformly among lists without that pair. Under the sharp null the list carries no outcome information. The true pair is a nuisance index drawn under the same rule even in this case.

Compare the correct posterior that ignores the list, a posterior limited to its 190 pairs, a posterior that assumes $r=0.8$ regardless of actual quality and a calibrated prior with mass $r/190$ per pair in the list and $(1-r)/(124750-190)$ outside. Keep the prior probability of a nonzero effect at one half. Integrate over inclusion and exclusion separately in each block, using the actual probability for the final risk. Report expected error on the specified mixture and each effect magnitude, and pairwise uncertainty resampling whole blocks. Reliability would need estimation on external data in practice. Using outcome-derived evidence as both an independent prior and a likelihood is invalid.

## Optimization sensitivity for the per-study MLP

The original two-stage MLP scored poorly even on a binary main-effect control. Keep the original estimator and all its results. Test whether learning dynamics explain part of the failure using new populations only. This follow-up was specified after the first 12 clean MLP controls. It does not change any of the original comparisons.

Use the [binary controls](../scripts/evaluate_pfn_v5_pilot.py) with 2,048 patients, 500 columns and 128 balanced queries. Test a randomized main modifier, randomized product modifier and observational zero effect confounded by a single predictor. Add the [observational zero effect confounded by a product](../scripts/pfn_estimator/panels.py). These studies test adjustment and personalization separately. Use eight development seeds 28666510–28666517 and 32 independent replication seeds 28666710–28666741. Within seed the two generators share the patient table and some random draws. Use the whole seed as the resampling unit.

Compare two fitting rules in addition to the original AdamW MLP. Keep all input columns and use the same hidden layers, batch size, validation strategy, folds, losses and training budget as above. The first uses momentum SGD. The second also adds a trainable scale for each input, initialized to 0.02, and a linear residual path from the scaled input to the output, initialized at zero. All input scales are free to change. This is motivated by the effect of small initialization in [factorized models](https://proceedings.mlr.press/v125/woodworth20a.html). No sparsity theorem for this stochastic nonlinear fit is assumed. Both use momentum 0.9, weight decay 0.0001 and norm clipping at 1.

Choose one learning rate per additional rule from 0.03, 0.10 and 0.25 by mean squared treatment-effect error over all four laws and eight development seeds. This deliberately gives the new rules the benefit of supervised tuning on the same mechanism family. Freeze the rates before fitting the independent replication populations. Compare prediction error, mean bias, agreement with known assignment probabilities and the amount of true effect variation recovered. No mechanism labels or oracle information enter the per-study training or stopping decisions.

## Transfer of the learned input scaling rule

This optional comparison was added after the dense MLP's full results and the eight optimizer development populations were visible. No replication result was used to choose a rate. Apply the input-scaled SGD architecture with the single selected learning rate of 0.03, including on the other two outcomes. Use all 1,452 original studies unchanged. Repeat the dense per-study learner's preprocessing, folds, validation schedule, outcome-specific losses and RMST working time. Retain a constant-effect reference based on the same fitted treatment and outcome networks. Also apply just the input-scaled effect stage with known nuisances to the 32 symmetric blocks scored by the PFN, retaining the same known-zero convention. These exploratory comparisons assess transfer from four clean binary mechanisms. They do not establish generality outside the synthetic study families.

## Is hidden-layer dropout responsible for missing a pair?

The pilot uses dropout only after the SiLU activations in the hidden layers. For validation, held-out nuisance estimates and query predictions the entire model is in evaluation mode. The comparison below was added after seeing the 32 replication populations' first results.

Repeat all three per-study training rules on the same 32 binary replication populations and all four laws. Hold rates, training budgets, stopping schedule, splits, initialization and batch order fixed. Pass each hidden activation through unchanged during fitting. Draw and discard each original mask to keep the PyTorch minibatch permutation stream identical. Include an assertion that every evaluation forward pass sees an identity dropout map. Summarize paired RMSE changes with 5,000 resamples of the 32 population seeds. This tests removing dropout at the selected rates. Other widths, depths and re-tuning are separate questions.

## Did validation reject a useful later prediction?

In the completed symmetric experiment the plain MLP frequently selected epoch zero at 20,000 context patients. To investigate, replay the same 96 blocks with 500 variables and the strongest ±12-point effect, with true nuisance functions. Compare all inputs, the appended true product and only the two active inputs. Inspect the original checkpoints up to epoch 48 in all three folds, and require exact agreement within floating-point tolerance with the previous stopped errors and epoch summaries. Record training and validation loss on the observed response, the three-fold ensemble's conditional-effect error on independent queries, its projection onto the true signal, and its total prediction variation. This is a post hoc diagnostic. It cannot be used to select a predictor for those queries. It tests the original checkpoint schedule and a common fixed epoch across folds. Other optimization settings could give different results.
