# Technical results for the explicit estimator and neural comparisons

[Read the plain-language summary](pfn_estimator_standalone_2026-12-18.md)

December 18–19, 2026 · [MLP protocol](pfn_estimator_mlp_design_2026-12-18.md) · [Statistical comparator protocol](pfn_estimator_classical_design_2026-12-18.md)

**The modified PFN’s initial advantage on a genuine hidden interaction could be reproduced by changing a statistical assumption in a standalone estimator.** Which assumption helped depended on how the two arm risks were related. A different experiment with perfect nuisance functions showed why high-dimensional MLP fitting can fail even when the data are informative.

These are controlled synthetic studies. In each, the target for a query patient is the difference between conditional mean outcomes under two treatments. We know that target because we know the simulation. No patient’s two potential outcomes are both observed.

## Why did the explicit estimator initially lose?

Consider two equally common groups defined by whether two binary measurements agree. Code agreement as $Q=+1$ and disagreement as $Q=-1$. Each measurement alone is uninformative about $Q$. In the initial example only the treated risk contained the product. The treatment effect was $dQ$ with $|d|=0.12$.

| Group | Control risk | Treated risk | Difference |
|---|---:|---:|---:|
| Agree | $b$ | $b+0.12$ | +12 points |
| Disagree | $b$ | $b-0.12$ | −12 points |

Here $b$ depends on a third variable. We show one sign. The simulations alternate the sign across seeds. Each cohort has 2,048 context patients and 500 binary predictors, hence 124,750 unordered pairs.

The original explicit estimator used cross-fitted elastic nets for the expected outcome and propensity, including candidate products discovered in the training folds. It formed out-of-fold residuals. For benefit it evaluated all products, individual predictors and the possibility of one common effect. It weighted predictions according to the evidence for each. A product could have the highest score among pairs and still receive very little weight.

In the 12 original randomized studies the explicit method gave the correct pair the highest pair score 10 times. Its average weight was only 47%. Five times the recovered amplitude was below 2 points when the truth was 12. This was almost entirely an amplitude problem. The RMSE of the study mean was 2.21 points, the within-study RMSE was 8.15 and the RMS variation in directions unrelated to the true product was only 0.25. For the combined PFN in its first adaptation sequence the corresponding values were 2.38, 2.40 and 0.73.

### What information the contrast discards

Suppose estimated product slopes in each arm are independent with variance $v$ each. If we know the control slope is zero, the treated slope estimates $d$ with variance $v$. Estimating $d$ by subtracting the two slopes has variance $2v$. Equivalently, the two-sided signal on a standardized scale can fall from 7.8 to about 5.5. Small changes in a standardized slope can change an evidence ratio by orders of magnitude because its log depends on the squared signal. In our first 12 cases mean absolute standardized scores were 7.36 in the treated arm and 5.53 for the difference. In the 48 replication cases they were 7.80 and 5.64.

Which arm carries signal is unknown. The PFN’s new pair rule considers several possibilities, including a product present in one arm, a common prognostic product, and two nonzero slopes. We applied the same likelihood family to the explicit algorithm. We kept its adjustment models, common effect, feature set, coefficient for every candidate **conditional on choosing it**, total prior weight on products and output clipping fixed. Only the evidence weighting changed. The standalone version compares all pairs and uses cellwise slope variances. The PFN evaluates shortlisted candidates, uses its own residuals and maps the probabilities to ridge penalties. They are distinct implementations.

| Original 12 studies | Treatment-effect RMSE in points |
|---|---:|
| Original explicit R-learner with soft weights | 8.45 |
| Separate arm fits, evidence from the slope difference | 8.42 |
| Joint evidence allowing signal in either arm alone | 2.93 |
| Same R coefficients, told the identity of the product | 2.83 |
| Combined PFN, first adaptation sequence | 3.38 |

Joint evidence raised mean weight on the right pair to 99%. Computing arm slopes and immediately subtracting them gave essentially the original answer. The improvement came from retaining evidence about where each slope appeared. The last two rows help interpret scale. The privileged fit is a diagnostic. The other rows were motivated by these 12 observations.

## Replication on 48 new population seeds

Hold the true effect $dQ$ fixed. Compare $(\mu_0,\mu_1)=(b,b+dQ)$ with $(b-dQ/2,b+dQ/2)$. Use identical covariates, assignments and outcome uniforms in both. The second allocation removes the product from the average of the arm risks. The difference carries almost all the relevant information when the two estimates have similar variance. For a rule that strongly favors a signal in just one arm, each arm now contains only half as much.

| Scenario | Original | Arm difference | Joint | Joint plus symmetric alternative |
|---|---:|---:|---:|---:|
| Randomized, treated arm only | 8.00 | 7.96 | **3.37** | 3.48 |
| Randomized, symmetric | 8.06 | **8.00** | 9.69 | 8.25 |
| Observational, treated arm only | 10.03 | 7.76 | **3.89** | 3.90 |
| Weak ±3.6-point modifier | 4.18 | 4.18 | 4.18 | 4.18 |
| Single confounder, null | 2.76 | 3.16 | 2.76 | 3.03 |
| Product confounder, null | 2.37 | 2.39 | 2.37 | 2.37 |
| Prognostic product, null | 2.49 | 2.49 | 2.49 | 2.49 |
| Product predicts only treatment, null | 3.21 | 3.27 | 3.22 | 3.23 |

Entries are RMSEs of the risk difference in percentage points. The last rule assigns half of the alternative probability to a symmetric interaction. In the observational interaction, assignment depends on a separate baseline prognostic feature. No method was given the randomization scheme. The eight scenarios in one seed share patients and random numbers.

Relative to the original rule the joint rule reduced RMSE on treated-only randomized studies by 4.63 points (paired 95% interval 3.71 to 5.52). It **increased** error by 1.63 points (1.02 to 2.36) on the symmetric version. Adding a symmetric alternative preserved most of the first benefit and reduced the second cost to 0.18 points (0.10 to 0.29). The null checks show a cost on the single-confounder case for the mixture. All four methods effectively missed the weak product. We did not select a mixture proportion on these results.

The design matters because an effect defined as a difference leaves the two underlying arm risks unspecified. If the prior assigns very different probabilities to their possible joint patterns, accuracy at the very same CATE can vary substantially. Benchmarks should vary the midpoint as well as the difference. A future model could put continuous prior mass on several plausible relationships and estimate reliability on independent studies. The data here cannot identify the frequency of those relationships in oncology.

## What did the two MLPs learn?

Both had two hidden layers of 64 and 32 SiLU units. Network one learned treatment probability and the expected factual outcome from the same pretreatment inputs. Each patient’s treatment and outcome residuals came from a fit excluding that patient. Network two used the residuals to estimate conditional benefit. It could select a common effect if further fitting raised its validation error. See the [fitting and stopping rules](pfn_estimator_mlp_design_2026-12-18.md).

A targeted experiment used 32 independent population seeds per situation. Each had 2,048 observations, 500 independent binary features and a balanced set of 128 query patients. The first two rows have an effect of +12 or −12 percentage points. The other two have zero effect and confounding. The active pair is a product of two centered signs. Neither sign alone predicts that product. The first two methods differ in optimizer and regularization. The last adds a trainable multiplier per feature and a linear path to the output. It retains every input. The two SGD rates were selected on eight separate populations using the true simulated effects. This gives them an advantage over the fixed AdamW rule.

| What matters | Plain AdamW | Plain momentum SGD | Scaled inputs with SGD | Scaled, dropout removed |
|---|---:|---:|---:|---:|
| One modifier | 12.05 | 12.10 | 5.79 | 5.79 |
| One product modifies benefit | 12.20 | 12.19 | 12.16 | 12.16 |
| One confounder | 15.44 | 10.05 | 2.77 | 2.77 |
| One product confounds treatment | 16.17 | 16.14 | 16.17 | 16.17 |

Entries are treatment-effect RMSEs in risk percentage points. Against plain AdamW, the scaled fit improved the single-modifier estimate by 6.26 points (paired 95% interval 5.51 to 7.05) and the single-confounder estimate by 12.67 (11.84 to 13.42). Corresponding changes for the two product cases were both within a tenth of a point of zero across the paired intervals. All intervals in this section resample whole population seeds 5,000 times, conditional on the fitting rules.

### The 16-point error has an exact explanation

In the confounded product case let $Q=BC$ with $B,C$ independent fair signs. A third, independent sign $D$ predicts the outcome. We generated

$$
e(X)=0.5+0.30 Q,\qquad
E[Y\mid X,A]=0.43+0.135(0.7D+Q).
$$

The two arms have identical conditional risk. Yet $E[Q\mid A=1]=0.6$ and $E[Q\mid A=0]=-0.6$. The unadjusted risk difference is $0.135(0.6+0.6)=0.162$. Learning $D$ perfectly leaves the entire bias intact. The scaled network’s mean error was +16.00 points. Its propensity RMSE was 30.01 points, essentially what one gets by always predicting 0.5.

The [population R-loss identity](pfn_r_learner_theory_2026-12-18.md) explains the mechanism. If the first network omits $Q$ in both heads, then $\hat e-e=-0.30Q$ and $\hat m-m=-0.135Q$. Their product is positive everywhere. The second network’s population target is displaced by $0.30\times0.135/(0.16+0.09)=0.162$ even if it can represent every function of the covariates. Cross-fitting keeps a patient's outcome out of that patient's nuisance fit. A common omission in both heads survives cross-fitting.

### Does dropout explain the pair failures?

In both networks, ordinary dropout masks hidden activations only in training. All original features enter the first linear layer. Validation, generation of out-of-fold residuals and final prediction run with dropout disabled. In a paired experiment we retained every hidden activation during training too, preserving the same initialization, patient splits, minibatch order and rates.

For plain AdamW, removing training dropout changed product-modifier RMSE by +0.035 points (−0.010 to +0.083). It changed product-confounder RMSE by −0.014 (−0.061 to +0.035). For the scaled network both changes were below 0.001 points. There is little evidence that 20% hidden dropout accounts for these misses at the tested learning rates. Other widths, depths and optimization strategies remain open.

The optimizer comparison uses the same per-head sigmoid layout as the original MLP. Repeating the entire tuning and replication procedure after harmonizing floating-point layout changed every reported RMSE by less than 0.000001 points. See `optimization/replication.csv` and `optimization/dropout.csv` in the [score archive](pfn_estimator_comparison_2026-12-18.zip).

## How much of this is a sample-size problem?

In a second randomized experiment the two nuisance functions were known and constant at 0.5. Unlike the first experiment, the interaction was split equally between arms. With fair covariate signs and a single unknown product $Q$, risk was $0.5+(A-0.5)dQ$. The R-learner could learn directly from $(2A-1)(2Y-1)$ with squared loss. We even supplied the true zero mean effect.

The comparison below averages over 96 simulated populations. Take the strong ±12-point effect in a 500-variable study. An exact Bayesian procedure knew the family of possible mechanisms and their frequencies. It had to find the pair, sign and effect size in the observed data. We gave two other MLP fits privileged information, either the exact product as an extra input alongside every original feature, or only the two relevant inputs without their product.

| Context patients | Ordinary MLP | MLP plus product | MLP with only relevant inputs | Exact posterior |
|---:|---:|---:|---:|---:|
| 2,048 | 12.09 | 11.94 | 4.27 | 6.44 |
| 5,000 | 12.02 | 11.88 | 3.14 | 0.83 |
| 20,000 | 12.01 | 11.17 | 1.46 | <0.01 |

These are conditional-effect RMSEs in percentage points. Predicting zero always gives 12. The exact posterior places half the mass on zero and one sixth on each possible nonzero magnitude (3.6, 8 and 12 points). The very low final error reflects knowledge of this finite menu. It is not a general precision claim for clinical estimates. With the full mixture at 20,000 patients and 500 inputs, its RMSE was 1.10 versus 6.09 for the ordinary MLP and 6.07 for predicting zero.

**An information limit matters for weak signals.** At 2,048 patients and 500 predictors, even a method given the true absolute magnitude of 3.6 points has at most 0.228% expected reduction in MSE over predicting zero in this family. With 20,000 patients that optimum lies between 54% and 73%. See the [prediction bound and derivation](pfn_r_learner_theory_2026-12-18.md). At 20,000 patients the simulated weak-effect RMSE was 3.64 for the ordinary MLP, 2.52 for the mixture posterior and 2.20 for the posterior given the correct magnitude.

**The strong-signal failure persists when the data are informative.** At 20,000 patients with all 500 inputs, validation chose the initial zero prediction in 82% of the effect fits. We replayed all 96 populations with the original checkpoints and verified the stopped errors and selected epochs in each block. Training loss on the ±1 response fell from 1.00 to 0.068 by epoch 48. Validation loss rose to 1.307. Conditional-effect RMSE rose from 12.0 at initialization to 12.09 after one epoch, 22.03 after four and 36.68 after 48. No later scheduled epoch on average improved on zero. At 48 epochs the projection onto the true interaction was just 4.6% of its correct amplitude.

Even with the true product appended, after four epochs the model recovered 98% of the correct amplitude but its RMSE was 19.58 points. It also fit enough irrelevant variation to outweigh the discovered signal. With only the two needed columns at that epoch, error was 2.51 points. The same network can represent this interaction. These results identify two distinct difficulties in learning from many inputs, discovering the relevant function and controlling predictions in irrelevant directions.
