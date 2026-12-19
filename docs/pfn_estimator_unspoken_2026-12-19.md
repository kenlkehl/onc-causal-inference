# Can a model learn a trait that the chart never names?

Imagine that a characteristic leaves several traces in a person's history. None is decisive. Some occur more often in people with the characteristic, others less often. No one tells the model which pieces of information belong together. Can it discover a useful measurement and adjust for uncertainty about its value?

This is a test of **feature discovery**, separate from [understanding clinical language](pfn_estimator_synonyms_2026-12-18.md). Each person has two documents of shuffled, anonymous code words. There is no sentence structure to interpret. The vocabulary changes between studies. The model sees no subject labels, glossary, number of traits, explanation of which words carry information, disease names or role labels. The problem is stylized. It tests one step that a clinical reader might need to perform.

## Learning from the records

The [reader](../oci/estimator_lab/incidence.py) builds a local vocabulary from context notes. In one version it uses ordinary principal components. In another it studies which words tend to occur together or apart across people. It discounts relationships explained by a single duplicated or mutually exclusive pair and thresholds weak correlations. It compares the eigenvalues with a control in which each word's occurrence is independently shuffled across patients. It keeps directions above that noise level, up to 32, rotates them to favor sparse loadings and screens out small loadings. There is no training outcome in any of these operations.

Why can this rotation help? Suppose the true directions are orthogonal and each word loads on just one. With equal eigenvalues, any rotation of the directions describes the same subspace. Let $V$ have the sparse directions as columns and let $Q$ be an orthogonal rotation. Then

$$
 \sum_{ij}(VQ)_{ij}^4
 =\sum_k\left(\sum_i V_{ik}^4\right)\left(\sum_j Q_{kj}^4\right)
 \ \leq\ \sum_{ik}V_{ik}^4 .
$$

Each row of $Q$ has unit squared length. Equality requires a single nonzero entry in each row when every original direction has some support. This recovers the original axes up to order and sign in the population objective. Finite data, local optima, overlapping word sets and correlated traits can invalidate the recovery argument.

For a proposed group of words the reader fits a two-state model by expectation maximization. Phrases in a group might be alternate ways of indicating the same thing. The reader looks for mutually exclusive terms that would have occurred together many times under independence. It treats these sets as categorical observations with a category for none. The occurrence probabilities of each category in each state and the frequencies of the two states are estimated. An output is the inferred probability of one state minus that of the other. Sign and column order have no inherent clinical interpretation.

## Two ways to estimate benefit

The first route sends the resulting measurements to the [general study estimator](pfn_estimator_training_2026-12-18.md). The second explores an additional assumption about how treatment was chosen. This second route is separate and experimental.

Suppose the prescriber has extra information about the patient. Two people can have identical records while the physician knows which has the more severe disease. The prescribed treatment may then tell us something about severity **when learning from other patients**. An intervention on a new patient provides no such information. Using a treated person's prognosis as the expected response to assigning that treatment can bias the result.

### A correction that includes interactions

Let $Z_j$ be an unknown sign and $m_j=E[Z_j\mid W]$ its posterior mean given the history $W$. First assume these means are correctly learned and that the signs are conditionally independent given the record. A product indexed by $S$ has conditional mean $x_S=\prod_{j\in S}m_j$, with $x_\varnothing=1$.

Assume the treatment probability based on the underlying state has the form $e(Z)=\sum_T b_T Z_T$, including an intercept. Suppose the actual treatment probability is $\rho e(Z)+(1-\rho)p(W)$ where $p(W)=\sum_T b_T x_T$. Thus treatment may depend entirely on recorded information, entirely on the state, or on a mixture. For every $\rho$ the probability of treatment given the observed record is **exactly the same**. A treatment prediction model alone cannot distinguish these worlds.

Because the square of a sign is one, multiplying two products cancels the coordinates they share. Let $S\triangle T$ contain the coordinates that occur in exactly one of those sets. Then

$$
 C_S(W)=\operatorname{Cov}(Z_S,e(Z)\mid W)
 =\sum_T b_T\left[x_{S\triangle T}-x_S x_T\right].
$$

Terms with disjoint sets cancel. With $p_1=p(W)$ and $p_0=1-p(W)$, Bayes' rule gives

$$
 E[Z_S\mid W,A=a]=x_S+(2a-1)\rho\,C_S(W)/p_a.
$$

If the conditional mean potential outcome is a sum of products of signs with arm-specific coefficients, the right side gives the design for fitting each arm using **observed** treatments. Assume the response given the signs and treatment needs no further chart information, that treatment does not select on outcome noise given these variables, and that each treatment has support. For predicting a new patient use $x_S$ alone. This calculation needs the two probabilities of the observed action and the specified $\rho$. It avoids enumerating all joint latent states. If the signs are observed without error, each $C_S$ vanishes.

In principle the dependence of observed responses on uncertainty in the signs can distinguish some decision mechanisms under these assumptions. If one stacks the $x_S$ columns and their correction columns in each arm, sufficient rank for estimating their coefficients separately would also identify the common ratio $\rho$ for a nonzero coefficient with a nonzero correction. That rank is far from automatic. A binary observation of a binary trait can have too few distinct values. General identification fails, as the [two equally plausible explanations of identical data](pfn_estimator_two_reports_2026-12-18.md) illustrate.

The [implementation](../oci/estimator_lab/posterior.py) explores a working model of this type. It scores all sign products through order three. It uses sparse forward regression, allowing a triple to enter without evidence about its subsets. It limits the sum of the absolute assignment coefficients to keep every state probability valid. In addition to the two fixed choices $\rho=0,1$, an adaptive version averages five fits over the grid $0,.25,.5,.75,1$ using approximate deleted residual errors. Support selection and treatment fitting still see the full context. The weights are a heuristic. For survival this procedure assumes censoring is independent within arm and uses a product-limit influence calculation. The analysis below measures performance directly on new patients.

## Development design

The [first study](../scripts/estimator_lab/hints_panel.py) uses 36 populations, each with 4,096 or 20,000 context records and another 512 records for scoring. It draws 9 to 16 hidden characteristics, 7 to 12 clues about each, and 500 words including distractors. A clue in state $Z$ appears with probability $(1+\lambda Z)/2$, where the sign and magnitude of $\lambda$ are unknown to the estimator. When present it can take either of two forms. Some studies vary both the strength and the spelling frequencies across clues. Each of the three typical strengths, .34, .48 and .64, is represented at both sample sizes.

The true conditional state means can be calculated by the evaluator. With balanced independent signs and conditionally independent clues, the posterior log odds of one sign are twice $\sum_j(2I_j-1)\operatorname{atanh}(\lambda_j)$, where $I_j$ indicates whether either form of clue $j$ occurred. The two forms carry the same information. The response laws include null and constant effects and varying effects of one, two and three characteristics. They vary in level, direction and magnitude. Each law is evaluated for binary, continuous and restricted mean survival outcomes, with randomized and observational assignment. Both fixed decision mechanisms and a halfway mixture share patients and random numbers. All measurement fitting precedes any study outcome.

## Independent changes in the observation process

The [transfer experiment](../scripts/estimator_lab/shift_clues.py) uses 24 new population draws. Each supplies 4,096 context records and 512 queries. Four paired versions change the measurement process.

1. Use unequal prevalences, asymmetric emission probabilities and one to three possible wordings.
2. Add correlation between hidden states.
3. Let some words depend on multiple states, potentially through interactions.
4. Use correlation and overlapping evidence together.

There are seven to nine underlying signs. The evaluator integrates over **all** states to calculate conditional response means. Neither these integrations nor the number of states are passed to the reader or estimator. Baseline response, treatment preference and treatment interactions use independent random tables. The response laws are a null, a constant, a subgroup requiring a combination of findings, and a sum of varying one-, two- and three-way functions. Continuous noise is skewed and heteroscedastic. Survival follows a mixture of two exponential distributions. Censoring is independent within treatment arm. The response models, observation mechanisms and evaluation criteria are fixed before scoring positive blocks, with negative block numbers reserved for software checks.

Compare direct, corrected and adaptive regressions across both decision mechanisms. Report both arm means, average effect and patient effect errors separately. Patient targets condition on all contents of the record. Resample populations as units, keeping the four observation conditions and all laws together. Selection on these new results would invalidate their role as transfer evidence.
