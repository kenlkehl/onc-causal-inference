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

## What the model actually learned

The shuffled vocabulary was sufficient to recover the separate clinical states in many of the simulated populations. For each state an evaluator matched one learned coordinate to that state on context patients, then measured the squared correlation on different people. A state with no matching coordinate scores zero. No mapping from coordinate to clinical state is used to predict treatment responses.

| Typical probability one clue points in the correct direction | State information retained by the record | State recovered by one principal component | State recovered by one learned factor | Correlation squared with the optimal estimate from the record |
|---|---:|---:|---:|---:|
| 67% | .587 | .046 | .560 | .944 |
| 74% | .827 | .279 | .820 | .989 |
| 82% | .965 | .386 | .964 | .998 |

The first numerical column is the mean squared true conditional state mean. It is the population ceiling for squared correlation estimated on these finite query samples. The component comparison measures how concentrated the signal is in one coordinate. A combination of principal components can retain more information than its single best coordinate.

### Estimating effects in the first experiment

These effects are large. In the pure three-way binary cases the true benefit given the record had a within-study standard deviation of 11.26 percentage points. When the simulated clinician knew the hidden state, the adaptive estimator recovered **94.2%** of that variation. Its RMSEs were 3.09 points for individual effects, 1.49 for average effects and 2.43 for arm probabilities. See the [smaller effects and theoretical limits](pfn_estimator_signal_2026-12-19.md) before extrapolating these results.

Across all five treatment laws including the nulls, the estimand makes an important difference. For the same binary predictions, the RMSE for patient benefit was **2.68 points** against the effect given the record and **6.93 points** against the effect given the hidden state. In the latter comparison the model recovered 63.4% of the variation. Parts of the patient's condition were invisible to the model.

The following errors in the **average** treatment effect show the cost of making the wrong assumption about treatment selection. Each entry is an RMSE in percentage points across 180 binary studies sharing 36 populations.

| How the clinician selects treatment | Fit using the recorded information | Fit assuming the clinician knows the state | Adaptive fit |
|---|---:|---:|---:|
| Clinician uses the record | **1.27** | 2.57 | 1.48 |
| Equal mixture | 1.86 | 1.69 | **1.42** |
| Clinician uses the underlying state | 2.80 | **1.51** | 1.83 |

There is a cost in each direction. On randomized data all three average errors were 1.25 points to two decimal places. The adaptation rule does not solve unmeasured confounding in general.

### Can the general study estimator make use of these measurements?

The selected [general treatment estimator](../research_models/study_effects/README.md) is also trained to handle problems outside the anonymous-word experiment. We compared it with the specialized adjustment above on the same 36 populations and five laws. There are 180 paired cases per row. The general method receives either the leading principal components or the inferred categorical measurements. The adaptive adjustment uses those categorical measurements and an additional model of how often the clinician sees a hidden condition. This last assumption is particularly favorable here.

The simulation target for these comparisons is the effect conditional on the record. For each outcome, entries give the percent of within-study effect variance recovered and RMSEs for patient effect, average effect, arm means, and grouped arm calibration. Both arms contribute equally. Binary units are percentage points, continuous units are noise standard deviations and survival units are a percent of the restriction horizon.

| Outcome | Method | Variation recovered | Patient | Average | Arms | Calibration |
|---|---|---:|---:|---:|---:|---:|
| Binary | General, principal components | 62.5% | 6.61 | 3.66 | 5.66 | 2.52 |
| | General, categorical | 92.5% | 3.44 | 2.40 | 2.82 | 1.84 |
| | Adaptive | 95.3% | 2.68 | 1.83 | 2.17 | 1.39 |
| Continuous | General, principal components | 64.0% | .251 | .142 | .217 | .087 |
| | General, categorical | 95.2% | .115 | .087 | .083 | .056 |
| | Adaptive | 97.3% | .076 | .050 | .064 | .035 |
| RMST | General, principal components | 62.1% | 4.82 | 2.63 | 4.19 | 1.90 |
| | General, categorical | 91.3% | 2.60 | 1.74 | 2.21 | 1.41 |
| | Adaptive | 92.8% | 2.19 | 1.30 | 1.69 | 1.07 |

In this table the clinician used the underlying condition for treatment selection. With randomized treatment the improvement in personalization from concentrating the signal persisted. For example in binary studies it went from 62.8% to 93.0%, and the two average errors were 1.29 and 1.23 points. This separates some of the difficulty with high-order signals from that of correcting confounding. All estimates in this section concern the development setup with many redundant clues. A high score can coexist with poor performance on natural language, noisy weak effects, or dependent observations.

### How well the frozen method transferred

On the 24 new populations, the average squared correlation with the best possible record-based estimate was .968 with unequal prevalence and wording, .952 with correlated states, .813 with overlapping clues, and .788 with both correlation and overlap. **A word that could describe several different traits caused the largest loss.** A given study can contain multiple such words.

The new treatment rules are more complex. The following results include zero and constant effects and average over all four observation conditions. The simulated decision depends on hidden information. Patient targets condition on the available record. Each row summarizes 384 studies on 24 distinct populations. Errors are RMSEs. Binary values are in percentage points, continuous values in study noise units and RMST values in percent of follow-up.

| Outcome | CATE | ATE | Arm 0 | Arm 1 | Calibration by predicted group, arm 0 / 1 | Variation recovered |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 4.76 | 1.92 | 4.54 | 4.42 | 2.04 / 2.00 | 49.6% |
| Continuous | .163 | .050 | .177 | .174 | .061 / .055 | 71.8% |
| RMST | 3.20 | 1.43 | 2.88 | 2.77 | 1.55 / 1.49 | 20.2% |

If clinicians used only information in the record, the three gains were 49.0%, 71.2% and 20.0%. For binary nulls in the hidden-information setting the model produced 0.50 points of false within-study variation. When both measurement challenges were present, gains were 42.4%, 60.9% and 16.6%. Substantial unexplained heterogeneity remained despite accurate measurement of many individual traits.

The adaptive fit reduced binary ATE RMSE from 2.30 to 1.92 points relative to a fit using only the reports under the hidden-information design. Relative RMSEs for CATE, ATE, control and treated means were .965, .832, .991 and .984. Their geometric mean was .941, with a descriptive paired 95% bootstrap interval of .918–.961 over populations. In the visible-information design the corresponding average ratio was .969 (.953–.985). Some of that improvement can reflect regularization or misspecification of the direct regression. The result cannot establish that the model distinguished the true decision process.

These are results for a **specialized estimator** using sparse products of estimated state means. A real record may lack informative repetition, use changing reporting practices or refer to a continuous process rather than a binary state. The [two-report study](pfn_estimator_two_reports_2026-12-18.md) illustrates failures from dependent reports. None of the numerical transfer claims here concern a hospital population.

## Reproduction

Run from the repository root with a new lab output directory. Each program accepts a partition number and a total number of parts where specified. Running partition zero with the default of one processes every population.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p lab
python -m scripts.estimator_lab.hints_panel lab/clue_readout.csv
python -m scripts.estimator_lab.posterior_check 0
python -m scripts.estimator_lab.posterior_report lab/post_early
python -m scripts.estimator_lab.shift_clues 0
python -m scripts.estimator_lab.shift_report lab/check_shift
~~~

Run the additional general estimator comparison with the selected regression weights from the [training recipe](pfn_estimator_rebuild_2026-12-19.md). Use the output filename below so the score keys agree.

~~~bash
name=robust_16384_6144_or100_0_0
for i in 0 1; do
    python -m scripts.estimator_lab.banks "$i" --panel hints --broad --blocks 36
done
python -m scripts.estimator_lab.banks --panel hints --broad --blocks 36 \
    --weights "lab/$name.npz" --out lab/hints_bfull
python -m scripts.estimator_lab.posterior_report lab/post_full --fitted lab/hints_bfull --method "$name"
~~~

The clinical terminology, diagnostic labels and gold patient effects are all outside the fitting code. For the anonymous-word test a reader sees only histories. The estimator sees its learned features, observed treatments, factual responses and the required outcome and follow-up information. The transfer study design and estimator were recorded on the research branch by commit `6f8e918`.
