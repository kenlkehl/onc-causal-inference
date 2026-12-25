# How much information survives the encounter summaries?

These are calculations from the disclosed [synthetic design](design.md), added after the estimator lock and before examining predictions. They explain what information a hypothetical estimator could use. They do not change the [protocol](protocol.md), establish that V3.5 learns a mechanism or change any score. The [tables](information_tables.md) use all population cells, along with four small invented pairs of histories.

## Why a null can be hard even when the effect is constant

Use $X$ for the full record and $Z$ for a reduction. Grant the exact relevant non-encounter summaries even if the fitted pipeline cannot recover them. Average over the stipulated independent draws in the design. With unlimited knowledge of the query population the best prediction of the conditional effect is $E[\tau(X)\mid Z]$. Its mean squared error about the full target is

$$
E\{\operatorname{Var}[\tau(X)\mid Z]\}.
$$

The square root is a population RMSE floor. A single finite query RMSE can fall below it. Averaging finite-sample RMSEs and selecting only released studies also differ from taking the square root of expected squared error for a new patient. The [pre-disclosure theory](theory.md) discusses these distinctions.

The bias columns answer another question. What happens if a perfectly estimated outcome regression standardizes the **observed** difference between treatment arms given $Z$? For the complete response calculation, weight each full cell within $Z$ by its mass times $e(X)$ for treatment or $1-e(X)$ for control. Subtract the corresponding arm means and average the differences over $Z$. Report the result minus the population ATE. For survival the second calculation also conditions each hazard on being at risk. Multiply the cell weights by survival to that date and by the probability of remaining observed. Reconstruct restricted mean survival from those pooled hazards. In these rows, conditioning on the observed risk sets changes the size of the error and preserves its sign. Neither bias is a lower bound for an ATE estimator.

For example, in winter_window the true effect is zero everywhere. Perfect adjustment for age and dyspnea still gives a spurious −9.36 percentage points. Knowing the exacerbation count shrinks this to −4.04 points. Recent exacerbations matter beyond the count. In home_register the corresponding error when the home-service count is withheld is −6.37 days for complete responses and −2.52 days using the observed risk sets. Daily_function has zero bias with the sufficient non-encounter information. A noise penalty from adding incidental claims is possible there.

Other reductions in the table use the number of glucose checks without the abnormality count in sugar_chart, or the presence of a nonzero sign without its direction for knee and gait. The first can miss substantial variation in response despite very little average bias. In the structural studies the minimum overall probability of misclassifying a patient's support status is the sum of the smaller supported or unsupported mass in each reduced cell. Some reductions grant extra oracle information. For example, four core therapy visits with identical bag counts can come from two concordant pairs or from two pairs of opposite orientation. The bag need not reveal the absolute sign. In particular the bag mode still knows aggregate visit timing and recording patterns.

## An informative field absent even in sequence mode

In clinic_link, service histories and delivery times are both available before treatment. [Validation](../../../oci/swarm_pipeline/schema.py) checks delivery times. The [encounter map](../../../oci/swarm_pipeline/encounter_features.py) uses service dates. Conditional on age group $O$, signed pressure $M$ and visit count $K$, the predictors left after excluding the entire `available_day` field do not convey the delay indicator $J$ under the stated rendering law. The service dates are sampled independently of lag, from 35 to 365 days before baseline. Even the longest delay of 32 days is admissible. The two networks change documentation according to $K$, independently of delay given these variables.

Let $p=P\{\mathrm{Binomial}(K,.18+.18O)>K/2\}$, $v=p(1-p)$ and $\bar e=E[e\mid O,M,K]$. The shifts when $J=1$ are −.16 for the propensity, +3.4 for the control mean and +.1 for the treated mean. Even granting the exact visit count, the best possible RMSE for predicting the effect without delivery times is $3.3\sqrt{E[v]}=1.02190$. The population bias in standardizing the two observed arm means on these covariates is

$$
-.16\,E\left[v\left(\frac{.1}{\bar e}+\frac{3.4}{1-\bar e}\right)\right] = -.11483.
$$

The calculation in [information.py](information.py) checks both identities against direct summation.

### What if the model cannot use any encounter data?

Here the reduction hides the entire feed, including its availability indicator, for every patient. It differs from conditioning on `encounters=None`, which implies zero visits in this synthetic law. Other records indirectly reveal visit intensity. For quality $q$ and each routine background day, a note is recorded with probability $.48q$ and each of six routine series is recorded with probability $.67q$. Count the visible days, notes and routine measurements, omitting the independent pressure reading from the counts. Given the number of eligible days, a specific pattern's probability is the product of the note and series Bernoulli probabilities. Integrating out invisible days depends only on those three counts. Given the pattern, the identities, values and dates add no further information on $K$ after accounting for $O,M$. The code enumerates count distributions for one through six eligible days and averages them with equal probabilities.

For clarity, suppose we observe $d$ specified routine dates, $i$ notes and $j$ measurements on those dates. Put $a=.48q$ and $b=.67q$. The likelihood for that pattern up to factors independent of $q$ is

$$
\frac16\sum_{n=\max(1,d)}^6
\frac{\binom{481-d}{n-d}}{\binom{481}{n}}
a^i(1-a)^{n-i} b^j(1-b)^{6n-j}.
$$

The combinatorial ratio sums over possible days on which nothing was recorded. All date choices were without replacement from days −480 through 0.

The network switch reverses the meaning of those counts. Even the exact **context** conditional effect given all non-encounter data has query RMSE 5.175. Ignoring the routine chart and using age and pressure alone gives 2.885. Knowing the correct query distribution gives 2.215. The transported context prediction averages .882 below the population effect in queries. This is a conditional transport calculation, distinct from a context-population ATE estimator. The marginal effect is invariant in this design. See [the identification review](review_identification.md) for the practical overlap problem.

## How much order can an unordered feature reveal?

For the two knee studies, a bag stripped of service dates, availability fields and input order leaves the two nonzero signs of the latest procedure equally likely. The resulting RMSE floors are 4.930 and .437. The implementation retains missingness on the last date. Suppose there are two visits, one injection and one exercise visit. If the last setting is missing and the only observed setting is office, the later procedure is exercise in this design. Thus the ideal date-deletion numbers need qualification.

We can bound the implemented bag mode by granting additional information. Conditional on a nonzero sign, give an oracle the following.

- Give it all background visits, the number of injections $i$ and exercise visits $j$, and the service days of the core visits without their procedure labels.
- Give it the setting availability of every core visit, plus the number of observed settings for each procedure. Write the observed fractions as $u$ for injections and $v$ for exercises. Do not grant the link between a dated visit and its procedure.
- Supply the other fields the bag uses, including unordered code counts. The two types have identical diagnosis and missingness laws. Additional procedure codes can depend on the type but are drawn independently of missing setting and date. With type counts fixed, unordered codes therefore give no more evidence on the sign. All bag features can be reconstructed with these data.

The prior on signs is symmetric. Given the two capture counts, the probability that the latest setting was recorded is $u$ if injection was last or $v$ if exercise was last. Given that indicator, the remaining availability flags are exchangeable over earlier core dates. Averaging the posterior variance of the sign over the last indicator gives

$$
\frac{2uv}{u+v}+\frac{2(1-u)(1-v)}{2-u-v},
$$

where a term with zero numerator and denominator is zero. Average this over independent binomial counts at capture probability .91 and the two uniform procedure counts. It leaves .879974 of the hidden-sign variance. For zero signs, grant the sign directly. Multiplying the original RMSE floors by the square root of this factor gives lower bounds of **4.624 and .410** for the implemented bag. Sequence retains the latest ages of selected procedures, so these bounds do not apply to it.

## Exact loss of within-visit pairing

The gait law encodes a concordance between diagnosis and procedure. Under either nonzero sign, swapping the two therapy procedure codes throughout the core preserves their totals and reverses the sign. Other design variables, missingness, dates, diagnosis labels, setting and incidental codes can stay fixed. Thus even a bag with the listed missingness features and the absolute sign retains at least 100.01 days of population RMSE here.

Sequence features can carry information about pairing through aligned timing. They can also map two differently paired records to exactly the same values. In the [checked example](information.py), seven distinct dates have chronological ranks 0 to 6. Rank 4 is a laboratory visit. The other six are therapy visits. R26.81 occurs at ranks 0, 3 and 5. M62.81 occurs at ranks 1, 2 and 6. Place 97112 at 0, 3 and 5 in one history and 1, 2 and 5 in the other. Use 97110 on the remaining therapy visits. The two histories have opposite signs but the same term counts, mean positions, latest ages and average adjacent-date overlaps. The laboratory visit breaks the adjacency at which the overlap could otherwise differ. The concordance sums are +6 and −2. For an adult under 70 with no fear-of-falling reading, the corresponding effects on restricted mean survival are +118.32 and −118.91 days. This collision holds even when keeping every term. It proves a representational limitation. It gives no estimate of how often the ambiguity occurs.

## Reproduce without fitting

From the source root, run the following and compare with [the recorded tables](information_tables.md). The second script is an [independent calculation](verify_information.py). It enumerates all knee procedure orders and masks with exact fractions, then uses inclusion–exclusion on 644 recording patterns at each quality level for the clinic study. It does not import the generator or the feature map. See the [independent output](verification.txt).

~~~sh
python -I -B docs/swarm/round8/information.py
python -I -B docs/swarm/round8/verify_information.py
~~~
