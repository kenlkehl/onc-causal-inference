# When information gets lost by combining readers

The [serial measurement experiment](pfn_estimator_quantities_2026-12-19.md) suggested that useful measurements could lose much of their value once we added the rest of the chart. Throwing away other observations can lose information about other causes of treatment assignment. This experiment keeps all the inputs. It changes how much statistical evidence an interaction needs before it will affect a prediction.

## A prior with some protection for every source

A source here means the origin of a set of input coordinates. For example, a learned numeric reader might produce 68 columns. Knowing those came from one reader reveals nothing about which are confounders or modifiers. No feature names enter the calculation.

For degree $d$ among $p$ input columns, let $G_d$ count the sources with at least $d$ columns. Give a set $S$ of $d$ distinct coordinates probability

$$
\pi_d(S) = \frac{1-\lambda}{{p\choose d}} +
\frac{\lambda}{G_d}\sum_{g:\,S\subseteq g} \frac{1}{{p_g\choose d}}.
$$

Here $p_g$ is the size of source $g$. If $G_d=0$, retain the uniform distribution. This construction reserves part of the probability for any combination of sources. At $\lambda=1/2$, a cross-source interaction can lose at most $\log 2$ units of log prior probability, relative to a uniform search. A within-source interaction gets a multiplier of $1/2+{p\choose d}/(2G_d{p_g\choose d})$. For three active coordinates, 272 total columns and one 68-column source among four, the multiplier is about nine. These are statements about individual prior masses. Reweighting the competition changes the posterior normalization as well. Neither the ranking nor the squared error has an analogous guarantee.

## What is fitted

The [experimental estimator](../scripts/estimator_lab/source_prior.py) first obtains predictions from the [frozen model](../research_models/study_effects/README.md). It also obtains estimated treatment probabilities and mean outcomes in separate folds, with the same survival adjustment for RMST. Let $r_i=A_i-\hat e_i$ and $u_i=Y_i-\hat m_i$. For one candidate $z$ the working regression is

$$u_i=r_i(\alpha+\beta z_i)+\epsilon_i.$$

Center $z$ by its $r_i^2$-weighted mean for estimating the slope. This makes the two columns orthogonal. The score is $S=\sum_i r_i(z_i-\bar z_w)(u_i-\hat\alpha r_i)$ and the information is $J=\sum_i r_i^2(z_i-\bar z_w)^2$. Define $b=S/J$. Estimate the variance $v$ of $b$ by the larger of an independent constant-variance working model and a sandwich calculation with the null residuals. For a zero-centered normal prior with variance $s^2$, the log ratio of integrated likelihood to the null in the working normal model is

$$
\frac12\left[\frac{s^2}{s^2+v}\frac{b^2}{v}-\log(1+s^2/v)\right].
$$

The conditional slope is $s^2 b/(s^2+v)$. Integrate over four prior scales, from .08 to 1 times the residual standard deviation. Assign 50%, 30% and 20% of proposal probability to degrees one, two and three. Split equally across clipped, bounded smooth and signed measurements. There are no designated interactions.

All pairs and triples enter the first pass. It uses chunked products on CPU or GPU and scores their associations with the residual treatment–outcome signal. Keep the best 72 per transformation and degree, plus 28 from each source. The tests compare both search implementations with exhaustive enumeration. The pass ranks simple moments. It may discard an interaction that would score well after computing its own variance. We charge for all terms examined. The omitted mass votes for retaining the original prediction.

Mix a proposed change in individual benefit with the original prediction of the deviation from the study mean. Preserve the midpoint of both arms before bounding the predictions. The proposals can change the average benefit in the new patients, since the new case mix may differ. The original model and the proposals see the same observed study. This combination is an empirical shrinkage method. It does not give exact posterior probabilities or valid selection-adjusted confidence intervals. A single prominent interaction can displace evidence for several weaker ones.

## Development decisions

Use the first two development populations to decide whether to proceed and the other four to check transfer. Compare the fixed model with a uniform search, a half-and-half search, and a 90% within-source search. The latter three give initial odds one in five to an additional effect. Also try the half-and-half prior with initial odds one to one. The four input panels cover ordinary synthetic oncology notes with and without structured variables, the expanded local vocabulary with and without deleted wording, implanted serial measurements, and weak word clues with ordinary controls. Each comparison shares all covariates, outcomes and query patients. Some panels put the same underlying study into different representations. Keep that dependence in mind when interpreting pooled values.

On the first two populations, recovery of within-study binary benefit variation for the three-way examples was 25.7% with the original estimator, 36.5% with uniform search, 40.4% with equal allocation, and 40.3% with 90% within-source allocation. Most of the improvement was in the implanted studies. On ordinary notes without extra structured variables, across all five laws, the half-and-half prior lowered binary recovery from 41.1% to 38.6%. We carried all variants forward and designated the half-and-half version with initial odds one in five for interpretation. The other analyses are sensitivity checks.

## Results on the other four development cancers

The additional search recovered more variation in some of the harder three-way examples. Most of that gain came from running the additional search at all. Assigning extra mass to terms drawn from the same input source had a smaller incremental effect.

The table shows percentage reductions in centered treatment effect error relative to assigning a constant. The counts reflect 152 representations and response scenarios per outcome from **four** cancer cohorts. The equation categories are defined by the development generators for reporting. They do not enter prediction.

| Outcome | Subset | Cases | Original | Uniform | Equal allocation |
|---|---|---:|---:|---:|---:|
| Binary | All | 152 | 48.3 | 49.6 | 50.3 |
| Binary | Pair | 44 | 23.1 | 21.5 | 22.5 |
| Binary | Three-way | 32 | 24.2 | 28.0 | 29.3 |
| Continuous | All | 152 | 70.1 | 72.4 | 72.3 |
| Continuous | Pair | 44 | 46.2 | 50.7 | 50.7 |
| Continuous | Three-way | 32 | 64.2 | 64.2 | 63.9 |
| RMST | All | 152 | 48.1 | 51.9 | 52.0 |
| RMST | Pair | 44 | 42.2 | 42.0 | 42.1 |
| RMST | Three-way | 32 | 16.1 | 31.2 | 31.7 |

Errors below are root mean squares on the complete panel. Binary units are percentage points, continuous units are noise standard deviations and RMST units are percentages of the horizon. The final column measures false personalization by the root mean within-study variance of predicted effects where the true effect is null or constant. There are 36 such cases per outcome.

| Outcome | Method | Patient effect | Average effect | Arm | Calibration | False variation |
|---|---|---:|---:|---:|---:|---:|
| Binary | Original | 6.79 | 2.31 | 8.79 | 2.31 | .31 |
| Binary | Equal allocation | 6.68 | 2.34 | 8.77 | 2.31 | .31 |
| Continuous | Original | .226 | .077 | .359 | .076 | .007 |
| Continuous | Equal allocation | .218 | .078 | .358 | .076 | .007 |
| RMST | Original | 7.31 | 1.86 | 7.82 | 2.38 | .22 |
| RMST | Equal allocation | 7.05 | 1.88 | 7.76 | 2.41 | .28 |

Average effect errors changed little and generally increased. In the ordinary text-only cases, the same change brought personalization from 33.0% to 30.9% for binary, 54.4% to 56.0% for continuous, and 43.5% to 45.9% for RMST. Adding eight structured measurements gave corresponding changes from 47.1% to 46.9%, 70.5% to 72.1% and 54.9% to 62.2%. RMST calibration in the latter comparison worsened from 2.44 to 2.56. Increasing the initial odds to one to one raised pooled false RMST variation to .47 points. The tradeoffs favor keeping the search as an experiment. A strong score for a product is insufficient to decide whether it should replace another estimate.
## Reproduction

Use the original [measurement](pfn_estimator_quantities_2026-12-19.md), [vocabulary](pfn_estimator_local_terms_2026-12-19.md), [word clue](pfn_estimator_mixed_words_2026-12-19.md) and [ordinary note](pfn_estimator_note_reader_2026-12-18.md) development caches. The script checks their input and estimator digests. Set the default model path to the exported bundle location with `--model` if needed. The GPU only accelerates the first pass. The CPU version has the same complete set of candidates but floating point differences can affect the short list.

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.estimator_lab.source_compare 0 1 --device cuda
python -m scripts.estimator_lab.source_compare 0 1 --report lab/guided_report
python -m scripts.estimator_lab.source_compare 2 3 4 5 --device cuda
python -m scripts.estimator_lab.source_compare 2 3 4 5 --report lab/guided_transfer
~~~
For pooled results call `scripts.estimator_lab.metrics.summary` on `lab/guided_transfer/cases.csv` with keys `["ot", "method"]`. Read the CSV using `keep_default_na=False` so pandas retains the literal law label `null`. Filter to `null` and `constant` before summarizing the false variation column (`pred`).
