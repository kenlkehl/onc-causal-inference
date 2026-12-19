# Discovering a new quantitative measurement in dated notes

A clinic starts recording a test that was absent in the histories used to learn the reader. Its name is unfamiliar, patients have several readings, and the direction of change might matter more than the level. Can a model discover the measurement without a list of tests or a supplied rule for interpreting change?

## How the optional reader works

For a study with dated notes, add `--learn-numbers` or call `model.with_quantities()` in the [prediction interface](../scripts/estimator_lab/README.md). The [reader](../oci/estimator_lab/quantities.py) looks for quantities near the same word in many context patients. It learns which numerical features are repeatable. The features feed the same [treatment model](pfn_estimator_training_2026-12-18.md). They coexist with the self-supervised reader, document counts, timing, and any structured measurements. The extra columns are optional.

1. Each signed decimal value is associated with up to four distinct nearby words in the same punctuation span. Consider either side of the number, stopping at another number or the boundaries of the window. The parser uses hashes and a simple model of punctuation. It has no dictionaries of tests or units. Values are transformed with the inverse hyperbolic sine to limit the leverage of large magnitudes. Combine multiple values with the same key and date by averaging.
2. Select up to 512 candidate keys using the frequency of observed and repeated numbers in the context patients. For each patient, project their values on a constant, a linear function of time and a quadratic function, orthogonalized using that patient's measurement dates. These give an average, a change over a typical interval in this patient's history, and curvature. The slope and curvature are scaled by the empirical lengths of the corresponding time functions. They are in transformed response units, so a slope does not have an interpretation in units per day.
3. Repeat the calculation with alternating dates reserved to opposite halves. A candidate might have a reliable average yet give no reliable information about change. Assess each summary separately. Require the summary in both halves for at least 24 patients and at least 2% of the context population.
4. Keep informative summaries while eliminating highly correlated duplicates. The limits are 32 averages, 24 changes and 12 curvatures. Use the full histories to measure them in context and query. A single available date can inform a level. A missing trend stays missing. Query patients never affect which measurements enter.

For the reproducibility calculation let $L,R$ denote estimates computed from the alternating dates. For $n$ patients contributing both estimates among $N$ context patients, compute

$$
 r = \frac{2\operatorname{Cov}(L,R)}{\operatorname{Var}(L)+\operatorname{Var}(R)},
 \qquad q = \sqrt{n/N}\max(0,r-2/\sqrt{n}).
$$

If $L=Z+e_1$ and $R=Z+e_2$, with errors uncorrelated with one another and with $Z$, the population ratio equals the variance of $Z$ divided by that variance plus the **average** of the two error variances. In real histories, the halves need not estimate the same quantity, and copying between notes can make the errors correlated. The selection score $q$ is a heuristic for prioritizing repeatable patterns. Dates, habits of documentation and copied errors can all satisfy this criterion.

## A controlled change in wording

The [simulator](../scripts/estimator_lab/assay.py) writes results for 12 tests with randomly generated names across 9–12 dates. Patients differ in their levels, trends and reversals. The display scale may be additive, multiplicative or signed. The three reference quantities for each assay are the median value, the change from the first third to the last third, and the middle average relative to the outer averages. They use the actual rounded numbers the writer printed. They differ from the representations the model learns. No reader receives the identities of the assays, their trajectories or their roles.

A [separate supervised diagnostic](../scripts/estimator_lab/assay_probe.py) predicts each of the 36 reference quantities from the learned measurements, using 1,152 context patients and scoring 320 other patients. In two exploratory populations, requiring the same immediately adjacent words gave a level $R^2$ of 0.94 for familiar layouts. Moving the values to a different place in the phrase for new patients led to an $R^2$ of −10.90. A negative value means that constantly predicting the training mean had smaller squared error. The failure included matching numbers to the wrong label across punctuation.

The phrase-based reader above was developed on these two populations. On **12 more populations**, holding all test names fixed within a population and changing the way numbers were written for new patients, we found the following.

| Context and new records | Level | Change | Curvature |
|---|---:|---:|---:|
| Values adjacent throughout | 0.937 | 0.920 | 0.897 |
| Adjacent in context, moved in new records | 0.937 | 0.920 | 0.896 |
| Several layouts in context, moved in new records | 0.937 | 0.920 | 0.897 |

These are averages over diagnostic $R^2$. They do not address renamed tests or a change in units. The model was allowed to see the same test words repeatedly in both groups. The diagnostic labels never participate in estimating treatment effects.

## What happened in complete histories?

First add the optional features to the existing fictionally rendered oncology notes. On 413 shared quantities in the six cohorts, average diagnostic $R^2$ rose from .635 to .641. On the 48 disease-specific quantities it went from .891 to .890. This is modest. The optional features alone scored .346 and −.002 respectively.

For a stronger test, insert the serial test documents into the full pretreatment histories of the same six development cohorts, with the fixed findings summaries removed. There are 4,096 patients with observations and 512 new patients in each. Move the numbers in the new patients' phrases. The software chooses 68 extra columns in each study. The combined representation gives diagnostic $R^2$ of .931 for level, .901 for change and .867 for curvature. The primary text representation alone scores slightly below zero on all three.

### Did discovery help with treatment effects?

Each population supplies seven [response laws](../scripts/estimator_lab/assay.py). Two have no individual variation in effect. The others depend on one level, one change, one reversal, a product of two measurements or a product of three. Prognosis and treatment allocation also depend on the new measurements. A patient supplies one observed response. The model sees no labels for which tests matter. Only the comparison labeled **reference** receives the 36 human-specified summaries used to create these studies. It still has to learn how they affect treatment and response.

For each outcome, pool errors across all 42 applications, including the nulls. Personalization measures the percent reduction in centered effect error relative to giving everyone the true study average. Report root mean square errors for each patient's effect, the average effect, the two arm means pooled and within-arm calibration groups. Binary units are percentage points, continuous units are multiples of the noise standard deviation and RMST units are percent of the study horizon.

| Outcome | Features | Personalization | Patient effect | Average effect | Arms | Calibration |
|---|---|---:|---:|---:|---:|---:|
| Binary | Primary text | −0.01% | 12.70 | 6.68 | 10.81 | 3.72 |
| | Text plus learned quantities | 68.52% | 6.74 | 2.96 | 5.72 | 2.43 |
| | Learned quantities alone | 72.60% | 6.43 | 3.06 | 5.38 | 2.53 |
| | Reference | 78.29% | 5.93 | 3.13 | 4.81 | 2.44 |
| Continuous | Primary text | 0.00% | .647 | .356 | .544 | .197 |
| | Text plus learned quantities | 79.58% | .263 | .097 | .210 | .067 |
| | Learned quantities alone | 80.36% | .260 | .102 | .207 | .069 |
| | Reference | 85.78% | .240 | .127 | .176 | .079 |
| RMST | Primary text | −0.03% | 10.17 | 5.53 | 8.50 | 3.11 |
| | Text plus learned quantities | 68.31% | 5.41 | 2.49 | 4.43 | 2.01 |
| | Learned quantities alone | 70.27% | 5.29 | 2.52 | 4.26 | 2.02 |
| | Reference | 79.30% | 4.56 | 2.39 | 3.77 | 1.89 |

### A failure hidden by the pooled result

| Outcome | Two measurements, combined reader | Three, combined reader | Three, learned quantities alone | Three, reference |
|---|---:|---:|---:|---:|
| Binary | 51.65% | −0.64% | 29.48% | 43.25% |
| Continuous | 73.88% | 47.11% | 52.54% | 72.30% |
| RMST | 34.38% | 0.03% | 0.51% | 28.24% |

Each cell is personalization over just six populations. For the three-way binary effect the true within-study standard deviation was 8.16 points. The combined model predicted 0.47 points. Isolating the learned quantities helped, even though they were already present in the combined input. The extra search burden can hide a useful interaction. Discarding the rest of the chart in general would risk losing information about treatment assignment or prognosis. In this particular test the other chart content is irrelevant by design.

This is strong evidence that a model can learn useful representations of a new, repeatedly named quantity in these documents. It gives little guidance about equivocal statements, changing units, test abbreviations or an examiner documenting the same measurement under several names. It also shows how far measurement quality alone can be from treatment effect quality.

## Reproduction

Use the [development histories](pfn_estimator_feature_learning_2026-12-18.md) only. Set `MODEL` to the supplied bundle directory and use a fresh workspace. The first three commands require only generated assay panels. The next two commands measure the effect of the optional features on existing notes. The final commands insert panels into full oncology histories and assess treatment prediction.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.assay_probe lab/adjacent.csv 400 401
python -m scripts.estimator_lab.assay_probe lab/clauses.csv 400 401 --phrases
python -m scripts.estimator_lab.assay_probe lab/new_panels.csv {410..421} --phrases --modes near alternating --changed away
python -m scripts.estimator_lab.measurements {0..5} --phrases --base lab/numeric_phrases
python -m scripts.estimator_lab.measurements {0..5} --diagnose lab/known_phrases.csv --base lab/numeric_phrases
python -m scripts.estimator_lab.assay_panel {0..5} --bundle "$MODEL"
python -m scripts.estimator_lab.assay_panel {0..5} --diagnose lab/serial_probe.csv
python -m scripts.estimator_lab.banks 0 --parts 1 --blocks 6 --panel serial --broad
python -m scripts.estimator_lab.banks --blocks 6 --panel serial --broad --weights "$MODEL/regression.npz" --out lab/serial_bfull
python -m scripts.estimator_lab.assay_panel {0..5} --model regression
~~~
