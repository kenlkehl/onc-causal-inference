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
