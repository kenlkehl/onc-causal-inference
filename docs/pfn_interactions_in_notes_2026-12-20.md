# Does the reader know enough to discover a three-way interaction?

December 20, 2026 · Development experiment in randomized studies

The [calculation for independent signs](pfn_noisy_interactions_2026-12-20.md) predicts a steep decline in the ability to identify an interaction when each input is measured with modest error. A reader can also estimate which values it is uncertain about. The [trajectory reader](pfn_trajectory_confidence_2026-12-20.md) improved reconstruction of three-way products by keeping that information. Here we ask whether a model can find an important product using just the observed outcomes of a randomized trial, given those learned measurements.

## Data and predictions

Pool the six unsealed development cohorts. Fix 24,576 context records as an unlabeled reference population. The reading model was fitted on other patients. The reference records set site-specific percentiles and the inventory of measurements using only pretreatment information. For each trial draw an outcome for 20,480 randomly selected context patients. The smaller trial observes only the first 4,096 assignments and outcomes from that same sample. Both trials predict for the same 3,072 other patients. This tests the information in additional treatment observations with a fixed set of records, including unlabeled ones in the small study. It does not test transfer between health systems.

Each representation provides 216 anonymous coordinates, eight summaries of the course of each of 27 measurements. All have an arbitrary common column permutation. The learner receives no list of important measurements or combinations.

* **Hard** uses the more likely side of each median as inferred from numbers in notes.
* **Soft** gives each side a weight according to how certain the learned reader is. For above-median probability $p$ use $2p-1$.
* **Rank** uses the estimated continuous percentile on the same centered scale.
* **Rotation** is a fixed random orthogonal change of basis on the soft measurements. It preserves all Euclidean distances while dispersing the signal across coordinates.
* **Record** supplies all 216 signs calculated from the separate structured monitoring record. A missing reading is neutral. These measured values form a favorable reference. They include the variables used directly by the simulator in some trials.

For 96 draws, vary prognosis, baseline risk, the mean treatment difference and which variables matter. The two treatments have the same probability for each patient, independent of their measurements. Each draw supplies nine settings. Use independent Bernoulli observations with both assignment and response uniforms shared between settings for precision.

* No benefit and a common benefit or harm.
* A product of one, two or three signs from different measurements, with direction unknown. These deliberately match the structured summaries and the form of the product search.
* Three thresholds shifted away from the medians, three signs of separately defined temporal features, a product of three smooth transitions, or a sum of two different products. These challenge the assumed feature dictionary or the single-product approximation.

In the matched settings, the differences above and below the sign boundary are centered around the same shift between −5.5 and +5.5 percentage points. The magnitude added or subtracted is 2–4 points, exactly 5, 7–9.5 or 12–15.5. Each range has 24 draws. Magnitudes in the alternate settings multiply their own contrasts, which can have smaller variance. The full [population code](../scripts/estimator_lab/product_population.py) specifies the probability model.

## How to search all terms without first screening individual variables

For a fair randomized binary trial with treatment $A$ and response $Y$, let $m(X)$ be any pretreatment response prediction fitted without the patient's treatment or response. Both of these scores have expectation equal to conditional benefit given the patient's features.

$$
 R=(2A-1)(2Y-1),\qquad
 R' = 2(2A-1)(Y-m(X)).
$$

To see this, average the expectations in the two arms with equal probabilities. The contribution of the same baseline function cancels. If the true pooled risk is $M(X)$ and the true contrast is $\tau(X)$, the variance of $R'$ is $4M(1-M)-\tau^2+4(m-M)^2$. This follows by expanding the conditional second moment. The unadjusted score corresponds to $m=1/2$. A good prognostic regression can reduce the variance.

Fit $m$ by ridge regression in three folds, with a penalty chosen by generalized cross-validation on the training portion. Use the same rank measurements for prognosis in all four text comparisons to isolate changes in the treatment contrast. The structured comparison uses the recorded signs. Refit the regression on the context for the new patients.

For each proposed product $h$ subtract its context mean and compute $G=\sum(h_i-\bar h)^2$ and $S=\sum(h_i-\bar h)(R_i-\bar R)$. Use a Gaussian working likelihood with variance $v$ estimated from the scores, floored at .01. For a coefficient with prior mean zero and standard deviation $w$ the conditional posterior mean and log evidence relative to a constant are

$$
 b = \frac{w^2S}{v+w^2G}, \qquad
 \ell = \frac{Sb}{2v} - \frac12\log(1+w^2G/v).
$$

This follows by completing the square and integrating the coefficient. Average over $w=0.015,0.04,0.10,0.25$ with equal prior probability. Give half the prior probability to no difference between patients. Divide the remaining probability equally across orders one through three and then equally across all distinct products of that order. The study mean is free. Predictions average the resulting contrasts using normalized posterior weights. Repeat the calculation with $R'$ as the primary score. The approximation ignores dependence induced by cross-fitting, the bounded distribution of the score and variation in noise across patients. Its weights are model diagnostics, unsuitable for confidence statements.

For the arm estimates use the predicted pooled risk plus or minus half the estimated contrast. When these are incompatible, restrict the contrast to [−1,1] and move the pooled risk by the smallest amount needed to make both predictions valid. A comparison sets the contrast to the average adjusted score for all patients.

There are 216 single measurements, 23,220 pairs and 1,656,360 triples. The [implementation](../oci/representation_lab/trial_products.py) uses matrix multiplication on blocks of pairs to compute the scores for triples. It never needs a table of all 1.68 million products for every patient. Predictions use the transpose calculation. The [tests](../tests/test_trial_products.py) compare the results against a fully materialized calculation on small inputs. In a local test of 20,480 observations, 216 synthetic inputs and 3,072 queries, the largest absolute difference between single- and double-precision effect predictions was below $1.6\times10^{-8}$. This checks one calculation.

## Evaluation

Report CATE and ATE errors, arm errors and calibration on the new patients. The gain metric is the percentage reduction in centered effect mean squared error against a constant prediction. Use separate variability checks on zero and constant effects. Keep the favorable matched comparisons separate from the shifted ones. For matched studies, calculate the squared correlation with the actual contrast if the correct input coordinates had been supplied. This uses the simulated answers in the scorer only. It tells us how much information that single product can recover after a perfect affine recalibration.

For comparison run the [hybrid](pfn_estimator_training_2026-12-18.md) on the same soft or rank features for the first 12 draws, three per strength band. The hybrid uses the supplied features for both prognosis and treatment effects. The rank condition thus compares two estimators with identical information. It is the randomized-trial estimator alone that uses the known assignment probability. No method sees the assignment or outcome of a query patient, the generating law, true effect size or any selected feature identity.

The six clinical populations and their histories have already been used in development. None of the repeated assignments turns them into new populations. Randomization is essential to the two score identities. The calculation gives no basis for applying these scores directly to observational data.

## Reproduce

Use the cached outputs from the [reader trained on paired records](pfn_trajectory_confidence_2026-12-20.md). Replays check the input arrays, trial draws and software versions. The calculation uses CUDA for the matrix products and compares with the same GPU arm solver used in the clinical panel.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
d=lab/reader_work/product_trials
python -m scripts.estimator_lab.product_records "$d/inputs"
run=(python -m scripts.estimator_lab.product_trials "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..95} --views hard soft rank rotate record
"${run[@]}" --frozen "$key" --hybrid --indices {0..11} --views soft rank
python -m scripts.estimator_lab.product_report "$d" --frozen "$key"
~~~

The [aggregate results](pfn_reader_evidence_2026-12-20.zip) include the alternative score and study-specific strength groups. In comparisons with the adjusted soft representation, the change is its value minus the comparator's. Paired resampling intervals use 4,000 draws of whole trial designs within the four strength groups, reusing the same patients. They measure sensitivity to those draws alone.

### Computational cost at 500 features

On a shared local RTX A6000, a [separate timing run](../scripts/estimator_lab/product_benchmark.py) with 20,480 synthetic context vectors and 3,072 queries tested 500 features, 124,750 pairs and 20,708,500 triples. Preparing the dictionary took 1.70 seconds. Fitting the score and predicting all queries took 0.56 seconds on average across three repetitions of the same input. Peak allocated GPU memory reported by PyTorch was 1,326 MiB. The computation used single precision with TF32 disabled. Reproduce with `python -m scripts.estimator_lab.product_benchmark --p 500`.

This measures one step of a study with a ready-made response score. Reading the notes, fitting the nuisance regressions and making a valid comparison with nonrandom treatment require separate work. An exhaustive search being affordable says nothing about whether there is enough information to distinguish a particular triple from all the others.
