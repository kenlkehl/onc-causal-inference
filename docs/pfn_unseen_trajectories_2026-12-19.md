# Can a reader recognize a new treatment modifier in an irregular series?

Exploratory development test · December 19, 2026

A model can recognize one clinical quantity quite well after learning from many tasks that depend on that same quantity. A stronger test changes what matters. Here the simulator uses only sequences of pretreatment measurements. It has no access to the vector of 78 characteristics used in other simulations. The reader can see all notes or all measured channels according to the comparison. It is never told which channels, summaries or combinations drive any particular study.

This is a new experiment on the **same six development populations**. Keep it separate from the [reserved evaluation](pfn_reserved_histories_2026-12-19.md). The fact that the known weight-change task was sensitive to the order of numbers in notes motivated this test. All six populations have synthetic, unusually regular measurement schedules.

## A data-driven representation of change

Numbers and dates alone can be difficult to compare across patients. Someone has a high reading recently, someone else has just started rising, and another person has fluctuated for the past year. A different visit schedule for each patient complicates a direct comparison. Fit the same random-coefficient model separately to each measurement type with enough repeated values. Select up to 32 types with the most people measured on at least four dates. Use a minimum prevalence of 12%. Make these choices using the 4,096 context patients at the study site. Leave all 512 query patients out of the fit.

Index the dates by their percentile within the channel in the study cohort, transformed to the interval $[-1,1]$. Use the three columns $1,t,(3t^2-1)/2$ in the design matrix $B_i$ for patient $i$. If $b_i$ is a patient-specific set of coefficients with Gaussian mean $m$ and covariance $V$, and observations follow $y_i = B_i b_i + e_i$ with independent Gaussian errors of variance $v$, the posterior covariance and mean are

$$
C_i = (V^{-1} + B_i^T B_i / v)^{-1},\qquad
u_i = C_i (V^{-1}m + B_i^T y_i / v).
$$

The [implementation](../oci/representation_lab/random_curves.py) estimates the three population parameters with ten expectation-maximization updates on context patients. Specifically, update the population mean and covariance using the mean and second moment of these posteriors. Estimate the noise variance by averaging expected squared residuals over observations. The normalized amounts, covariance regularization, lower limit on the noise variance and finite iteration count make this an approximate empirical Bayes procedure.

The three posterior means are optimal under squared error when that observation model and its parameters are correct. A fourth feature summarizes the residual variation on a log scale, with four prior observations at the population variance. For a sparse chart the fitted shape shrinks toward the population pattern. If a person has no measurement of a type, all four entries for it are missing. A single measurement leaves the fourth entry missing. Same-day mentions count once, using the most confident type assignment and averaging ties. These assumptions are working approximations. Visit timing can depend on disease, deviations from a quadratic can be informative, and a new site may record a different subset of measurements.

The [text version](../scripts/estimator_lab/path_inputs.py) starts with the fixed TinyOncBERT masked contexts and the [measurement classifier](pfn_cross_record_learning_2026-12-19.md) trained from historical co-occurrence of dates and amounts in notes and other records. It must reproduce its earlier extraction before any new results are scored. The recorded version uses dates and amounts directly from structured series and fits a separate set of curves. Only the latter receives individual structured observations in the study.

## Treatment studies

Draw raw channels from the series by coverage and variation alone, irrespective of how well the reader recognizes them in text. For each patient and channel, average measurements recorded on the same day. Require six distinct dates for the simulation's path summaries. Rank these summaries relative to the context patients. Patients with fewer dates get the midpoint rank. Use four individual summaries and three further conditions.

* **Level** uses the average of the last two readings.
* **Change** uses that recent average minus the average of the first two readings.
* **Bend** uses the mean of the two middle readings minus the time-weighted interpolation of the early and late averages.
* **Fluctuation** uses the mean absolute change from one date to the next.
* **Pair** multiplies the centered change in one channel by fluctuation in another.
* **Triple** multiplies threshold scores of level, change and bend in separate channels.
* **Common** gives everyone the same additive effect and measures false personalization.

Use separate channels and summaries for the baseline, treatment selection and treatment difference. Share some causes between the first two. Vary the size and sign of effects, selection, baseline risk, censoring and marginal treatment rate. Evaluate the same targets twice, once with randomized assignment and once with selection. The [observation model](../scripts/estimator_lab/reader_trials.py) includes the same bounded binary and restricted-time targets, heavy-tailed or normal continuous outcomes and independent or differential censoring as in the reserved protocol. All channel choices, scales and simulation thresholds use the context data alone.

For each of the 252 studies (six populations, seven cases, two assignment rules, three outcomes) report performance of the original text model with each of the following additions or none. Use a constant arm model as a reference. Retain the identical factual-only treatment estimator. Analyze the constant-effect condition separately. Include ATE error, arm errors, calibration and within-study variation recovered alongside CATE error.

1. The prior PFN text reader with amounts, trained with 21,396 historical patients and projected onto 80 coordinates at penalty .15.
2. Per-channel levels and slopes from text, as previously measured.
3. Random-coefficient features from text.
4. The historical neural reader of structured series.
5. Random-coefficient features from structured series.
6. Both structured series representations.

Learning the type of a measurement through co-occurrence assumes historical access to paired modalities. Only this training step uses paired examples for the text features. The neural readers with trial supervision used factual historical outcomes generated from a more limited collection of patient characteristics. Switching to new outcomes defined from raw paths is intentionally challenging for them. The number of coordinates varies between approaches. This comparison cannot separate an effect of dimensionality from the choice of representation.

As a separate diagnostic after treatment estimation, fit a ridge regression from each representation to every channel summary. Use standardized context features and a penalty of .03 times the context count. Evaluate squared errors on new patients relative to the errors from predicting the context averages. The treatment model receives no information from this diagnostic. It measures how much information a linear decoder can recover **when given the identity and labels of each quantity**. Even excellent decoding would leave the problem of discovering the relevant interaction from factual treatment data.

## Reproduction

~~~bash
w=lab/reader_work
out=$w/pathway
python -m scripts.estimator_lab.path_inputs "$cache" "$out/inputs" {0..5}
run=(python -m scripts.estimator_lab.path_panel "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report "$out/summary"
~~~

The [raw-path simulator](../scripts/estimator_lab/path_study.py) averages same-day observations independently of the [reader](../oci/representation_lab/random_curves.py). The [evaluation](../scripts/estimator_lab/path_panel.py) records the hashes of all arrays, the treatment model and the scoring code before drawing outcomes. A pair of [tests for the representation](../tests/test_random_curves.py) and [study design](../tests/test_path_trial.py) covers transformations of units, event order, coincident observations, query isolation, observed-only inputs and common query means across the assignment rules.

As in the reserved protocol, report any study for which an arm lacks adequate support at the survival horizon. The code sets all methods aside for that study. One path of each type is drawn per population with the two assignments using the same outcome model and the same hidden uniform draws. Three populations receive smaller effects and three larger for each mechanism, alternating between mechanisms. The resulting comparison is exploratory. Its 252 conditions do not represent 252 independent patient samples.

## Can the measurement types themselves be learned from prose alone?

The previous extraction learns from agreement with a second record. Here we ask how far **historical text and the actual numbers in it** can get us on their own. The task is to predict the distribution of a missing number given the surrounding text. A passage describing a blood count might support a quite different range of values from one about weight. If the distributions differ across measurements, predicting the values should teach the network something about measurement identity.

Suppose $K$ is an unobserved type, $C$ is the language surrounding a masked value, and $B$ is a bin containing that value. Cross-entropy for the missing bin has conditional expectation $H(B\mid C=c) + \mathrm{KL}\{p(\cdot\mid c)\Vert f(\cdot\mid c)\}$. At the population optimum the predictor $f$ recovers the conditional probabilities on contexts with support. If the type is determined by the text, and $B$ is independent of $C$ given $K$, then each type has a single such distribution. Types with distinct distributions can be separated.

Both conditions can fail. An abbreviated term can be ambiguous. Words such as “high” change the expected number even within one lab type. Two different scores can both take values from zero through ten. A successful missing-number task therefore need not yield useful clinical measurements. This is a reason to test the approach on new patients and on treatment prediction.

### Training and comparison

Use every 24th block of 64 historical patients in each of the 21 populations, retaining the established training and validation split. Sample at most 1,024 mentions per person. Historical values determine at most 256 bins by empirical quantiles, keeping ties together. The [network](../oci/representation_lab/amount_identity.py) sees a frozen 384-dimensional TinyOncBERT state at a masked number. It has two 192-unit hidden layers and a softmax output. Select the best of 14 epochs by log loss on different people. The historical training code reads no structured series, treatments or outcomes.

Fit each of three dictionaries with 128 centers to the same sample of 131,072 training mentions. Use cosine similarity to the closest center and the same initialization indices for all. The [input representations](../scripts/estimator_lab/amount_read.py) are

* **Words** uses the normalized context vector alone.
* **Distribution** uses the square roots of the fitted bin probabilities. Their inner product equals one minus the squared Hellinger distance.
* **Both** takes the mean of the two similarities. This protects against measurements occupying similar numerical ranges and is the primary combined proposal.

The number itself is excluded when choosing a type. After choosing a type, use the original value and date to estimate a trajectory with the same random-coefficient model as above. Each reader chooses its own 32 or fewer channels by observed coverage in the study. This is an unsupervised way to learn the numeric branch. As before, the original 144-dimensional note representation and treatment estimator that receive these features have had historical outcome supervision.

### What counts as recognizing a measurement?

Only after saving all feature matrices for a site, compare the assignments to a reference list of channels from the earlier paired study. Keep mentions matching exactly one channel by patient, day and amount. For this diagnostic alone, let each slot take the name of its most frequent match among the 4,096 context patients and count correct labels on matched mentions among the 512 new patients. A context slot without a match receives no credit. This assesses matched numbers. It cannot measure precision among unmatched mentions. Also report how often a slot on a single patient-day holds more than one distinct number, using all mentions, and the fraction of matched mentions covered by the chosen curves. Real same-day repeats can lead to disagreement even with a correct type. No code assignment from this diagnostic enters the estimator.

### Comparing the learned dictionaries with the other readers

Estimate treatment responses on all seven raw-series conditions above. Verify the identity of treatments, outcomes and targets from the first study. Add a version with the 64 local directions learned from [recurring language](pfn_unlabeled_words_2026-12-19.md) in place of the trial-trained history reader. This last representation has no historical treatment outcome supervision. Its downstream treatment estimator still has supervision from different historical studies.

Repeat with the same four representations on the five more familiar development mechanisms in the [earlier numeric study](pfn_numeric_transfer_2026-12-19.md). Include the curves from paired measurement types there for comparison. Age, performance status, cancer characteristics and care patterns can all matter in those cases. Measurements that improve the raw path predictions could be much less useful there.

~~~bash
w=lab/reader_work
d=$w/discovered
python -m scripts.estimator_lab.amount_fit "$cache" "$d"
python -m scripts.estimator_lab.amount_read "$cache" "$d" {0..5} --audit
views=(view_large+view_bins_{word,density,joint} view_unlabeled_phrase+view_bins_joint view_large+view_temporal)
clinical=(python -m scripts.estimator_lab.reader_panel "$d/dev" {0..5} --views "${views[@]}")
"${clinical[@]}" --paths "$d/values/develop" "$w"/{foreground/develop,recorded/develop,pathway/inputs}
"${clinical[@]}" --report "$d/summary"
~~~

The [historical fit](../scripts/estimator_lab/amount_fit.py) used 2,773,541 mentions from a sample of 3,691 training patients and evaluated 330,125 mentions from a sample of 450 validation patients. The procedure found 147 bins after accounting for ties. Among validation mentions an unconditional frequency model gave an average negative log likelihood of 4.655 nats per number. With the masked text as input, this fell to 1.103. All 128 centers received training examples in each version. The [paired comparison](../scripts/estimator_lab/amount_assess.py) uses separate cases for treatment prediction.

### Measurement accuracy and what gets through the bottleneck

In the six cohorts, 1,080,272 of 2,425,392 query mentions matched one reference type by patient, date and amount. A coincidental match is possible. Accuracy is conditional on having this match. The last two columns concern only the slots passed to the treatment estimator. All six cohorts had 32 retained types for each approach.

| Grouping by | Correct among matches | Range across sites | Multiple values on the same patient-day | Matches reaching selected slots | Accuracy in those slots |
|---|---:|---:|---:|---:|---:|
| Words | 77.75% | 77.19–78.03% | 9.48% | 41.08% | 72.61% |
| Predicted distribution | 90.15% | 89.02–90.97% | 4.59% | 69.80% | 88.78% |
| Both | 94.02% | 92.60–94.80% | 2.84% | 39.19% | 90.04% |

The same-day figure is the fraction of occupied patient, day and inferred-type combinations with at least two distinct numbers, including unmatched mentions. Supplying the predicted distributions clearly helped organize the measurements. However, the grouping with the highest apparent accuracy passed only 423,315 matched mentions to the final set of curves, compared with 753,987 for the distribution alone. A single underlying channel may be split across several styles of wording. More precise groups can also compete with recurring, less informative quantities for the available columns. Treatment prediction is the more consequential comparison.

## Can the same 32 trajectories preserve more information?

A single measurement might be recorded in two phrases and assigned two inferred types. Either could be too rare for a stable trajectory by itself. We therefore tried organizing and selecting the types by their ability to predict numbers on other days. This is a follow-up to the preceding coverage check. Its score uses only numbers and dates in the notes.

1. Start with the 128 combined centers. For each, take its coordinates in the square-root probability space, square and normalize. Build a hierarchy with Ward's method in the space of square-root probabilities. A parent proposes recording its two child groups as one measurement. At a patient visit the group uses the average of the amounts in its constituent slots, counting each distinct slot once per day.
2. Set aside one quarter of the 4,096 context patients. On the others fit the previous random-coefficient model for each eligible group. Require at least four observed dates in at least 12% of these fitting patients. Individual measurements need 64 patient-day readings and nonzero variability after winsorizing the outer 1% in each tail to contribute to the validation score.
3. In a held-out person, predict the value on a given day from all the other dates in the same group. Compare with using the mean in the **original fine slot** estimated from the fitting people. Score the reduction in squared error summed over fine slots and days. Standardize and limit both predictions and observed amounts to six standard deviations using that original slot's fitted scale.
4. Choose a set of groups with the highest total score using at most 32 groups, so that a fine slot appears in at most one. Refit each chosen trajectory on all context patients. Apply to the new histories without changing the grouping, and then audit against paired measurements.

One calculation makes the leave-day-out score tractable. For fixed model parameters, use the diagonal leverage $h_j=B_j C_i B_j^T/v$ for date $j$. Its estimated value using the other dates is $(B_j u_i-h_j y_j)/(1-h_j)$ in standardized units. This follows by removing one rank-one term from the posterior precision matrix. Holding out the entire date prevents a repeated mention in the same visit from directly revealing the answer.

There is also an exact solution to the grouping problem for this hierarchy. If $F_g(k)$ is the best score obtainable under node $g$ with $k$ slots, compare taking the node itself, taking nothing, and all sums of scores from its children subject to the total budget. Each feasible selection has one of those forms. The [implementation](../oci/representation_lab/path_dictionary.py) keeps the maximizing selection for each subtree and budget. The calculation does not guarantee that the hierarchy is optimal, or that improved prediction of a number makes that number important for treatment. The [tests](../tests/test_path_dictionary.py) compare with exhaustive enumeration and direct refitting, and check query isolation.

~~~bash
d=lab/reader_work/tree
run=(python -m scripts.estimator_lab.dictionary_paths "$cache" "$d" {0..5})
"${run[@]}"
"${run[@]}" --check
clinical=(python -m scripts.estimator_lab.reader_panel "$d/dev" {0..5} --views view_large+view_cut)
"${clinical[@]}" --paths "$w/recorded/develop" "$d/values/develop"
"${clinical[@]}" --report "$d/summary"

# Score all learned dictionaries together on the new raw-series tasks.
raw=(python -m scripts.estimator_lab.amount_assess "$w/discovered")
key=$("${raw[@]}")
"${raw[@]}" --frozen "$key" --indices {0..5}
"${raw[@]}" --frozen "$key" --report "$w/discovered/paired"
~~~

**Result of the measurement check.** This procedure retained 903,973 of the 1,080,272 matched mentions (83.68%). The original 32 groups retained 39.19%. Among retained matches, 865,313 (95.72%) decoded to the right type. This gives 80.10% of all matches both retained and correctly decoded. Retention ranged from 82.4% to 87.5% across sites. Same-day disagreements among the selected patient-day groups occurred in 4.02% of occupied cells. This last figure has a different denominator from the table covering all 128 original groups.

The procedure used a total of 54–56 of the fine types at each site, with 13 or 14 of the 32 chosen curves containing multiple types. Across cohorts its total score for predicting held-out dates was 22.1% higher than choosing 32 individual fine types by the same score. This comparison uses the dates that chose the groups, so it favors the more flexible method. In contrast, the type check used patients excluded from selection. Matched mentions can repeat within patient. Counts of mentions overstate the number of independent observations.

## Treatment effects on the original development cases

We also ran the five extraction strategies on the 90 standard development conditions. These use the original clinical table to define effects. The names below describe what was **added to** the same 144 text features. All are computed from text and dates in the study. The historical pairing method used separate measurements to train a classifier in other patients. Each cell gives CATE / ATE / combined arm RMSE.

| Additional trajectories | Binary | Continuous | Restricted time |
|---|---|---|---|
| None | 7.00 / 2.00 / 10.22 | .228 / .063 / .464 | 7.56 / 1.64 / 9.09 |
| Group by words | 6.90 / 2.08 / 10.12 | .227 / .062 / .442 | 7.61 / 1.60 / 8.91 |
| Group by predicted distribution | 7.52 / 2.04 / 10.32 | .233 / .061 / .450 | 8.07 / 1.67 / 9.13 |
| Group by both | 7.54 / 2.08 / 10.37 | .258 / .066 / .466 | 8.51 / 1.78 / 9.27 |
| Merge fine groups using held-out dates | 7.09 / 2.14 / 10.25 | .230 / .065 / .454 | 7.66 / 1.78 / 9.03 |
| Train on historical pairs | 6.95 / 2.06 / 9.90 | .221 / .060 / .430 | 7.34 / 1.57 / 8.66 |

A more complete and accurate grouping of matched mentions helped compared with the original joint grouping. It still slightly worsened treatment-effect error relative to the existing text model on all three endpoints. Training with historical pairs gave the lowest arm error on these cases and lowered continuous and RMST treatment-effect error. Binary ATE error increased somewhat. For comparison, equipping the same text model with a learned representation of separate numerical records yielded CATE errors of 6.74, .222 and 7.30.

One further check removed historical outcome supervision from the entire representation by replacing the large reader with 64 local word features and keeping the joint grouping. CATE errors were 8.03, .299 and 9.99. This isolates a particularly challenging configuration. Other choices for [learning from clinical text without treatment labels](pfn_learning_without_trials_2026-12-20.md) also deserve examination.

## When changes in real-valued measurements drive treatment benefit

In all 252 conditions, both arms had support through the requested follow-up horizon where applicable. Each population supplied 4,096 context patients and 512 prediction patients. Six populations, seven mechanisms and two assignment policies give 84 conditions per endpoint. Each endpoint uses the same clinical histories. Six independent patient samples are the more informative count for assessing stability across populations.

**The fitted trajectories convey information that is easy to lose when encoding a whole chart.** From the notes alone, fitting curves after learning types in historical pairs reduced all three errors in all 18 cancer-by-endpoint comparisons. It improved arm 0 calibration in 16 and arm 1 calibration in 12. The largest ATE improvement was in studies with confounding. Under covariate-dependent assignment, the binary ATE error fell from 3.92 to 2.90, continuous from .303 to .149 and restricted time from 4.13 to 2.46. Under random assignment the corresponding changes were 1.42 to 1.48, .046 to .037 and 1.15 to 1.09. Better measurement of shared causes can matter even when forecasting the average effect.

### Errors and personalization

Errors are root mean squared errors in percentage points for binary risks, simulation noise units for continuous responses and percentage points of the horizon for restricted mean survival time (RMST). Arm error averages squared error over both arms before taking the root. Cal 0 and Cal 1 measure error of average predictions in up to ten groups within each arm. Gain compares centered effect predictions against assigning everyone the same effect. It can be negative. None of the estimators sees the channel used to generate a study or the true arm means.

| Outcome | Inputs | CATE | ATE | Arm | Cal 0 | Cal 1 | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Arm means | 7.80 | 3.50 | 11.63 | 2.21 | 1.99 | 0.0% |
|  | Notes | 7.37 | 2.95 | 10.57 | 2.76 | 2.61 | 5.9% |
|  | Add trial PFN | 7.23 | 2.98 | 10.50 | 2.82 | 2.64 | 10.6% |
|  | Add numeric summaries | 6.83 | 2.49 | 9.11 | 2.53 | 2.44 | 16.5% |
|  | Add curves from text | 6.42 | 2.30 | 8.82 | 2.58 | 2.46 | 25.9% |
|  | Add series reader | 7.18 | 2.96 | 10.44 | 2.81 | 2.67 | 11.7% |
|  | Add curves from series | 6.46 | 2.26 | 8.75 | 2.58 | 2.48 | 24.6% |
|  | Add both series readers | 6.46 | 2.32 | 8.81 | 2.60 | 2.49 | 25.0% |
| Continuous | Arm means | .522 | .324 | 1.027 | .189 | .168 | 0.0% |
|  | Notes | .443 | .217 | .884 | .197 | .181 | 10.5% |
|  | Add trial PFN | .442 | .222 | .878 | .196 | .179 | 12.5% |
|  | Add numeric summaries | .383 | .116 | .720 | .142 | .139 | 20.4% |
|  | Add curves from text | .339 | .109 | .648 | .135 | .130 | 38.4% |
|  | Add series reader | .441 | .219 | .870 | .193 | .174 | 12.6% |
|  | Add curves from series | .331 | .093 | .636 | .132 | .127 | 39.5% |
|  | Add both series readers | .331 | .095 | .641 | .127 | .125 | 39.9% |
| RMST | Arm means | 7.46 | 3.34 | 11.73 | 2.09 | 1.83 | 0.0% |
|  | Notes | 7.20 | 3.03 | 10.57 | 2.64 | 2.38 | 4.3% |
|  | Add trial PFN | 7.15 | 3.01 | 10.52 | 2.64 | 2.38 | 5.6% |
|  | Add numeric summaries | 6.41 | 2.22 | 8.95 | 2.32 | 2.32 | 18.7% |
|  | Add curves from text | 5.89 | 1.90 | 8.40 | 2.34 | 2.32 | 30.1% |
|  | Add series reader | 7.12 | 2.98 | 10.49 | 2.67 | 2.45 | 5.9% |
|  | Add curves from series | 5.87 | 1.95 | 8.31 | 2.37 | 2.43 | 31.0% |
|  | Add both series readers | 5.83 | 1.89 | 8.36 | 2.38 | 2.42 | 31.6% |

The comparison with separate measurements helps locate the limitation. Giving the same treatment estimator direct access to trajectories from the records produced similar results. This agreement may depend on the high correspondence between the two synthetic streams. The record writer and the underlying measurements share a source. A real laboratory feed or a clinic using different notation may produce larger gaps.

### What survived the encoder?

Average held-patient $R^2$ for reconstructing time summaries, giving each population equal weight. The decoder has access to the true measured summary for context patients. It is a separate diagnostic. The treatment estimator never uses the decoder.

| Reader | Recent level | Change | Bend | Fluctuation |
|---|---:|---:|---:|---:|
| Notes | 0.452 | 0.110 | 0.003 | 0.212 |
| Add trial PFN | 0.472 | 0.125 | 0.005 | 0.216 |
| Add numeric summaries | 0.740 | 0.476 | 0.042 | 0.244 |
| Merged groups | 0.740 | 0.475 | 0.232 | 0.464 |
| Historical pairs | 0.779 | 0.565 | 0.322 | 0.559 |
| Separate measurements | 0.790 | 0.570 | 0.348 | 0.607 |
| Add series reader | 0.504 | 0.146 | 0.019 | 0.232 |

The PFN improved prediction of benefit driven by a recent level. In binary studies of that type, gain rose from 31% to 52%. When benefit depended on a change over time, the corresponding gains were −0.5% for both. The fitted curves from notes reached 70% and 13%, respectively. In continuous studies where the modifier was a bend, those curves raised gain from 2% to 33%.

With the product of change in one measurement and fluctuations in another, the text trajectories recovered **22%, 26% and 20%** of the patient variation for binary, continuous and RMST outcomes. On the three-way threshold product they recovered **−0.8%, −0.1% and −1.0%**. Even direct access to the structured curves gave −0.8%, approximately 0% and −0.9%. This comparison still includes imperfect estimation of the three constituent time summaries. It cannot isolate the remaining penalty from identifying and fitting the interaction.

When the treatment benefit really was constant, the model sometimes invented differences. The root mean squared within-study standard deviations of predicted benefit rose from 1.16 to 1.36 binary percentage points, .017 to .026 continuous units and .46 to .64 percentage points of the horizon when the text trajectories were added.

### Can prose supply its own grouping of numbers?

These rows use the same 252 conditions. Except for the last row of each outcome, retain the original learned 144 text features. The final row uses 64 local word features and joint grouping, omitting historical treatment response training from the representation. The downstream estimator is shared.

| Outcome | Added trajectories | CATE | ATE | Arm | Gain |
|---|---|---:|---:|---:|---:|
| Binary | Notes | 7.37 | 2.95 | 10.57 | 5.9% |
|  | Group by words | 7.18 | 2.85 | 10.36 | 10.5% |
|  | Predicted amounts | 7.01 | 2.94 | 9.79 | 16.4% |
|  | Joint groups | 7.06 | 2.85 | 10.09 | 14.0% |
|  | Merged groups | 6.69 | 2.60 | 9.14 | 21.5% |
|  | Historical pairs | 6.42 | 2.30 | 8.82 | 25.9% |
|  | Local language and joint groups | 7.22 | 2.83 | 10.55 | 8.9% |
| Continuous | Notes | .443 | .217 | .884 | 10.5% |
|  | Group by words | .427 | .203 | .853 | 15.2% |
|  | Predicted amounts | .408 | .185 | .797 | 20.8% |
|  | Joint groups | .419 | .186 | .838 | 15.4% |
|  | Merged groups | .363 | .123 | .696 | 30.0% |
|  | Historical pairs | .339 | .109 | .648 | 38.4% |
|  | Local language and joint groups | .449 | .225 | .888 | 9.9% |
| RMST | Notes | 7.20 | 3.03 | 10.57 | 4.3% |
|  | Group by words | 7.08 | 3.01 | 10.29 | 7.7% |
|  | Predicted amounts | 6.69 | 2.43 | 9.72 | 12.7% |
|  | Joint groups | 6.84 | 2.60 | 10.06 | 10.0% |
|  | Merged groups | 6.27 | 2.04 | 8.84 | 21.1% |
|  | Historical pairs | 5.89 | 1.90 | 8.40 | 30.1% |
|  | Local language and joint groups | 6.97 | 2.67 | 10.48 | 7.0% |

Merging fine groups using their ability to predict amounts on held-out dates reduced CATE and arm error in 17 and 18 of the 18 comparisons with notes, respectively. It recovered less effect variation than learning from historical pairs. The difference between these results and the original development cases motivates the [cross-cohort comparison](pfn_transporting_curves_2026-12-20.md) using one common strategy regardless of the mechanism.
