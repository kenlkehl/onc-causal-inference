# What if a measurement in a note has no exact match in the laboratory file?

December 20, 2026 · Historical supervision with incomplete records

A number can appear in text as a rounded quantity. The date of collection, the date the result is filed and the date the patient discusses it may differ. Some measurements in one system are missing from another. The [paired reader](pfn_cross_record_learning_2026-12-19.md) learned which numbers belong together by finding the same value for the same person on precisely the same date. This experiment asks whether the **surrounding words alone** can teach the reader what kind of number it has encountered if those exact coincidences disappear.

The target is modest. Identify related readings sufficiently well that the downstream estimator can follow a measurement over time. Any grouping of numbers is useful only if it preserves relevant information about the history. A predicted class does not certify that a statement describes a contemporaneous observation or that its units are correct.

## A difficulty with an ordinary matching window

Suppose a measurement of 1.0 is common. A document mentions "1" in many other settings. Even an irrelevant mention has a high probability of matching some reading in that channel near that day. Larger windows, more frequent testing and lower precision all increase the chance of an accidental match. We can estimate this background using the amount distribution in each channel, without telling the model which tests are common.

For a mention and one candidate channel, let $W$ be one if any linked reading lies within the allowed time and value window. Let $B$ denote the chance of an accidental match. We estimate $B$ by keeping the observed number $m$ of tests in the time window, then drawing a replacement value independently for each test from this channel's training distribution in the same historical cohort. If the fraction of that distribution inside the value window is $a$, then $B=1-(1-a)^m$. The code evaluates this probability analytically.

Write $r$ for the chance of a genuine, retained and sufficiently close match, conditional on the available information. Suppose the chance of an accidental match in the absence of a genuine one is $B$. Then

$$
E[W]=r+(1-r)B.
$$

For a proposed probability $q$ consider the loss

$$
L(q;W,B)=(1-B)q^2-2(W-B)q.
$$

Its expectation is $(1-B)(q-r)^2$ plus a term independent of $q$. It gives little weight to a channel where almost every patient has the same observation. We need no division by a small estimate of $1-B$. When $B=0$ it reduces to a squared error up to an additive constant. An uncorrected match would instead estimate the chance of any coincidence.

The reader sees the masked linguistic context, a smaller information set than the one used to calculate the training signals. The unconstrained minimizer is the average of $r$ weighted by $1-B$ given that context. The network imposes additional constraints, including competition between candidate channels. In this experiment $q$ is an evidence score. It cannot in general be read as the probability that the number is a true measurement. An observation can disappear from the administrative record even when the text is unequivocal.

A patient whose illness produces unusual numbers can have similar values documented for a long time. The patient's other results can be related as well. Both effects violate the independent replacement model. If the true accidental match rate is $b$ while the working model uses $B$, the unconstrained optimum shifts by $(1-r)(b-B)/(1-B)$ when $B<1$. The correction can therefore amplify problems near saturation. Patient-specific confounding and a change of units remain open problems.

## Test on synthetic records

Use the same historical sites, patient subsampling, fitting split and 384-dimensional masked number embeddings as the paired reader. Keep the first nine historical cohorts, use one block of 64 patients in four, and retain the existing split by patient for fitting and epoch selection. The simulation changes only the other system's copy of each measurement. The text always remains as written.

* Independently remove 25% of structured observations. For those remaining, move the recorded date earlier by zero to seven days, drawn uniformly. This models clinicians referring to recently collected measurements.
* Perturb the amount by a uniform fraction from −1.4% to 1.4% of its magnitude and round to three significant digits using the original order of magnitude. Use one as the scale if the original magnitude is smaller. A value of 103 can move by up to 1.442 before rounding to an integer. Negative values and zeros are permitted.
* Select up to 62 anonymous channels with variation and at least 250 patients in the altered training records. Patients used to select epochs are excluded from both selection and the reference distribution of amounts.

The [historical fits](../scripts/estimator_lab/window_training.py) use the same model, seed, optimizer and ten-epoch budget. The input is the embedding around a masked number. The output is a distribution over the selected channels and an unmatched category. The [loss](../oci/representation_lab/window_evidence.py) sums over all channels except the unmatched category. Select epochs by the same loss on separate historical patients under the matching observation scheme.

| Method | Records for training | How the targets are formed |
|---|---|---|
| Complete | Original | Exact agreement of date and amount |
| Exact | Altered | Exact agreement of date and amount |
| Window | Altered | Within seven days and 2% of the amount, with one as the minimum scale |
| Excess | Altered | The same window, with the accidental match adjustment above |

The two window widths cover the simulated error. This favorable choice isolates the effect of accidental matches. It would require independent checking in a new system. Exact and window matching both use the same loss with $B=0$. The clean control uses the same squared loss as the three new fits. The earlier [reference tagger](pfn_cross_record_learning_2026-12-19.md) used log loss over sets of compatible labels.

### An additional control for rare labels

A preliminary two-cohort check found exact agreement for only 1.7% of mentions in the altered training data. Even a correct channel classifier could give almost no scores above .50. To assess that possibility we also fit a **sparse match** control. Use the same exact coincidences in the altered data, the original log loss and the same optimization budget. Among the non-null probabilities, take the largest for each mention and estimate its 75th percentile on the historical epoch-selection set. Use this fixed threshold in development, even when the probability of no match is higher. This permits a model to act on rare evidence with low absolute scores. The control was added before the full fits.

### What counts as success

Freeze all five fitted readers before application to the six development cohorts. Require a top non-null probability of at least .50 for Complete, Exact, Window and Excess. Use the historical validation threshold above for the sparse control. The original tagger with its pre-existing .80 rule serves as an additional reference. If no channel qualifies to fit a curve, use the base text features alone.

Score the accuracy of grouping against the **original**, unmodified record. A correct extraction means that the channel, date, amount and person agree exactly in both sources. This reference can miss a real statement or count a chance match as correct. In the treatment study a new patient's structured observations remain unavailable to the reader. Estimate the same [longitudinal effects](pfn_unseen_trajectories_2026-12-19.md) from the same 4,096 context patients, 512 query patients and 144 text features, adding only the curves constructed from each classifier's decisions. Compare changes in both arms, mean effects, patient effects and calibration.

This design tests a noisy historical learning signal. It does not change the wording seen at prediction time. At that point the underlying clinical simulator still creates unusually regular histories. Gaps, reporting errors and uncertainty about which episode was described at deployment require separate data.

## Reproduction

Use the historical numeric cache and the development inputs prepared for the [trajectory experiment](pfn_unseen_trajectories_2026-12-19.md). Run the [feature extraction](../scripts/estimator_lab/window_inputs.py) only after all the classifiers have been fitted. Freeze the [treatment study](../scripts/estimator_lab/window_assess.py) after feature extraction. Use a single device setting for that study. The commands below use the CUDA solver. Independent groups of indices can be run in separate processes.

~~~bash
d=lab/reader_work/jitter
cache=/path/to/numeric_cache
fit=(python -m scripts.estimator_lab.window_training "$cache")
"${fit[@]}" "$d/noisy"
"${fit[@]}" "$d/intact" --complete
python -m scripts.estimator_lab.window_inputs "$cache" "$d" {0..5}
run=(python -m scripts.estimator_lab.window_assess "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~

[Automated checks](../tests/test_window_evidence.py) compare the window calculations with direct enumeration, verify the expected loss under known chance rates, and test the treatment inputs with missing and reordered observations. The development reader must reproduce the original extracted curves from the existing classifier before the new matrices are accepted.

## How much exact agreement survived?

The historical fit used 4,411 patients and a separate 530 for selecting epochs. The following are shares of all numbers in the notes that matched **at least one** channel in that patient's parallel record. A match can be accidental. These percentages measure the supervision available during training and say nothing by themselves about extraction accuracy.

| Structured record | Patient split | Numeric mentions | Exact match | Match in window | Multiple channels in window |
|---|---|---:|---:|---:|---:|
| Original | Fitting | 3,886,462 | 46.84% | 58.67% | 13.94% |
| Altered | Fitting | 3,886,462 | 1.96% | 51.88% | 12.87% |
| Original | Epoch selection | 452,185 | 47.30% | 58.82% | 13.73% |
| Altered | Epoch selection | 452,185 | 1.91% | 51.54% | 12.55% |

### Separating a change in eligibility from a change in the matching signal

Perturbing the amounts also introduced variability in formerly constant channels. All 38 categories selected using the original historical records remained eligible. Another 24 became eligible, filling the 62 slots. This can add accidental coincidences. When calculating event recall we use the same denominator for all methods in a given experiment, including categories the original classifier could never report.

We added a [fixed inventory sensitivity study](../scripts/estimator_lab/window_dictionary.py) after discovering this difference. Use the same 38 categories for every method. Retain exactly the same altered amounts, dates, word embeddings, missing data, validation patients and training budget. For this sensitivity study the list of eligible categories comes from the original historical training data. Its availability is an extra assumption. Refit all four altered readers. The [test](../tests/test_window_dictionary.py) verifies that restricting these historical targets agrees with recalculating all matches and background probabilities at the smaller width.

~~~bash
alt=lab/reader_work/jitter_common
python -m scripts.estimator_lab.window_dictionary "$cache" "$d" "$alt"
python -m scripts.estimator_lab.window_inputs "$cache" "$alt" {0..5}
run=(python -m scripts.estimator_lab.window_assess "$alt")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
~~~
