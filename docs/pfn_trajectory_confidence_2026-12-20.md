# Can a reader learn which histories it can reconstruct?

December 20, 2026 · Paired synthetic training records

Consider two people whose notes suggest a rising measurement. One has only two observations several months apart. The other has twelve observations that trace a steady increase. Even if the label “rising” is correct for both, the first history can support less confidence. That distinction may matter a great deal for [effects involving several traits](pfn_noisy_interactions_2026-12-20.md).

In the six development cohorts, the [numeric reader](pfn_cross_record_learning_2026-12-19.md) reported 8,983,141 distinct combinations of patient, type of measurement, date and value. Of these, **8,978,452 matched the paired record exactly**, 99.95%. This gives the wrong impression if taken alone. The same record contained 13,712,414 eligible entries, so the reader covered just 65.5%. The reference inventory includes the union of channels in the [matching experiment](pfn_imprecise_pairing_2026-12-20.md). Some entries need never have appeared in a note. This experiment asks how much of a separate record the model can recover from the text, including when the text is incomplete.

## Learning a distribution for each history

The [extractor](../scripts/estimator_lab/trajectory_mentions.py) reads the masked contextual embeddings at numbers in the text. A fixed classifier trained on nine historical cohorts picks the measurement type if its estimated probability is at least .80. For the selected measurements it takes the actual number and day. This threshold refers to the identity of a single reading. The new model addresses a different uncertainty, about the **whole measurement history** for a patient.

For each type of measurement with adequate support, arrange the values by day. Fit the reference distribution of measurements from the study's context patients alone. Use percentiles with ties split at the midpoint and convert them to normal scores, clipping the percentiles at .005 and .995. Represent the resulting sequence on 16 intervals of visit order and 16 intervals of elapsed time, with each value attached to the part of the course closest to that visit. The inputs include the dates on the visit grid, number of visits and measures of variability.

The paired record gives training targets without asking anyone to specify relevant measurements or patient outcomes. Summarize a history by the first six discrete cosine coefficients on the visit grid, its standard deviation there and the root mean squared change between consecutive measurements. Each target is its percentile in that measurement type's distribution. Compute percentiles separately for the text and the other record. Use histories with at least four distinct recorded days as reference targets. Fewer readings can still contribute as inputs. Omit a target if there is no variation from which to compute the percentile.

A [neural network](../oci/representation_lab/trajectory_posterior.py) with three hidden layers of 144 units estimates the probability of each of eight consecutive percentile intervals. The same network applies to every type of measurement. It receives no channel identity or cancer name. It fits both the logarithmic score on the correct interval and the squared errors of cumulative probabilities at the seven cutoffs. Both losses favor the actual conditional distribution of the target bins. The training examples with targets need to be representative for this to give calibrated probabilities in another population.

The [fit](../scripts/estimator_lab/trajectory_fit.py) uses 4,181 historical esophageal and 5,003 historical myeloma charts. Another 2,112 pancreatic charts choose the epoch by the same scoring rule. These three cohorts are independent of training the measurement classifier. Each historical patient contributes twice, once with the full extracted history and once after independently retaining half the dates in expectation. All measurements on a day share the same mask. The actual recorded partner is unchanged. Every chart stops by the treatment decision. No treatment response, causal equation, role label or simulator state enters this fit.

## Measuring confidence on additional patients

For each of six other cancers, fit the predictor's scales and choose measurement types using 4,096 patients' notes. [Save forecasts](../scripts/estimator_lab/trajectory_project.py) for the patients in the study and 512 others. Only the last 512 contribute to the following measurement checks. They were used in previous development experiments, so this analysis is exploratory.

For each coordinate estimate the chance of landing in the upper four bins. Code the true indicator as $Z=-1$ or $+1$, and write $S=2P(Z=+1\mid X)-1$ for the corresponding score given the observed history $X$. Compare four ways to predict this indicator.

* **Direct** takes the sign of the centered percentile computed on the observations extracted from text. Zero gives no directional prediction.
* **Hard** predicts whichever sign the network favors, with magnitude one.
* **Fixed confidence** uses the same sign. Its magnitude is the average confidence among context patients with that sign for this measurement and coordinate. If the context contains no such patient, use the mean absolute score of the coordinate.
* **Individual confidence** retains the network's full score for this patient.

The last two versions give a direct comparison of retaining or dropping the variation in confidence among patients whose predictions have the same direction. For a perfectly calibrated $S=E[Z\mid X]$, any alternative score $D(X)$ satisfies

$$
E[(Z-D)^2]-E[(Z-S)^2]=E[(S-D)^2].
$$

This follows by conditioning the cross term on $X$. It also explains why better estimates of direction alone cannot guarantee better squared error. Conversely, if the estimated probabilities are poor, using them may hurt.

[Check](../scripts/estimator_lab/trajectory_calibration.py) every single coordinate and 1,024 sample products at each of orders two and three, using distinct measurement types within a product. Multiply the signed predictions, then compare to the product of the actual signs. Multiplying conditional expectations would be exact under conditional independence of the signs given the observed information and correctly specified conditional means. Neither property is assumed for reporting error. The probe uses only cases in which all compared recorded labels are available. Repeated combinations use many of the same people. Report equal-weight averages over the six cancers and repeat the check after dropping additional dates from the input. This checks representation of the measurements alone.

## Test of treatment effect prediction

Use the [same 252 simulated studies](pfn_unseen_trajectories_2026-12-19.md) as for the comparison of history summaries. Each treatment estimator sees one factual assignment and outcome per context patient. The simulation can depend on localized values, change, bend, short-term variability, interactions or a common benefit. These laws were excluded from training the reader. The only inputs here are the unthinned notes, with the same 144 language features in every comparison.

Add eight coordinates per supported measurement in each of four ways. Compare the centered percentile computed directly on the notes, the hard sign, the signed probability score and the expected centered percentile from all eight bins. Use the [two-clock sequence model](pfn_sequence_recovery_2026-12-20.md) as an equal-width reference and the original four population curve summaries as a smaller reference. The [comparison](../scripts/estimator_lab/trajectory_studies.py) checks the same patients, channel list and simulated observations, and reruns the two-clock reference for the level questions. Require agreement with its earlier scores within $10^{-7}$. The key comparisons are the signed score versus the hard sign and the expected percentile versus the direct percentile. A useful representation should improve treatment estimates as well as reconstructions.

## How much of the independent record survived?

**Knowing when to be uncertain improved the recovery of combinations.** For all six cancers, keeping the individual confidence score reduced squared error compared with using the average confidence for each predicted sign. The finding held for single coordinates, pairs and triples in both versions of the input.

The following percentages give the reduction in squared error against predicting zero for the signed quantity. A negative percentage means the estimate was worse than abstaining. Each entry averages errors across the six cohorts before expressing the change as a percentage. The first row uses 3,072 distinct prediction patients and 648,608 measurable patient-coordinate combinations. Products and repeated measurements on those patients do not increase the number of independent patients.

| Input | Signs multiplied | Direct | Hard | Fixed confidence | Individual confidence |
|---|---:|---:|---:|---:|---:|
| Available notes | 1 | 72.2 | 69.9 | 72.1 | 75.1 |
| | 2 | 49.2 | 45.0 | 51.5 | 56.2 |
| | 3 | 30.9 | 25.0 | 36.6 | 42.2 |
| Half the dates kept on average | 1 | −20.4 | −15.6 | 21.7 | 26.9 |
| | 2 | −62.9 | −60.8 | 5.2 | 7.4 |
| | 3 | −80.3 | −80.5 | 1.4 | 1.7 |

For predicting the centered **continuous percentile** of a measurement summary, taking it directly from the extracted readings did about as well as the network on full notes, with 87.3% versus 87.1% reductions in squared error. On the thinned histories the values were 4.9% and 36.6%, with the network ahead in all six cancers. The network trained for 18 epochs and selected the last epoch on the separate pancreatic cohort.

The numerical probabilities still needed calibration. For products of three signs the slope of the true value on the soft prediction was 1.23 for the full record and .61 after thinning. The former predictions tended to be too close to zero and the latter too far from zero. In ten equal-width probability intervals, the root mean squared gap between predicted and observed frequencies on full records was 9.7 percentage points, about the same as for the fixed confidence predictions. It was 5.3 points after thinning, compared with 1.2 points for fixed confidence. Weak predictions concentrated near 50% can be well calibrated.

These combinations are drawn from the same measurement summaries used for historical pretraining. They tell us how well the reader can reconstruct a measurement under a defined comparison. The treatment search has to discover which features matter from one outcome per patient, and its relevant histories can differ from the summaries used here.

## Reproduction

Use the same note cache, paired data and historical tagger as in the [numeric pathway experiments](pfn_numeric_scale_2026-12-19.md). The treatment comparison needs the existing sequence experiment.

~~~bash
d=lab/reader_work/probability
python -m scripts.estimator_lab.trajectory_mentions "$cache" "$d/notes" {0..8}
python -m scripts.estimator_lab.trajectory_fit "$d"
python -m scripts.estimator_lab.trajectory_project "$d" --device cuda
run=(python -m scripts.estimator_lab.trajectory_studies "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
"${run[@]}" --frozen "$key" --report
python -m scripts.estimator_lab.trajectory_calibration "$d"
~~~

## What happened on treatment prediction?

**Confidence helped when the alternative was a yes-or-no classification. Keeping a continuous measure of the patient history helped more.** Soft signs reduced individual-effect and arm errors in all 18 cancer and outcome comparisons with hard decisions. Average-effect and calibration errors fell in 12 each. For a different question, using the network to predict the expected percentile instead of taking the percentile of the measured history, individual-effect error fell in eight and rose in ten.

There are 84 simulated studies per endpoint. Entries give root mean square errors, pooling both arms equally for the last two columns. Binary errors are percentage points, continuous errors are noise standard deviations and RMST errors are percentages of the follow-up horizon. The two-clock control reproduced its prior scores exactly in all 36 checks.

| Outcome | Added to the same 144 text features | CATE | ATE | Arms | Arm calibration |
|---|---|---:|---:|---:|---:|
| Binary | Four curve summaries | 6.42 | 2.30 | 8.82 | 2.52 |
| | Eight features from two clocks | 6.11 | 2.20 | 8.79 | 2.50 |
| | Hard signs | 6.57 | 2.22 | 9.35 | 2.64 |
| | Individual confidence | 6.31 | 2.13 | 8.98 | 2.56 |
| | Expected percentile | 5.97 | 1.98 | 8.22 | 2.26 |
| | Direct percentile | 5.97 | 2.04 | 8.19 | 2.22 |
| Continuous | Four curve summaries | .339 | .109 | .648 | .133 |
| | Eight features from two clocks | .314 | .109 | .620 | .129 |
| | Hard signs | .350 | .133 | .707 | .132 |
| | Individual confidence | .326 | .117 | .658 | .121 |
| | Expected percentile | .297 | .097 | .568 | .106 |
| | Direct percentile | .299 | .097 | .569 | .108 |
| RMST | Four curve summaries | 5.89 | 1.90 | 8.40 | 2.33 |
| | Eight features from two clocks | 5.74 | 1.98 | 8.27 | 2.43 |
| | Hard signs | 6.02 | 2.00 | 8.83 | 2.38 |
| | Individual confidence | 5.78 | 2.05 | 8.37 | 2.39 |
| | Expected percentile | 5.29 | 1.87 | 7.52 | 2.19 |
| | Direct percentile | 5.29 | 1.88 | 7.53 | 2.14 |

The direct percentiles improved CATE over four curve summaries in 17 of 18 comparisons, the mean effect in 14, both arms pooled in 18 and pooled calibration in 16. The reader reached very different conclusions depending on which histories mattered. With the direct percentiles the reductions in centered effect error for a level were 76%, 82% and 71%, and for two measurements interacting they were 42%, 51% and 41%. The corresponding figures for a three-way interaction were −.8%, −.2% and −1.0%. In the [separate randomized study](pfn_interactions_in_notes_2026-12-20.md) with effects that depended on precisely the **sign** of a summary, confidence scores had an advantage over expected ranks. No universal ordering of the representations follows.

The close results for the two continuous options on the available histories do not settle how to handle incomplete records. The earlier reconstruction result on thinned histories favors estimating the expected percentile. That result has yet to be demonstrated on treatment error in new populations with similarly incomplete histories.
