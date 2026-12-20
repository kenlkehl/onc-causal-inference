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
