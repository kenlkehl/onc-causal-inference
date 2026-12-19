# Learning trajectories from asynchronous measurement series

The [predictor](../scripts/estimator_lab/README.md) accepts a list of notes, a table, timestamped vectors, or scalar measurements taken on unrelated schedules. These can be combined in the same study.

Suppose many patients have regular values of a certain laboratory measurement. Some patients show an early peak that gradually resolves. Others have their largest value shortly before treatment. The model should have a chance to learn the distinction even if nobody provides a label for a peak, defines how early it has to be or declares that this lab is a potential effect modifier.

## Patient record

Each key identifies one repeatedly measured quantity with consistent units across patients. A key can be an arbitrary identifier. Each pair gives a day relative to the treatment decision and a numeric value. Dates and measurements must be finite. Only pretreatment information belongs in the record.

~~~json
{"id":"x19","series":{"m7":[[-80,7.3],[-31,8.1],[-4,6.9]],"m12":[[-15,1.77]]}}
~~~

In Python, pass lists of these mappings as `series` and `query_series` to `Estimator.predict`. An empty mapping or `None` designates no measurements. Each key can follow a different schedule. Use `streams` for vectors whose coordinates arrive together. If numbers appear only in free text, see the [separate study of measurements discovered in notes](pfn_estimator_quantities_2026-12-19.md).

## How it works

The [implementation](../oci/estimator_lab/irregular.py) learns separately in the context patients for each new study. Treatment assignments, outcomes and new patients never enter this fit.

1. Collapse values on the same day to their mean. Keep the 24 channels with the widest patient coverage among channels present in at least eight people. Use the key to break ties. Ignore new channels that occur only in query patients.
2. Within each channel, learn up to six time intervals by dividing the observed dates at empirical quantiles. A patient's observations within an interval are averaged. Empty intervals remain missing.
3. Fit a working multivariate normal distribution to partially observed trajectories. For a patient with observed bins $O$ and missing bins $M$, the conditional mean is
   $$
   m_M + C_{MO} C_{OO}^{-1}(x_O-m_O).
   $$
   Update the population covariance using both these completed trajectories and the missing-component conditional covariance. Retain a small ridge of 2% of the average marginal variance in each update. Twelve expectation and maximization steps estimate the covariance between time intervals.
4. Project the completed trajectory onto the three leading directions, omitting directions whose variance is 3% or less of the largest. Keep separate summaries for visit count, recency, last value, minimum, maximum and change from the first to the last visit. Remove constant and exact duplicate columns on the context. A person with no values has a count of zero and missing measurement features.
5. Supply these features alongside any additional patient information to the [study estimator](pfn_estimator_training_2026-12-18.md). The learned directions and summary definitions are then fixed for every new patient.

A [construction test](../tests/test_estimator_irregular.py) hides about 40% of the dates of a six-visit, nonmonotone laboratory pattern. The first learned direction correlated above 0.94 in absolute value with the hidden amplitude on new patients in that example. This checks the implementation under a favorable low-rank model. It says little about treatment-effect accuracy.

Clinical documentation frequency may itself be associated with impending illness or treatment plans. The working completion model assumes patterns of missing measurements can be handled using what is observed. Its principal directions prioritize **variation**, which can miss small but important changes. The visit count and recency are available as predictors, but this approach does not resolve confounding from unobserved health. Rare measurements may be dropped entirely. Measurement units must already be harmonized.
