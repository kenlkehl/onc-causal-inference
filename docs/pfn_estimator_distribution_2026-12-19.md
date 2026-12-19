# What the response estimator actually saw in training

The [treatment model](pfn_estimator_training_2026-12-18.md) learns how to combine study-specific regressions. Each training example is an entire simulated study. The [reader](pfn_estimator_note_reader_2026-12-18.md) has a separate fitting process on synthetic patient histories. The two parts can be evaluated together on new studies without providing a list of clinical measurements or their roles.

## Which studies reached the loss?

The [audit](../scripts/estimator_lab/distribution.py) regenerated the context and randomized observations for **22,528 studies**. It checked study identities, generator versions, endpoint, sample size, width, embedding size, treatment rates and the mean response against all 2,816 saved training blocks. It reconstructed the fitting and stopping split from the same seeds. The table counts studies, irrespective of the number of patients in each.

| Endpoint | Broad training | Limited support training | Fitting total | Used for stopping | Inadequate follow-up |
|---|---:|---:|---:|---:|---:|
| Binary | 5,475 | 2,018 | 7,493 | 1,591 | 0 |
| Continuous | 3,925 | 1,486 | 5,411 | 1,148 | 0 |
| Restricted survival time | 4,077 | 1,513 | 5,590 | 1,286 | 9 |
| Total | 13,477 | 5,017 | **18,494** | **4,025** | 9 |

For each study a separate sample of 1,536 patients supplied one response under independent, balanced randomization. For survival this group was followed to the study horizon. In the clinical context, follow-up could end much sooner. Nine studies lacked empirical follow-up support to the horizon in at least one arm and were excluded. Among the survival studies used for fitting, the median proportion censored early was 18.9%, with a 10th to 90th percentile range of 4.9% to 45.8%. The horizons ranged from 90 to 3,650 days. In 861 studies the horizon was five years.

## Did baseline risk and the treatment effect really vary?

Yes, at the level of study averages. The following values were measured from the randomized responses. The three entries in each cell are the **10th percentile, median and 90th percentile** across the studies actually used for fitting.

| Outcome | Control mean | Mean difference | Estimated between-study SD of the difference |
|---|---|---|---:|
| Binary | 14.8%, 46.3%, 81.4% | −10.0, 0.0, +10.0 percentage points | 8.2 points |
| Continuous | −74.84, −0.10, +74.37 in input units | −0.345, −0.001, +0.383 context SDs | 0.269 SDs |
| Survival | 30.8%, 62.1%, 86.3% of horizon | −11.9, 0.0, +12.5% of horizon | 10.1% of horizon |

For instance the first line describes control event rates in different studies. The mean differences are **within** each study. The simulated effects have both signs and are centered near zero. For continuous outcomes the control level can shift freely. The SD of the context response, used to put the contrast on a common scale, ranged from 0.136 to 15.766.

A randomized observed difference has sampling noise. For the last column we subtracted the mean estimated within-study variance of that difference from its observed across-study variance, truncated at zero, then took a square root. Arm-specific sample variances divided by the randomized arm sizes provide the noise estimate, on the same scale as the contrast. This is a check on the spread of average effects. It cannot determine which patients share the same effect or how accurately any patient can be ranked.

The [simulator](../scripts/estimator_lab/broad_data.py) draws the treatment contribution on its working scale. With probability 0.47 it uses a branch with probabilities 20%, 17% and 63% for zero, constant nonzero and a varying term. Otherwise the three probabilities are 20%, 20% and 60%. The planned mixture is therefore 20%, 18.59% and 61.41%. These probabilities describe how coefficients are drawn. Baseline risk can make the same log odds shift give different absolute benefits. The analogous issue occurs for survival. A varying term can also happen to be weak, missing from the record, or degenerate on a finite sample.

## Were the largest studies also the widest?

**No.** The model learned from studies containing 329 to 19,999 context patients. The median was close to 2,000 for all three endpoints. The median input width was 64. Some studies had 500 columns. The joint distribution below is more informative than the two ranges.

| Context size | Up to 32 inputs | 33–64 | 65–128 | 129–256 | 257–500 |
|---|---:|---:|---:|---:|---:|
| 500 or fewer | 7 | 12 | 23 | 26 | 38 |
| 501–1,000 | 374 | 503 | 524 | 386 | 812 |
| 1,001–2,000 | 1,611 | 1,659 | 1,347 | 622 | 1,265 |
| 2,001–5,000 | 1,917 | 1,936 | 1,401 | 441 | 891 |
| 5,001–10,000 | 820 | 713 | 496 | 108 | 208 |
| 10,001–20,000 | 173 | 141 | 40 | 0 | 0 |

The [500-dimensional embedding challenge](pfn_estimator_dense500_2026-12-19.md) and [study size comparison](pfn_estimator_study_size_2026-12-19.md) test the empty corner directly. Other limitations include synthetic styles of confounding and missingness. The smallest observed arm in fitting had 28 patients. The tenth percentile of smaller-arm size was about 62 to 66, depending on endpoint. A large context cannot establish that a particular patient has a plausible chance of receiving either treatment.

## How to verify this audit

Use the [rebuild procedure](pfn_estimator_rebuild_2026-12-19.md) through the two factual block loops. The first four commands below can run independently. The last validates the saved blocks and writes summary tables. No patient-level effects are needed.

~~~bash
for part in {0..3}
do
    python -m scripts.estimator_lab.distribution "$part"
done
python -m scripts.estimator_lab.distribution
~~~
