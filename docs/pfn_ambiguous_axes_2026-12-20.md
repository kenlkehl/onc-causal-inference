# Learning an interaction when two measurements are indistinguishable from historical data

December 20, 2026 · A study of randomized binary outcomes in simulation

A neural encoder may spread two clinical measurements across the same set of coordinates. Suppose the dispersion of the first measurement varies between populations. If the second one's dispersion varies differently, these changes can help the reader learn the directions that correspond to the measurements. In a [simulation with 32 Gaussian measurements](pfn_population_variation_2026-12-20.md), this was enough for a treatment study of 20,000 patients to recover about two thirds of the variation in benefit. If measurements came in pairs with matching variance profiles that fell to 5%.

The treatment study itself supplies more information. Suppose the first measurement changes a patient's response while the second one is irrelevant. The response can help locate the first measurement **within a two-dimensional plane**, provided we are willing to test directions inside that plane.

## Identifying the remaining ambiguity

Consider centered, independent Gaussian characteristics, with a common invertible linear encoder. Scale their variances to one in the historical population, giving each site equal weight. The [variance calculation](pfn_population_variation_2026-12-20.md#an-identification-result-for-an-idealized-case) tells us which rotations of the recovered coordinates are still compatible with the population data. Any two original factors with identical variance profiles can be rotated through an arbitrary angle without changing the distribution of any of the historical observations. This ambiguity remains even with infinite historical data.

Let $x,y$ be the two axes of such a plane. A candidate measurement at angle $\theta$ is $x\cos(\theta)+y\sin(\theta)$. Its partner must be $y\cos(\theta)-x\sin(\theta)$. For a sign threshold and unknown coefficient, swapping the two measurements or reversing signs leaves the model family unchanged. Hence we only need the first quarter turn, $0\le\theta<\pi/2$. With independent normal coordinates, two directions separated by $\phi$ radians differ in sign with probability $\phi/\pi$. That follows because the angle of a random point in the plane is uniform.

Testing $q$ evenly spaced rotations places the closest measurement at most $\pi/(4q)$ radians away. At $q=4$ this bounds sign disagreement by 6.25% under ideal conditions. More generally, if approximations in three *different* planes have independent sign error probabilities $p_1,p_2,p_3$, the expected product of the true and reconstructed signs is $\prod_j(1-2p_j)$. At 6.25% error per factor this is .670. A well-calibrated rescaling of that one product can then explain about 45% of the variation in the true product. This illustrative calculation assumes we have chosen the closest axes correctly. Learning them from noisy treatment responses can be much harder.

## What the treatment estimator is allowed to know

1. Use the historical patient vectors and site identities to orient the coordinates. For each pair, compute within-site variances $a_g,b_g$ of the estimated projections. Calculate
   $$
   L=\sum_g(n_g-1)\left[2\log((a_g+b_g)/2)-\log a_g-\log b_g\right].
   $$
   This compares Gaussian fits with a common variance and with two separate variances per site. Join two directions if the difference is below the .999 quantile of a chi-square variable with $G-1$ degrees of freedom. The quantile sets a scale. Estimated rotations, shared whitening and multiple comparisons complicate formal inference.
2. Adjust only pairs isolated in this graph. Leave a group of three or more unresolved directions unchanged. The algorithm receives no true pair labels or interaction indices.
3. Use the same [working likelihood](../oci/representation_lab/guided.py) as in the original trial. Fit an intercept for each arm. Consider a possible treatment contrast correction using products of one, two or three distinct coordinates with weights .25, .40 and .35. Mix a clipped continuous search and a sign search in equal proportions. Include a large prior weight for no correction. For the sign search integrate over rotations of each detected plane. Compute thresholds at the study medians and apply them unchanged to new patients.
4. Retain the original method as a control. Also compare with the same number of planes after randomly shuffling the estimated coordinate indices. This last procedure tests whether it matters *which* directions are ambiguous. The direct-measurement benchmark receives the original characteristics and uses the unmodified treatment search.

### Keeping the prior probability of a triple fixed

Choose $k$ coordinate indices uniformly among all $\binom{d}{k}$ subsets and then choose an orientation independently for each plane. Only the orientations for the planes in that product matter. With $b$ such planes, each valid assignment therefore has prior mass $1/(\binom{d}{k}q^b)$. A product involving both members of the same plane must use the same angle for both. A product cannot use two versions of the same axis. The [implementation](../oci/representation_lab/ambiguity.py) computes all the allowed products in blocks and combines them by their working likelihoods. It never enumerates the orientations of the entire embedding. [Tests](../tests/test_ambiguous_axes.py) compare it to averaging over the full grid on small examples, including interactions containing two directions from the same plane.

## Comparison

The first 16 draws replay the tied-profile scenario in the preceding study. Check agreement with the archived fixed and measured fits before comparing the new models. The primary replay question is the change in the squared error of the centered treatment differences at 20,000 context patients and a five-point difference in either direction. Also examine a 5,000-patient subset, larger and smaller effects and exact nulls.

Use 24 additional populations with the same encoder conditions, variable treatment frequency, varying prognosis and new responses. Each trial is randomized. The new questions cover zero effects, a common effect, the product of three signs with a magnitude of five points and two further interaction forms. One uses three thresholds shifted from zero and the other uses smooth hyperbolic tangent functions. For the common, shifted and smooth cases the coefficient has a random sign and a magnitude between .04 and .165. Studies within each draw share patients and random numbers. The two sizes use the same 2,048 new patients. Only the evaluator uses the true responses under each treatment.

The focus here is discovery of treatment differences. The common level of the predicted outcomes is a constant within each trial. That choice omits variation in prognosis in the additional populations. These comparisons cannot establish patient-level risk calibration or suitability for observational studies.

~~~bash
d=lab/reader_work/ambiguity
python -m scripts.estimator_lab.ambiguity_study "$d" {0..39}
python -m scripts.estimator_lab.ambiguity_study "$d" --report "$d/summary"
~~~

## Results

**The historical data located useful pairs, and the treatment study could partly resolve which directions mattered.** In the eight balanced trials with a five-point effect at 20,000 patients, the recovery of treatment variation rose from 3.0% to **39.5%**. Random pairing gave 2.8%. In the same units, directly observed measurements gave 95.5%. CATE error fell from 4.99 to 3.96 points, compared with 1.30 with direct measurements. ATE error moved very little, from .78 to .76.

Across the full experiment the algorithm identified 15.95 isolated pairs per population, on average. The randomly permuted grouping had .68 pairs in common with that selection. These counts describe the estimated directions. They do not use a diagnostic match to the latent factors.

The table includes the eight other replay populations and the fresh simulations. It gives the percentage of within-trial variation recovered at 20,000 patients. The last column counts draws with lower squared error for personalized benefit than the fixed axes, after centering.

| Study and effect | Fixed axes | Random pairing | Learned pairing | Measured | Wins |
|---|---:|---:|---:|---:|---:|
| Replay, 2.5 points | 0.0% | 0.0% | −0.1% | 3.1% | 5 of 16 |
| Replay, 5 points | 4.9% | 4.5% | 35.8% | 94.8% | 15 of 16 |
| Replay, 10 points | 16.4% | 18.3% | 58.7% | 96.5% | 16 of 16 |
| New, 5 points | 3.4% | 0.4% | 14.2% | 87.2% | 21 of 24 |
| New, shifted thresholds | 6.6% | 6.9% | 13.4% | 17.7% | 23 of 24 |
| New, smooth | 9.3% | 9.1% | 19.9% | 46.4% | 15 of 24 |

At 5,000 patients the paired model recovered 17% of the variation in the strongest replay condition but very little else. The gains did not exceed 1.2% in any of the new 5,000-patient conditions. With exactly zero effect the model predicted spurious variation with standard deviation .06 points across the additional 20,000-patient studies and .12 points at 5,000. Even in the replay the 20,000-patient spread more than doubled from .04 to .10 points for the null after accounting for rotation uncertainty.

The 1,472 scored predictions are four methods on 368 conditions sharing 40 sets of patients. Each original control was verified against its earlier score. The calculation shows that an arbitrary choice within each unresolved plane can be costly in this setting. It does not address arbitrary mixing across a large set of indistinguishable variables. Different baseline risk, estimated directions and the particular patient samples all changed between the two studies. Their separate contributions to the smaller improvement are unresolved.
