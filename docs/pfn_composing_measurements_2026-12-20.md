# How much of a three-way interaction survives the patient representation?

December 20, 2026 · Diagnostic using only pretreatment measurements

The [trajectory comparison](pfn_unseen_trajectories_2026-12-19.md) showed a large improvement in estimating benefit when recent levels, changes and fluctuations mattered. It recovered little when three thresholds all mattered together. One possible explanation is that the treatment model failed to find the three relevant variables. Another is that even a model told what to look for would find too little of the signal in its representation.

To distinguish these explanations, the [diagnostic](../scripts/estimator_lab/history_products.py) asks how well an independent analyst who can observe the underlying measurements in context patients can reconstruct relationships in new patients. We fit the same linear decoder of every eligible summary for every channel with a ridge penalty of .03 times the sample size. The decoder uses only the original 4,096 context patients with representations and pre-index measurement records, fit without treatment assignments, responses or selected effect formulas. We assess this information separately from treatment scoring. No decoder or selected variable enters any treatment fit.

## Which combinations count?

Consider two examples. A pair multiplies change in one measurement by fluctuation in a second. A triple combines the recent level of one measurement, change in another and bend in a third. For each factor in the triple we classify whether its summary exceeds a threshold, choosing the 35th, 50th or 65th percentile in the context. Standardize each indicator and multiply them together. Different thresholds can be chosen for each factor. Include every combination of thresholds and every ordered choice of distinct channels.

For the 512 query patients, center both the true and reconstructed values for each product separately. Pool their squared errors across products and patients. Report one minus this error divided by the error from assigning a constant, then average the six populations equally. Negative values mean that the reconstruction made things worse. Decoding named measurements gives this diagnostic an advantage over the treatment estimator. Failure of this particular decoder does not prove an upper bound on achievable accuracy.

## Averaging every combination

For three arrays, write $a_+$ for the sum of entries of $a$ and $(ab)_+$ for the sum of their elementwise product. The sum over all eligible triples is

$$\sum_{i,j,k\;\mathrm{distinct}}a_i b_j c_k=a_+ b_+ c_+-(ab)_+ c_+-(ac)_+ b_+-(bc)_+ a_+ +2 (abc)_+.$$

Subtracting the three types of channel collisions removes the cases of full agreement three times. Adding them back twice gives the required exclusions. To compute the expected product of a forecast and a measured value, first average their products over thresholds for each channel. To subtract a separate mean for each combination, also evaluate the expression on every pair of query patients and average.

We repeat the calculation with independent observations for different factors, keeping measured values and their reconstructions paired within each factor. This preserves the accuracy on single factors. If the components are independent with mean zero and their estimates are conditional expectations based on separate, independent measurement processes, the fraction recovered for a given product equals the product of the individual fractions. The actual calculations use the measured second moments and allow imperfect scaling and residual errors.

The [calculation](../scripts/estimator_lab/path_composition.py) avoids materializing all the cross-products. A [small exact test](../tests/test_path_composition.py) enumerates every channel and transformation choice and checks the four second moments directly. The [study tests](../tests/test_history_products.py) include an isolation check in which query measurements and the other patients' representations change.

~~~bash
python -m scripts.estimator_lab.history_products lab/reader_work/products
~~~

## Results

The curves gave useful information about pairs and preserved little of the three-way product. The original PFN strategy for injecting amounts helped recent levels. It remained weak at representing changes and bends.

| Added to the text features | Level | Change | Bend | Scatter | Change × scatter | Level above cut | Change above cut | Bend above cut | First two indicators together | All three together |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 45.2% | 11.0% | 0.3% | 21.3% | 3.2% | 31.4% | 7.2% | 0.4% | 2.2% | ≈0% |
| Small numeric PFN | 47.2% | 12.5% | 0.5% | 21.7% | 3.4% | 32.6% | 7.8% | 0.3% | 2.3% | -0.1% |
| Full numeric PFN | 48.1% | 12.8% | 0.6% | 21.9% | 3.5% | 33.3% | 8.2% | 0.4% | 2.6% | -0.1% |
| Grouping from prose | 74.0% | 47.5% | 23.2% | 46.4% | 21.2% | 48.6% | 29.1% | 13.6% | 13.5% | 1.0% |
| Curves from notes | 77.9% | 56.5% | 32.2% | 55.9% | 30.5% | 50.7% | 34.7% | 19.3% | 17.0% | 2.5% |
| Curves from records | 79.0% | 57.0% | 34.7% | 60.7% | 33.2% | 51.9% | 35.4% | 21.4% | 17.5% | 2.8% |

The two numeric PFNs use the historical trial training sets of two different sizes. The grouping from prose infers which numbers belong together from wording and held-out date predictions. The curves from notes learn this grouping using separate measurement records for historical patients. The last row supplies the actual sequences to the curve model. All comparisons use the same 144 baseline text coordinates.

Five populations contributed 26 channels each, and one contributed 37. Across all six we examined 4,582 pairs of change and fluctuation and **3,364,740 combinations** of three channels and their thresholds. These heavily overlap. Population-to-population variation matters more than the count of combinations.

For curves from notes, recovery of the three-way relationship ranged from 1.1% to 3.7% across cancers. For the pair of change and fluctuation the range was 15.5% to 36.9%. The independent-patient calculation gave 3.4% and 32.0% on average, close to the actual 2.5% and 30.5%. For example, multiplying .507, .347 and .193 for the three individual classifications would suggest .034. The multiplication is illustrative. It uses averages across populations and channels.

The gap between the types of input is small relative to the loss from combining weakly reconstructed components. Even a search over every interaction of these reconstructed indicators could have difficulty. The experiment does not establish a universal limit on what the time histories contain. A representation that keeps more of the observed sequence could support much better reconstruction.
