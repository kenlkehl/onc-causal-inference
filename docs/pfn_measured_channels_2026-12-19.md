# Which parts of a recorded time series should reach the treatment model?

December 19, 2026 · Research protocol · [Implementation](../oci/representation_lab/channel.py) · [Tests](../tests/test_channel_projection.py)

If creatinine changes over time and modifies benefit only in people with a particular clinical finding, a representation should make it easy to form that interaction. A reader can predict kidney function accurately while spreading the signal across dozens of coordinates. The treatment model might then need a combination of many products to approximate one clinical interaction.

We test whether keeping each learned measurement attached to a single recorded channel makes it easier to find the combinations that matter. A channel is an identifier supplied with a measurement, including its units when available. No list of clinical roles or important variables is given to the model. This experiment uses the 90 channels observed in at least 32 historical training patients. The earlier [temporal reader](pfn_estimator_series_2026-12-19.md) combines information across these channels before producing its 64 coordinates. Both approaches can accompany the same 144 text features.

## What a measurement can express

Each channel has its own irregular sequence of dates and values leading up to treatment. Use the same 18 functions for every channel. They include recording frequency and recency, time span, level, variation, extrema, latest value, changes and regularized slopes, as well as two smoothly recency-weighted measurements of intensity and change. Time uses the typical elapsed time in the historical sample as its unit. Values are scaled within channel on training patients and transformed by the inverse hyperbolic sine. Events tied at the first or last time are averaged. A separate indicator distinguishes absence from a measured zero. Unfamiliar channel identifiers contribute nothing.

The reader learns linear combinations of these functions. They can differ by channel and several can come from the same channel. An amplitude that varies with baseline level, an abrupt change confined to a specific time window and interactions between two separate time series need not have a simple representation under this restriction.

## Learning from factual responses in historical studies

The fitting set contains 72,203 simulated patients. For every patient in a randomized historical trial we observe a single assignment and a factual outcome. There are 1,536 such trials on the same patients. This much supervision is a substantial synthetic advantage. For each trial standardize the response using separate reference patients. Place this number and its product with the treatment sign in a vector $Y_i$. With independently randomized equal allocation, their expectations conditional on pretreatment state are the midpoint of the two treatment means and half the difference, in standardized units. A patient's feature vector $X_i$ contains centered and scaled time-series functions. The centering for the fit takes place separately in each historical cohort.

We want measurements that covary with the responses in more than one patient. For a candidate direction $v$ put $z_i = X_i v$. Score it using

$$
v^\top K v = \frac{\sum_{i\ne j} z_i z_j Y_i^\top Y_j}{n(n-1)}
=\frac{\|Y^\top z\|^2-\sum_i z_i^2\|Y_i\|^2}{n(n-1)}.
$$

For fixed measurements and independent response noise across patients, conditional on patient states, trial laws and reference normalizations, the off-diagonal products have the same expectations as if we knew the response means. The subtraction removes an artificially favorable contribution from a noisy outcome predicting itself. This target omits each patient's squared mean contribution as well. Adaptive searches can overfit the remaining random variation, which is why we check on other people.

At each step let $G=X^\top X/n$. Consider a block of columns belonging to one measurement channel $c$. Find the direction with the largest ratio

$$
\frac{v^\top K_{cc}v}
     {v^\top(G_{cc}+.08 G^{\rm original}_{cc}+.045 I)v}.
$$

This is a small generalized eigenvalue problem. The denominator discourages a nearly redundant direction and overly large coefficients. Use the best channel and direction, remove the linear projection of all remaining features onto it, and repeat until we have 64 directions. The code updates the two moment matrices directly. A test compares every update with recomputation from the patient rows. At prediction time, the selected directions operate on the **original** channel values. This keeps each measurement interpretable as a function of just one series.

There are two fits. One starts with the original measurements. The other first uses ridge regression to remove what the frozen shared text vector already predicts, with a .005 penalty on the covariance scale. Only the choice of directions uses that residualization. The text reader was trained on a separate panel of response tasks. As with other comparisons, the same historical patients can appear across panels.

## Checks and decisions

The first fit selected 36 channels. The text-conditioned version selected 33. The choice of channels did not change on refitting. During development I found that computing one validation diagnostic modified a shared array before the second diagnostic ran. The fitting arrays were separate. I changed the projection updates to return new arrays, added a regression test, reran both fits and used the second run for evaluation.

The sum of the incremental agreement statistics in 8,494 other patients was 181.35 without conditioning and 47.87 after conditioning on the existing text reader. These are sums across thousands of working responses with different residualization. They are not percentages and cannot determine which reader estimates treatment effects better. All 64 unconditioned directions gave positive held-patient agreement. Some late text-conditioned directions gave slightly negative agreement. The unconditioned weights were numerically identical in the two fits. The text-conditioned weights were sensitive to small numerical differences when recomputing the text features. Across the six development cohorts the smallest cosine similarity between corresponding columns was .9975. Do not assume exact invariance to the hardware or execution order.

For the main development comparison, keep the 144 text features, 64 temporal features and treatment estimator fixed in size. Compare the earlier temporal reader, this channel-based reader and its text-conditioned version. Report all three endpoints and arm calibration. These studies were previously inspected for reader development. They can suggest an experiment on additional patients.

## Results

A reader that looks for useful *additional* information in each measurement channel made better predictions than choosing channels without reference to the notes. It gave up accuracy on some of the main tasks compared with the existing neural temporal reader. I would retain the temporal reader for the new-patient study.

Each row includes the same 144 text features with 64 temporal features. The task uses five mechanisms per cancer in six cancers and 4,096 study patients with 512 query patients each. Errors are root mean squared, using percentage points of risk and of the RMST horizon or units of outcome noise. Calibration uses groups of similar predictions in each arm.

| Endpoint | Temporal features | CATE | ATE | Arm error | Calibration 0 / 1 |
|---|---|---:|---:|---:|---:|
| Binary | Neural | 6.74 | 2.01 | 9.57 | 2.24 / 2.07 |
| | Channel fits | 7.00 | 2.02 | 10.12 | 2.29 / 2.12 |
| | Channel fits conditional on text | 6.91 | 1.97 | 9.84 | 2.18 / 2.08 |
| Continuous | Neural | .222 | .063 | .425 | .079 / .071 |
| | Channel fits | .223 | .061 | .443 | .078 / .075 |
| | Channel fits conditional on text | .219 | .057 | .429 | .073 / .070 |
| RMST | Neural | 7.30 | 1.70 | 8.49 | 2.36 / 2.39 |
| | Channel fits | 7.48 | 1.64 | 8.89 | 2.30 / 2.26 |
| | Channel fits conditional on text | 7.44 | 1.65 | 8.75 | 2.28 / 2.26 |

The higher binary and RMST CATE and arm errors for the text-conditioned version persisted after leaving out each cancer in turn. The smaller continuous CATE error did not. Relative to the neural temporal reader, the text-conditioned version had consistently lower ATE error for binary and continuous endpoints and better pooled arm calibration for continuous and RMST. This tradeoff deserves renewed attention if a study's focus shifts toward average effects.

### Reproduction

Use the [historical text and numeric records](pfn_estimator_series_2026-12-19.md) and the independent historical trials in the research artifact directory.

~~~bash
x=lab/reader_work/channel2
python -m scripts.estimator_lab.channel_fit fit "$x"
python -m scripts.estimator_lab.channel_fit export "$x"
python -m scripts.estimator_lab.reader_panel lab/reader_work/devchannels {0..5} \
  --paths lab/reader_work/recorded/develop "$x"/values/develop \
  --views view_large+view_additional64 view_large+view_main64
~~~
