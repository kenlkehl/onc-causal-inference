# What if the important clinical cutoff is unknown?

December 20, 2026 · Development experiment using randomized treatments

In the [earlier study](pfn_interactions_in_notes_2026-12-20.md), a reader could recover 39% of the variation in a treatment effect driven by three above- or below-median measurements in a large randomized trial. Moving the true cutoffs away from the medians cost almost all the improvement. A clinical question will seldom specify where to place those cutoffs.

## Measurement and estimation

The [time-series reader](pfn_trajectory_confidence_2026-12-20.md) uses the context around numbers in notes to identify repeated measurements. A trained network takes the values and dates and estimates the probability that a summary of a person's trajectory falls in each of eight ranges. It learned these distributions from earlier paired records that contain no treatment response. For each of the 216 summaries $j$ and each quartile $u$ in the context distribution, form

$$
x_{ju}=2P(\text{percentile of summary } j\ge u\mid\text{readings in text})-1 .
$$

Use $u=0.25,0.50,0.75$. This gives three candidate features per summary. It permits a patient with equivocal evidence to contribute a smaller value. We compare two procedures that do not know which summaries matter.

* **Median** uses the middle feature and evaluates all products of one through three distinct summaries.
* **Three cutoffs** includes every way to choose a cutoff for each summary in a product. It excludes any product containing more than one version of the same summary. As in the earlier study, give weight one half to a constant benefit and divide the remainder equally across orders. At each order, give equal weight to each choice of summaries. Independently select the median with probability one half and either other quartile with probability one quarter. This keeps the total prior weight for a given set of clinical summaries fixed.

The ordered features come from the [same trained reader and people](../scripts/estimator_lab/conditional_thresholds.py) in both cases. The largest difference from reconstituting the median estimates was below $3\times10^{-6}$. We reused the archived median scores exactly. The common trial estimator learns overall prognosis by pooled ridge regression with three-fold prediction on the context, uses the response score $2(2A-1)(Y-\widehat m)$ and averages contrasts under the [working likelihood](pfn_interactions_in_notes_2026-12-20.md). Its mean contrast is unrestricted. For a model with a single product, the product of conditional expectations is exactly the conditional expectation of a product only under additional conditions, such as conditional independence. This is an approximation when measurement errors are shared.

A supplementary **second fit** subtracts the first estimate of the effect from each context patient's response score and repeats the entire three-cutoff procedure once. Add the second estimated contrast to the first. A sum of two interactions motivates this option. Reusing responses can also fit noise, especially for a weak or constant effect. The predicted arm risks always use the same pooled risk regression and the same constraints as the median method.

## Computation and checks

There are $216\times3$ single features, $\binom{216}{2}3^2$ pairs and $\binom{216}{3}3^3$ triples, making **44,931,348** terms. No prefilter examines the strength of individual effects. A matrix of all terms on 20,480 patients would contain over 920 billion entries. Instead, group each pair of the last two measurements of a triple with its eligible first measurements. With $w$ a vector of centered scores, $Z$ the current pair products, and $X$ the matrix of individual features, one matrix multiplication $Z^\top\mathrm{diag}(w)X$ supplies all the needed correlations in the block. Use the same method for means and second moments. At prediction time reverse the operation, multiplying a new patient's vector by the coefficient matrix and contracting with their pair products.

The [implementation](../oci/representation_lab/threshold_products.py) masks invalid combinations and computes the normalization jointly over orders and cutoffs. The [tests](../tests/test_threshold_products.py) enumerate the complete model distribution directly on small examples. In a timing check on a shared RTX A6000 the largest allocation reported by PyTorch was 1,217 MiB rounded up. After initialization, fitting a score and predicting the 3,072 new patients took about a second for one pass. This excludes reading, the initial term statistics and the prognosis fit. With just the median enabled, this implementation agreed with the original code to within $10^{-6}$ in three single-precision comparisons at the full size.

## Comparison

Repeat the 96 trial designs for each of the nine mechanisms at 4,096 and 20,480 patients, with 3,072 new patients. All use the same six synthetic development cohorts. For each trial verify the original patient features, observed assignment and response, and evaluation targets against the original archive. Reuse the original adjusted forecasts' error statistics as the reference.

The primary question is whether the new method reduces patient effect error for **shifted thresholds** at 20,480 observations. Look at changes on the original median products, the other mechanisms and especially null and weak effects as costs of broadening the search. Check the average effect, both arm predictions and calibration. The same experiments prompted this method. They measure development performance. Independent assessment of a general purpose model would require new treatment questions and records. The [scorer](../scripts/estimator_lab/threshold_report.py) uses 4,000 paired resamples of trial designs within strength levels. This preserves dependence between scenarios that use the same parameter draw. It leaves the patient population fixed.

## Reproduction

Use the original [trial inputs and forecasts](pfn_interactions_in_notes_2026-12-20.md). The threshold experiment used digest `a3cb63a1d7d22564b3cb5446364b882a23343d8a5c314fd5735281b0367c7afe`.

~~~bash
d=lab/reader_work/thresholds
python -m scripts.estimator_lab.conditional_thresholds "$d"
run=(python -m scripts.estimator_lab.threshold_trials "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..95}
python -m scripts.estimator_lab.threshold_report "$d" --frozen "$key"
python -m pytest -q tests/test_threshold_products.py
~~~

## How much did uncertainty about the cutoffs matter?

The wider search reduced patient effect error when the cutoffs were away from the median. At 20,480 study patients that error fell from 8.34 to 7.10 risk points. The paired change was −1.24 points with a 95% resampling range from −1.44 to −1.05. The reduction was smaller at 4,096 study patients, from 8.60 to 8.24, a change of −.36 with a range from −.63 to −.14. Each true cutoff was independently 10 to 28 percentile points above or below the median. The search used the quartiles, so it could approximate the true cutoffs without being given them.

The numbers below are the percentages of patient-to-patient treatment variation recovered relative to a constant prediction. Each row uses the same 96 designs in every method.

| Mechanism | 4,096 median | 4,096 three cutoffs | 20,480 median | 20,480 three cutoffs | 20,480 second fit |
|---|---:|---:|---:|---:|---:|
| One factor | 66.9 | 65.8 | 76.3 | 76.3 | 76.3 |
| Two factors | 38.5 | 37.4 | 54.1 | 53.9 | 53.9 |
| Three factors at the median | 16.5 | 13.9 | 39.2 | 38.7 | 38.7 |
| Three shifted cutoffs | −.3 | 8.3 | 3.0 | 29.8 | 30.2 |
| Three smooth changes | 1.2 | 2.4 | 23.5 | 33.8 | 34.4 |
| Different summaries of time | −.4 | −.3 | 2.9 | 3.8 | 3.9 |
| Two interacting terms | 2.1 | 1.4 | 22.9 | 21.9 | 30.3 |

**Effect magnitude matters.** With 20,480 patients and shifted cutoffs, three-cutoff recovery was −.2%, 4.6%, 32.0% and 33.5% as the absolute effect coefficient increased from 2–4 to 5, 7–9.5 and 12–15.5 percentage points. That coefficient is the multiplier of a signed product. It is distinct from the study average. The pooled results weight large true differences heavily.

For the shifted cutoffs at 20,480 patients, ATE error rose from .61 to .62 points, pooled arm error fell from 9.25 to 8.99 and arm calibration errors fell from 2.55 and 2.53 to 2.42 and 2.41. With no true effect the spurious spread of predictions fell from .21 to .14 points, and rose to .17 with a second pass. At the smaller sample size, searching over cutoffs cost .12 points of CATE error on the exact median products. The resampling range on the cost was .04 to .20. It cost .03 points at the larger size.

A larger search is worth testing when the reader can already measure the quantities entering the effect. Even a search over nearly 45 million products gave little help when the model had the wrong summaries of time. The [linked-record experiment](pfn_linked_directions_2026-12-20.md) also finds little recovery when those quantities cannot be decoded accurately. These are favorable randomized examples under a relatively narrow set of treatment mechanisms. The evidence is insufficient to make this method a general treatment estimator.
