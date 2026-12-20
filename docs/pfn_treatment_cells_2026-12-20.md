# Can prescribing patterns tell us what to adjust for?

December 20, 2026 · Population means in synthetic treatment studies

A clinician might select one treatment only for patients who have **both** advanced disease and good functional status. A comparison of the treatments could then be biased if these patients have a different prognosis. An adjustment for each attribute separately can leave the two-way pattern unaccounted for.

This study tests whether we can identify a group of attributes associated with treatment choice and then adjust for their joint distribution. The patient outcomes are set aside until every weight for estimating the two arm means is fixed. The goal is the average treatment effect. This procedure does not estimate variation in benefit among patients.

## How the model selects a group

A column can be a recorded quantity or an anonymous dimension of a text embedding. Given the study participants, divide each column into four groups by rank. Give tied values their common midrank and keep them together. If the column contains missing values, use three groups and a fourth for missingness. For every possible subset $J$ of one, two or three columns, divide the sample into all combinations of those groups. Two variables can yield up to 16 cells and three yield up to 64.

Let $k_c,h_c$ be the numbers of treated and untreated patients in cell $c$. Let $q$ be the treated proportion of the entire sample. Set $\alpha=8q$ and $\beta=8(1-q)$. The working model for prescription probabilities gives each cell an independent beta distribution with parameters $\alpha,\beta$. Integrating out its probability gives the log score

$$
L_J=\sum_c \{\log B(k_c+\alpha,h_c+\beta)-\log B(\alpha,\beta)\}.
$$

This follows directly by integrating $p^{k_c}(1-p)^{h_c}$ against the beta density. We use the probability of the individual assignments, with no combinatorial factor. Empty cells contribute zero. The pooled model has a single cell and uses the same prior. These are empirical Bayes scores since we use the data to center the prior. They are unsuitable for significance claims or for quantifying the probability of a specific causal mechanism.

Assign half the model weight to the pooled model. Split the rest evenly across available orders, then evenly across subsets for each order. Normalize the weights times $\exp(L_J)$ over *all* subsets and the pooled model. Every candidate combination competes directly, even if none of its variables predicts treatment individually. The main comparison uses the most probable subset if its weight exceeds the pooled model's. We compare this with averaging over the six most probable subsets, adding all remaining probability to the linear adjustment. Probabilities below $10^{-6}$ may also be assigned to the linear adjustment.

## From a group to an estimate

For each arm $a$, let $X$ have one row per patient and contain a baseline set of columns plus the additional features described below. Write $Z$ for the selected arm's matrix, centered within that arm. The weights are

$$
 w_a=\mathbf 1/n_a+Z(Z^\top Z+D)^{-1}(\bar X-\bar X_a),
$$

where $D$ is a positive diagonal penalty and the two means are column vectors. These weights sum to one because the columns of $Z$ have mean zero. They can be negative. To see what the calculation estimates, fit an arm-specific ridge regression with unpenalized intercept. The estimated slopes are $(Z^\top Z+D)^{-1}Z^\top Y_a$. Averaging its fitted surface over the full study gives exactly $w_a^\top Y_a$. At the extremes of poor overlap, ridge shrinkage can matter a great deal.

* **Linear** includes the centered ranks of all varying measurements and missingness indicators, divided by their standard deviations with a floor of .12. Use midpoint rank .5 for an absent value. Set their common penalty to the number of such columns.
* **Cell** adds the indicators of the joint cells of the most probable subset, with penalty 4. This allows a different mean for each combination.
* **Interpolate** adds a block that equally weights the hard cell indicators and smoother membership scores. For each selected column, linearly interpolate between adjacent points of an evenly spaced grid on the rank scale. Use the same rule as for hard cells to reserve a separate level for missingness. Multiply the scores across the columns. Rescale so the average squared row length of the block is one. Again use penalty 4.
* **Mixture** averages the interpolated estimates using the assignment model weights. The ranking of subsets and all shrinkage parameters are independent of the observed outcomes.

These estimates target an arm average standardized to the context measurements. They need consistency, sufficient adjustment information, adequate treatment overlap and adequate modeling to have a causal interpretation. Selecting something that predicts treatment can miss a confounder or amplify bias. The use of ranks and a small number of cells does not ensure exchangeability. We omit any unknown feature combinations outside the chosen groups.

For binary outcomes truncate each estimated mean to the unit interval. For continuous outcomes use the estimated value directly. For RMST use [within-arm product-limit pseudo outcomes](../oci/estimator_lab/pseudo.py) and restrict the estimated means to the time horizon. Informative censoring can bias this approximation. We record the results under the two censoring mechanisms separately.

## Development comparison

Use the exact same studies as in the [clinical interaction comparison](pfn_adjusting_text_predictions_2026-12-20.md). There are 4,096 participants and 512 new patients in each of six synthetic populations. Use either 224 learned features from pretreatment notes, including 80 PFN numerical features, or all 78 documented measurements in random order. Both input types have measurement limitations. The study-specific learner sees no outcome-generation parameters or identities of the quantities that drive prescription or response.

The primary question is whether the Cell estimate reduces RMSE of the population effect in the 48 studies per endpoint and input where one pair or triple drives both prognosis and prescription and the true effect is zero. Compare with the linear estimate and the original hybrid. Include conditions with a real effect, distinct drivers of prescription and prognosis, and randomized selection. Evaluate the two arms and their contrast against the population averages for the 512 **new** patients. Differences in case mix between context and new patients can contribute to error, particularly under heterogeneity.

The [assignment search](../oci/representation_lab/treatment_cells.py) counts all the patterns by multiplying blocks of one-hot columns. Tests compare every subset against a literal tabulation on small cases, and the resulting weights against a full ridge solve. The [trial driver](../scripts/estimator_lab/assignment_cells.py) verifies the original treatment, outcomes, features, response definitions and scores. A weight vector can be reused when the people, observations of their pretreatment features and treatment allocations are identical. This happens across outcomes and sometimes across mechanism labels. The [analysis](../scripts/estimator_lab/cell_report.py) resamples the four mechanism draws per site jointly for the two shared-confounding conditions, 4,000 times. These sensitivity ranges keep the patients fixed and apply to this small collection of study designs.

## Reproduction

Use the [earlier development comparison](pfn_adjusting_text_predictions_2026-12-20.md) to reproduce its saved clinical records. The assignment protocol used digest `06063482f5f748b52ca58d4bd52c45e0b4276e8539fafde6666d6678092741b9`.

~~~bash
d=lab/reader_work/assignment_cells
run=(python -m scripts.estimator_lab.assignment_cells "$d")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.cell_report "$d" --frozen "$key"
python -m pytest -q tests/test_treatment_cells.py
~~~

## Results

**The search helped most when the clinical variables were directly available and one three-way interaction drove both prognosis and treatment.** In those studies with all 78 documented variables, the hybrid's error in the average treatment effect was 5.31 points for binary outcomes, .368 noise units for continuous responses and 5.24% of the survival horizon. Using the assignment model mixture gave 4.05, .183 and 2.96. With the learned text features, the same change made all three errors larger.

### Main comparison

These are average treatment effect RMSEs for the 48 paired and three-way confounding conditions per outcome under selective assignment. Units are as above. In this part of the study the actual effect was zero throughout.

| Input | Method | Binary | Continuous | RMST |
|---|---|---:|---:|---:|
| Documented | Linear | 10.57 | .590 | 10.74 |
| | Cell | 3.89 | .202 | 3.22 |
| | Interpolate | 3.51 | .161 | 2.74 |
| | Mixture | 3.50 | .158 | 2.72 |
| | Hybrid | 4.27 | .273 | 4.29 |
| Notes | Linear | 11.17 | .621 | 11.45 |
| | Cell | 10.00 | .560 | 10.39 |
| | Interpolate | 9.70 | .544 | 10.11 |
| | Mixture | 9.70 | .544 | 10.11 |
| | Hybrid | 7.96 | .467 | 9.13 |
| Either | Unadjusted | 12.38 | .682 | 12.74 |

With documented measurements, the change from the hybrid to Cell was −.38 [−1.08, +.43] for binary outcomes, −.070 [−.126, +.009] for continuous and −1.07 [−1.93, −.08] for RMST. The corresponding sensitivity ranges for Mixture were [−1.52, +.09], [−.178, −.028] and [−2.44, −.54]. Binary improvement is uncertain. Omitting any one cancer left the direction of the Mixture result unchanged on these measured inputs. With notes alone, the change to Mixture was +1.74 [+.95, +2.58], +.078 [+.039, +.120] and +.98 [+.61, +1.36].

In the measured comparison, the change from the hybrid to Mixture also improved the estimated **mean of each arm**. For example, binary error fell from 2.66 to 2.33 in the control arm and from 2.31 to 2.03 in the treated arm. Mean RMST error fell from 2.55 to 1.78 and 2.20 to 1.69 respectively. These are population averages. Good estimates can coexist with poor forecasts for individual patients.

### Other checks

* On direct inputs, all 24 three-way confounding studies selected a set of three columns. With text, six did. The order by itself does not establish whether the model found the right variables. In the corresponding two-variable setting, 14 of the 24 studies with direct inputs chose three columns. Other terms can also predict treatment.
* With a constant relative effect on the risk or survival scale, or the corresponding continuous mechanism, switching from the hybrid to Mixture on documented measurements improved average effect error from 4.17 to 2.90, .239 to .112 and 3.65 to 2.28. For the effect modifier case the changes were 3.92 to 2.30, .167 to .130 and 3.29 to 1.85.
* When different pairs determined assignment and prognosis, Mixture worsened all three errors on documented measurements, from 1.03 to 1.57, .019 to .047 and .75 to 1.68. Under randomized treatment the pooled model beat every individual subset by assignment score in all conditions after accounting for the subset prior. Even then the linear adjustment was less precise than the hybrid. The model has no automatic way to decide that the more accurate prognosis estimate should dominate.

This experiment supports trying an outcome regression together with assignment-based balancing. The direct-measurement advantage depends on the representation and on the source of confounding. I would keep this experiment separate from the default estimator.
