# Can treatment choices identify an interaction in the text model's features?

December 20, 2026 · Development experiment on synthetic oncology records

A treatment can look effective when two characteristics jointly influence both prognosis and who receives treatment. The [interaction adjustment](pfn_interaction_adjustment_2026-12-20.md) looks for such a pattern in treatment choices. Its calculation of chance alignment assumes a particular geometry for the patient's measurements. A model reading clinical notes can produce correlated features, repeated values and unusual directions. Does the adjustment work with the features it will actually receive?

## Two ways of deciding to adjust

Start with the current hybrid estimator. Its two arm predictions use the context patients' features, treatment and one observed outcome each. The model is blind to the assignment policy, simulator and true patient effects.

The [search](../oci/representation_lab/repeatable_selection.py) initially ignores the outcomes. Impute missing values using the context mean and retain indicators of varying availability. Standardize in the context and use the first 24 principal directions for the high-variance block. Whiten the remaining features after removing their linear dependence on these directions. Select a product between the two blocks and estimate how much adding it changes the treatment coefficient in linear regression. Shrink this change before shifting the arm forecasts. This is only an approximate adjustment to a nonlinear prediction, which may already capture some of the imbalance.

**Shift** uses the estimated probability of chance alignment under the spherical reference. **Repeat** asks whether a prescribing pattern learned on one group of patients predicts treatment in another.

1. Split context patients randomly in half. Look for a product associated with treatment in the first half. The product block's least-squares fit to the residual treatment indicator gives each person in the second half a score. Measurement transforms use context covariates. No treatment choice in the second group can enter its own score.
2. Project this score away from the intercept and the individual coordinates in the second group. This removes linear associations with those coordinates. Measure the inner product of the resulting vector with treatment assignments in that group.
3. Shuffle the second group's treatment assignments 511 times. Use the fraction of inner products at least as large as the observed one, including the observed value as one additional draw. Reverse the roles of the halves. Activate if twice the smaller fraction is at most .05.

The decisions control whether to apply the same correction estimated using all patients. The selected directions can differ between the halves and the whole study. **Intersect** requires both types of evidence. The two **prognosis** versions also add a common estimate of prognostic variation to both arms. **Ungated** applies the regression change without selection or shrinkage.

Under simple randomization, condition on all measurements, the first group's assignments and the treated count in the second. The score is fixed, and the treated positions in the second group are a uniform subset of the appropriate size. The observed statistic and those from independent shuffles are exchangeable. Including the observed value gives a conservative tail probability with ties. The union bound across the halves needs no independence. This controls erroneous activation per study **under simple randomization**. It does not establish that a predictive interaction is prognostic or that adjustment is appropriate in an observational study.

## What varies

The [simulator](../scripts/estimator_lab/clinical_selection.py) draws patient attributes, longitudinal measurements and cancer-specific findings in six synthetic populations. Each has 4,096 people with prior treatments and the same 512 separate patients to predict in every condition. The four replicates vary the features, nonlinear functions, treatment prevalence, assignment intensity, baseline risk, amount of treatment benefit and its direction. Planned treatment rates are .22, .40, .61 and .78. Treatment probabilities are bounded between .045 and .955.

| Condition | Main source of confounding | Treatment effect |
|---|---|---|
| Pair | Two measurements jointly influence treatment and prognosis | Zero |
| Triple | A three-way product | Zero |
| Separate | Different pairs for treatment and prognosis, with other shared information | Zero |
| One | Single measurement | Constant additive |
| Modifier | Pair | Three-way product plus a pair and offset |
| Link | Pair | Common shift in log odds for binary and horizon-normalized survival means, common ratio for continuous outcomes |

Pair and Separate use the same random draws and the same outcome and follow-up mechanisms. The only change is who receives treatment in the observational study. Their randomized versions are identical. Each case uses the [earlier simulation functions](pfn_reserved_histories_2026-12-19.md) for binary, continuous and restricted mean survival outcomes. Censoring can depend on treatment and a baseline characteristic. All 288 survival studies passed the follow-up check in both arms. Each condition uses the same assignments across endpoints. There are 24 distinct randomized allocations. These are repeated simulations in six populations.

**Primary comparison.** Use 144 learned note features plus 80 from the [numeric PFN reader](pfn_numeric_scale_2026-12-19.md). Compare Shift and Repeat with the original hybrid on average treatment effect error under selective treatment in Pair. Then check Triple, other mechanisms, randomization, CATE and both arm errors and calibration. Repeat everything with all 78 documented fields in shuffled order. That second input is a privileged reference for how much is lost in reading the record. It contains no indication of which factors matter.

## Reproduction

The [evaluation script](../scripts/estimator_lab/clinical_check.py) requires the development matrices of the full text and numeric readers and the separate simulated measurements. It verifies the patient means, support, decisions across endpoints and paired controls. This run uses CUDA and protocol `79198eef6bbdb83ef8af19ed21d5ce178ce3c0eb8428c578fb806b8f0fb5e06d`.

~~~bash
out=lab/reader_work/clinical_adjust
key=$(python -m scripts.estimator_lab.clinical_check "$out")
python -m scripts.estimator_lab.clinical_check "$out" --frozen "$key" --indices {0..5}
python -m scripts.estimator_lab.clinical_check "$out" --frozen "$key" --report
~~~

[Assignment tests](../tests/test_repeatable_selection.py) change the confirmation assignments and new patients to verify isolation of earlier searches. [Simulator tests](../tests/test_clinical_selection.py) verify the paired conditions, effect definitions and treatment probabilities.
