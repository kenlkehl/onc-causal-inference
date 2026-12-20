# Do the PFN number features carry over to another cohort?

December 19, 2026 · Exploratory analysis of unsealed synthetic records

The [initial comparison](pfn_numeric_transfer_2026-12-19.md) improved personalized predictions on six development populations after adding the neural PFN reader. Most of the improvement came from a single effect involving two measurements. This exercise asks whether it also helps on **other effects, without specifying which measurements matter**.

## Design

Replay [the six-population transfer exercise](pfn_estimator_transport_2026-12-19.md) with its original model, patients, assignment and outcome draws, predictors and scoring procedure. Data from this exercise have already informed development. There are 18,989 people, 1,306–3,307 context patients per population, 192 internal patients and 499 or 500 external patients per population. External here refers to a whole additional synthetic cohort of the same cancer. The exercise does not test transfer to a real healthcare system.

Use exactly the development readers already trained with 18,160 patients from five other cancers and a projection fitted in that historical population. Each PFN version contributes 80 numbers learned from the notes. The quantity channel associates a recorded amount with a vector for its surrounding language and a relative date. A matched reader has access to context and dates with the explicit amount disabled. Other text can still carry information about the number. Neither reader receives structured clinical measurements at prediction time.

| Comparison | Reference | Additional information | Question |
|---|---|---|---|
| Primary | Larger text reader | PFN with amounts, penalty .20 | Does the development improvement generalize? |
| Secondary | Text and dated series | Same PFN | Do numbers add information when series are present? |
| Secondary | Text plus PFN without amounts, penalty .15 | Restore the quantity channel with penalty .15 | Do exact numeric amounts help at matched width? |
| Diagnostic | Larger text reader | Each .15 version | Does a larger representation help even with the value hidden? |

The .20 projection yielded fewer than 80 directions for the masked reader. Both versions reach 80 at .15. For each new variant, [reader export](../scripts/estimator_lab/transport_numbers.py) checks row order, disjointness from historical patients, encoder identity and projection weights. The [replay code](../scripts/estimator_lab/transport_replay.py) verifies the original study and prediction checksums. It shuffles internal and external patients together, predicts from the same factual data, and restores the previous order for scoring. The predictor receives no simulator, labels, group identities or hidden arm outcomes. [Tests](../tests/test_transport_numbers.py) vary the oracle and check that scoring agrees with the original implementation.

The primary outcome is individual treatment-effect RMSE among external patients. Check ATE error, each arm's error and grouped calibration, heterogeneity under zero and common effects, and variation across populations. Report binary errors in percentage points, continuous errors in units of the noise standard deviation, and restricted mean survival time errors in percentage points of the study horizon. There are 576 paired study conditions, including 192 per endpoint. The 96 distinct mechanism draws reuse six populations. Favor consistent improvements, including across omitted populations. The more heterogeneous [reserved study](pfn_reserved_histories_2026-12-19.md) remains the independent check on new individuals.

## Reproduction

Run the existing transfer protocol first. Reuse the historical weights in the [reader protocol](pfn_numeric_transfer_2026-12-19.md), with both .15 and .20 directions. The new data go in a separate directory.

~~~bash
records=lab/reader_work/transport
cache=/path/to/chunks
python -m scripts.estimator_lab.pfn_values lab/transport/data "$cache" transport {0..5}
python -m scripts.estimator_lab.transport_numbers "$cache" "$records/numbers" {0..5}
replay=(python -m scripts.estimator_lab.transport_replay "$records/numbers" "$records/replay")
lock=$("${replay[@]}")
"${replay[@]}" --frozen "$lock" --indices {0..5}
"${replay[@]}" --frozen "$lock" --report "$records/summary"
~~~

## Results on the 2,999 external patients

The PFN number channel made a small contribution beyond ordinary text. It helped in all six cancers for binary and continuous outcomes, and in four for survival. The larger benefit came from having a separate dated history of measurements. Adding the PFN channel on top of those measurements helped little for RMST.

Errors below are root mean squares across patients and study conditions, with each condition weighted equally. Arm 0 and arm 1 refer to individual outcome predictions. The last two columns measure agreement of predictions with average true outcomes in groups of similar predictions within each study. The same error units apply throughout each endpoint.

| Outcome | Input | CATE | ATE | Arm 0 | Arm 1 | Calibration 0 | Calibration 1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Text | 7.834 | 3.072 | 9.246 | 9.158 | 3.085 | 2.890 |
| | Text + PFN | 7.768 | 2.999 | 9.159 | 9.068 | 3.086 | 2.860 |
| | Text + series | 7.462 | 2.620 | 8.751 | 8.659 | 3.044 | 2.895 |
| | All three | 7.397 | 2.565 | 8.701 | 8.606 | 3.038 | 2.898 |
| Continuous | Text | .286 | .107 | .353 | .351 | .099 | .099 |
| | Text + PFN | .281 | .104 | .349 | .347 | .100 | .097 |
| | Text + series | .265 | .081 | .323 | .323 | .095 | .097 |
| | All three | .259 | .080 | .320 | .320 | .095 | .095 |
| RMST | Text | 7.457 | 2.927 | 8.968 | 8.912 | 2.819 | 2.737 |
| | Text + PFN | 7.370 | 2.869 | 8.862 | 8.804 | 2.891 | 2.752 |
| | Text + series | 7.033 | 2.408 | 8.360 | 8.304 | 2.727 | 2.695 |
| | All three | 7.020 | 2.399 | 8.356 | 8.296 | 2.747 | 2.746 |

Adding the PFN reader to text reduced within-study treatment-effect squared error relative to predicting a common effect. The fraction of true variation recovered rose from 14.3 to 15.2% for binary outcomes, 30.1 to 32.5% for continuous outcomes and 22.3 to 23.9% for RMST. These gains are modest. The corresponding fractions with all three inputs were 20.5%, 39.7% and 28.1%. Modeling all 70 common source measurements with the same estimator recovered 25.2%, 41.0% and 34.0%, respectively. The last comparison illustrates how much remains difficult even with a direct view of the variables.

### Robustness

* **Exact amounts.** At matched width and penalty, restoring amounts lowered CATE error from 7.809 to 7.767 for binary, .284 to .283 for continuous, and 7.446 to 7.312 for RMST. Five, five and six cancers respectively favored the quantity channel. A continuous-outcome difference as small as this one could be incidental. It changes sign in one analysis omitting a cancer.
* **Generalization.** For the primary comparison, after omitting each cancer in turn the PFN reduced CATE error by .056–.075 binary points, .0046–.0062 continuous units and .065–.120 RMST points. Under randomized and selective assignment the aggregate changes had the same favorable direction. Study-level draws share patients. These ranges illustrate sensitivity to the mix of cancers.
* **Effect form.** The largest improvements came at different orders for different outcomes. The binary differences were .041, .087 and .077 points at orders one, two and three. For continuous outcomes they were .0114, .0061 and .0014. For RMST they were .065, .133 and .069. This includes smooth surfaces that may have strong lower-order terms. Recovering arbitrary pure three-way interactions remains an open problem.
* **Spurious differences.** With zero or common effects the typical within-study spread of predictions changed from .39 to .38 binary points, .012 to .013 continuous units and .62 to .58 RMST points. The reader did little to this source of error.
* **Calibration.** More accurate arm predictions did not consistently improve grouped calibration. For example, control-arm RMST calibration error increased from 2.82 to 2.89 points.

These findings support carrying the number channel into a prospective comparison while retaining the simpler baselines. They give little reason to discard independent numerical observations when available. All chart data and response mechanisms here are synthetic.
