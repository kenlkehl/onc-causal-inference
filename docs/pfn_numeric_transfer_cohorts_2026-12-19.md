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
