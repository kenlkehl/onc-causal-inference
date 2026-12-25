# Which predictors can enter the optional sparse effect fits

Gemini correctly identified a replacement of the original compact features. It occurred in the two optional sparse effect regressions when a phrase basis was available. The other effect models still had their usual inputs. The ordinary compact view contains manual measurements, trajectory summaries, numeric text, sentence embedding summaries and drift, SVD, neural numeric features and optional MIL outputs. The full token and temporal matrices generally had separate pathways. They were never all in this compact view.

## Repair

* Fit and export the full structured and factor basis on the training complement. Add it to the original compact matrix. A training column that duplicates a compact column up to affine transformation gets no second slot. Even if a duplicate disagrees on a new patient, that patient cannot decide which copy to retain.
* Keep a 96-column treatment screen for the quadratic assignment dictionary, plus the phrase factors. The pooled outcome fit adds up to 32 structured columns each for within-arm prognosis and signed effect associations. Shift the lexical product indices to account for the additional columns. This occurs after assignment fitting. The exported basis and assignment probabilities are independent of the outcome.
* Allow the sparse effect experts their own simultaneous residual screen. They still have budgets of 384 main columns and 96 products. A pure interaction with weak marginal scores can still be lost in a very wide design. Preserving access does not ensure use.

## Public check

The [wide example](../../../tests/test_round7_wide_basis.py) has 600 training patients, 200 queries and 130 predictors. One hundred columns predict treatment. Two different predictors carry the effect and are exactly balanced by arm. Both methods below knew the same treatment labels. The sparse example used supplied residuals and equal precision weights. The comparison is with the earlier public implementation at `fb99b854`. Several sparse changes occurred between these versions.

| Model | Earlier centered error | Revised centered error | Earlier correlation | Revised correlation |
|---|---:|---:|---:|---:|
| Sparse effect prior | 2.2983 | .0075 | .1441 | .99999 |
| Pooled phrase fit | 2.3068 | .3951 | −.0293 | .99964 |

The original exported view had 96 columns. The revision had 130. Centered error is the population standard deviation of the error across the 200 synthetic queries. These numbers demonstrate a failure mechanism in an intentionally simple example. They cannot explain a specific increment of loss on the retired survival study.

Tests also inspect the matrices entering a real effect fit with and without queries, require training-only alias handling and verify that changing outcome labels cannot affect the assignment fit or exported basis. All 97 focused tests passed.
