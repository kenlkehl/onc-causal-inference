# Text recovery pilot: constant effect, 128-token texts

Run on aries, 27–28 December 2026, from commit `608e2c9` plus this branch's
uncommitted code. 5,000 patients per seed (4,000 for estimation), seeds 101,
202, 303, 404, 505. The true ATE is 0.20 and the confounded contrast is 0.36.
Five seeds are exploratory: "covered" is a count, not an estimate of coverage.

![ATE by method](ate.png)

## Estimates

"Versus truth-based AIPW" is the mean within-seed difference from AIPW with the
true nuisances on the same patients (standard error over seeds). It removes the
sampling error that all methods share, which is why it is the better column for
comparing methods.

| Text | Method | Mean ATE | RMSE | Covered | Versus truth-based AIPW | Propensity MSE |
|---|---|---|---|---|---|---|
| none | Unadjusted | 0.366 | 0.168 | 0/5 | +0.158 (0.005) | |
| none | True nuisances | 0.208 | 0.027 | 4/5 | 0 | 0 |
| none | True values | 0.207 | 0.027 | 5/5 | −0.002 (0.002) | 0.002 |
| T1 fields | Frozen Qwen3-1.7B | 0.357 | 0.158 | 0/5 | +0.149 (0.007) | 0.083 |
| T1 fields | LoRA Qwen3-1.7B | 0.218 | 0.033 | 5/5 | +0.010 (0.011) | 0.017 |
| T1 fields | Discovered concepts | 0.228 | 0.046 | 4/5 | +0.019 (0.021) | 0.012 |
| T1 fields | Discovered, numbers clipped (post hoc) | 0.208 | 0.024 | 5/5 | +0.000 (0.004) | 0.004 |
| T1 fields | Supplied concepts | 0.206 | 0.025 | 5/5 | −0.002 (0.003) | 0.002 |
| T2 prose | Frozen Qwen3-1.7B | 0.352 | 0.153 | 0/5 | +0.144 (0.006) | 0.082 |
| T2 prose | LoRA Qwen3-1.7B | 0.218 | 0.028 | 5/5 | +0.010 (0.005) | 0.016 |
| T2 prose | Discovered concepts | 0.212 | 0.033 | 4/5 | +0.004 (0.007) | 0.007 |
| T2 prose | Discovered, numbers clipped (post hoc) | 0.209 | 0.028 | 4/5 | +0.001 (0.006) | 0.006 |
| T2 prose | Supplied concepts | 0.207 | 0.025 | 5/5 | −0.002 (0.003) | 0.002 |

## Where each method fails

- **Causal estimation: works.** With true or correctly extracted values, the
  heads and AIPW stay within 0.002 of truth-based AIPW on average.
- **Representation learning: the frozen model fails, for two reasons.** Its
  estimate is almost the confounded one.
  - The states hold C2 only weakly: a linear probe trained on the true values
    reads C1 with 91–94% accuracy but C2 with 70–77% (chance is 50%).
  - The MLP heads overfit the 2,048-dimensional states within an epoch or two,
    and their propensities are no better than a constant. Ridge logistic
    regressions on the same states do better (propensity MSE 0.061 against
    0.083), but their estimates are still 0.13 above truth-based AIPW
    (`frozen_linear_heads.py`, post hoc). Better heads alone would not rescue
    the frozen model.
- **LoRA removes most of the bias.** Its nuisance errors stay well above those
  of correctly extracted values, and its standard errors are about 0.03 rather
  than 0.02.
- **Concept discovery: 9 of 10 catalogs recover all five variables.** In seed
  101 T2, the merge step put creatinine clearance (mL/min) and two clock-time
  variables into one `time_related_event`, although its own stated reason says
  they are kept separate. A quarter of the patients then have no value and 28
  have a clock time or duration instead. The estimate is 0.261, against 0.239
  with supplied concepts and 0.248 with clipping.
- **Extraction: nearly exact for supplied concepts** (at least 99.7% in every cell).
  In seed 505 T1, the discovered definition contained a wrong unit conversion
  ("1 L/day = 1440 mL/min"), and the extractor applied it to 26 of 4,000 values
  that were already in mL/min, turning 40 into 57,600. Those values set the scale of
  the standardized column and hid the variable, and the estimate is 0.289,
  against 0.187 with supplied concepts. Clipping numbers to their 1st and 99th
  training percentiles gives 0.193.
- **Candidate-confounder screen:** it flags both C1 and C2, and nothing
  unrelated to them, in 8 of 10 cells. The exceptions are the two failures
  above: C2 is missed in seed 505 T1, and in seed 101 T2 the flagged variable is
  the mixed `time_related_event`. In seed 101 T1 it also flags a "clearance
  method" that the texts never state; the extractor made it up from the value.

## Limits

- The catalog is a reduced version of Stage 2: no aggregate review, definition
  refinement, extraction-failure filter, or post-extraction merging, and tighter
  merge limits. Its two failures are therefore not evidence about full Stage 2,
  whose review steps might catch them.
- The method was developed on 400 of seed 101's patients. The screen's rule for
  removing recodings together was added after that run.
- The clipping analysis was added after the seed 505 T1 failure was seen, so it
  shows the cause and is not a prespecified result.
- The rule that matches catalog variables to true variables was changed after
  one catalog (seed 505 T2) was seen; it does not affect any estimate.
- The T2 wording is fairly uniform, so T2 tests mild paraphrasing.
- Not run: 512- and 2,048-token texts, an effect that varies with histology,
  weaker signals, and OCI-style notes.
- Differences from the specification: extraction uses Stage 2's prompt rather
  than `VLLMFeatureExtractor`; the data-generating process is a new module
  rather than a `reequation.py` mode; a variable must have a value for at least
  5% of 200 discovery patients; merge groups are validated one at a time.

## Files

Code and usage: [`docs/text_recovery.md`](../../docs/text_recovery.md). Outputs
(not in git): `artifacts/text_recovery/pilot/`. Figure:
`python plot_ate.py OUT/evaluation/estimates.csv ate.png`.
