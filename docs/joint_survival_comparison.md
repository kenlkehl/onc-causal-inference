# Three-arm survival pilot with pretrained interval heads

This report describes the experiment at revision `ee75d7c`. The temporal
models received additional pretraining and a different observation model
and loss from the scalar PFN. Its results cannot identify the effect of
predicting curves or establish superiority of scalar RMST.
The [four-arm experiment](matched_survival_comparison.md) isolates those
changes and supplies the current training commands.

The question is whether adding survival curves changes a shared model’s ability
to estimate treatment effects for binary events, continuous measurements and
time to an event. The comparison updates all trainable PFN layers. It also
checks when a model can identify early harm, late benefit and differences
between patient profiles.

## Three fits on the same data

All fits start with the same mixed tabular PFN and AdamW state. In the main
experiment the starting point is step 1,000 of Round 1 with structural role
labels. The two temporal heads start from the final weights of the
[frozen-backbone experiment](survival_curve_pilot.md). Those heads each
previously trained on the same 4,096 survival studies. This design asks
whether joint fine-tuning works after that preparation. It leaves performance
from a completely random start open.

| Fit | How it uses a survival study | Clinical output |
| --- | --- | --- |
| `scalar` | The production conditional working-time transformation, followed by the ordinary PFN histogram, treatment-effect, role and propensity losses at the study cutoff | Restricted mean survival time (RMST) per arm and its difference at the supplied horizon |
| `direct` | An interval head with direct predictions of restricted means. It learns from arm and treatment-difference errors at six times | Separate RMST estimates at the six supervised landmarks |
| `curve` | A positive event rate for each arm and interval. It learns from the observed event likelihood, arm survival probabilities and the two RMST errors | Two survival curves, integrated RMST and both treatment contrasts at requested times through day 1,825 |

The temporal models use the same risk-set summaries and head architecture.
Both pass observed event residuals through the shared PFN with treatment coded
in both directions. They average the two sets of arm predictions after restoring
the original order. Gradients through the shared channel update weights also
used for continuous and binary studies. The fixed summaries use only baseline
covariates, treatment and observed context follow-up. The two temporal models
receive matched structural hints, with explicit role and propensity losses on
binary and continuous studies. The scalar model also receives those auxiliary
losses on survival studies.

The curve and direct fit comparison holds the head design and earlier
survival-study count fixed. It measures the combined change in output
parameterization and objective. The scalar comparison measures the full
package, including changes in inputs and previous exposure to survival data.
The scalar experiment supplies a common benchmark for the current approach.
It uses the expanded follow-up distribution of this experiment.

## Matched study streams

Each update averages 12 entire studies, with six binary, three continuous and
three survival outcomes. All models see the same study at each position in
the batch, including the same patients, predictors, assignments, role hints,
outcomes, censoring and oracle labels. Training seeds are even. The joint code
assigns a distinct block to each replicate and hashes study contents in global
order so a different stream cannot silently enter scoring.

Each of two replicates runs 400 updates per model. The replicate changes the
study stream. It keeps initial weights fixed. Each study has 128 query patients
and 160 to 3,200 context patients sampled on a log scale. Requested widths are
8, 32, 128, 500 or 1,000 columns. The production training preset can draw much
larger contexts. The short comparison also scores eight large-context studies
separately.

* Binary and continuous studies draw from the Round 1 library with the
  requested outcome. Their loss uses the original categorical histogram,
  effect, propensity and structural-role supervision.
* Survival studies draw covariates and treatment assignment from the same
  library. The event law uses exponential, Weibull, delayed, waning or crossing
  effects. Censoring can be absent through the study horizon, administrative,
  independent, differential by arm or dependent on baseline measurements and
  arm. Study cutoffs are 180, 365, 730, 1,095 or 1,825 days with probabilities
  5%, 10%, 15%, 10% and 60%. A common treatment coefficient can still give
  different patients different absolute time gains.
* The simulated truth is evaluated independently of administrative follow-up.
  Synthetic arm and effect labels extend to five years even when observed
  follow-up ends sooner. This teaches extrapolation under the chosen prior.
  In a real study, follow-up beyond available support remains unidentified.

The shared optimizer retains the original learning-rate schedule. The head
uses fresh AdamW moments and a learning rate of 0.00025. Shared and head
gradients are clipped separately at norm one. Each run stores a recovery state
and evaluation weights at the midpoint and final update. The primary comparison
uses the final update for every fit.

## Scoring

Only the unsealed selection tier participates. The native study monitor
includes 64 main studies and 185 additional studies with 800 context patients
and 500 requested predictors. Separate panels cover 32 small-feature studies
and eight with 20,000 context patients. Scores use no hints unless a panel
explicitly requests them. Continuous errors use the context outcome standard
deviation, binary errors use risk differences and native survival errors are
fractions of each study’s horizon.

The survival library panel reuses the same 125 studies from the original
pilot. The primary RMST comparison caps follow-up at each requested horizon.
The separate early-harm diagnostic also tests longer observation windows. The summary reports days gained, arm error, curve accuracy,
within-study correlation and calibration slope. It also separates studies
with at least ten patients still at risk per arm from those where one arm has
exhausted follow-up. Additional randomized two-group studies expose sign
errors, treatment timing and extreme differential censoring. These cases
were used during development and act as diagnostics.

The primary quantity is the root mean square error (RMSE) of the patient
treatment effect. RMSE pools squared errors over both fitted replicates.
All methods and replicates for one study stay together in each of 5,000
paired bootstrap resamples. Negative curve-minus-comparator differences favor
the curve. These intervals describe sensitivity to the studies being scored,
conditional on the trained models. Two streams give limited information about
variation from training itself.

Within-study centering removes the mean benefit in each study before assessing
personalization. Centered skill compares error with assigning everyone the
true study-average effect. A slope above one means that the fitted spread
would need to increase under a linear recalibration of true effects on
predicted effects. A low overall RMSE can coexist with errors in individual
profiles and in the timing of treatment effects.

## Results of the two-stream pilot

The table gives patient treatment-effect RMSE after 400 joint updates per
fit. Each value pools errors across both fitted replicates. Lower values
mean more accurate predictions. The comparison uses synthetic development
studies. All models saw the same training studies in the same order within
each replicate.

| Outcome | Studies | Scalar | Direct | Curve |
| --- | ---: | ---: | ---: | ---: |
| Binary, percentage points | 121 | 11.42 | 11.26 | 11.26 |
| Continuous, context SD | 73 | 0.353 | 0.361 | 0.351 |
| Two-year RMST, days | 125 | 55.18 | 52.97 | 53.37 |
| Five-year RMST, days | 125 | 149.62 | 143.06 | 144.38 |

The curve maintained binary and continuous accuracy over these short runs.
At two years its RMST effect error was 1.81 days lower than scalar (95% paired
bootstrap interval for the change −3.53 to −0.01) and 0.40 days higher than
direct (−0.46 to +1.23). Before joint training its two-year error had been
53.34 days. The estimates give little evidence of a gain over either the
matched direct head or the initial curve head. Both temporal heads
received additional survival training before this comparison.

**Early effects need a separate check.** The archived main timing panel
has cutoffs of 365, 730 and 1,825 days for this case. The day-180 observation
window comes from a separate truncation check. In 24 randomized simulations with
early harm followed by benefit, treatment cost 10.2 days of survival on
average through day 180. With follow-up capped there, the curve estimated
2.6 days lost. With two years of records, it estimated 2.2 days gained over
the same first 180 days. The direction was correct in 42 of 48 study–fit
pairs using the shorter records and 8 of 48 using the longer ones. The
scalar model, which uses records through the requested horizon, estimated
9.2 days lost and got the direction right in all 48 pairs. Only the
180-day observation window gives both models the same information in
this comparison. The scalar estimator truncates later records at day 180
by construction. Everyone was
followed until failure or the administrative cutoff. This example tests
timing separately from differential censoring.

This particular sign error can be separated from the choice of time grid.
When each interval received the constant event rate that reproduced the
true arm survival at its endpoints, integration on the 28-interval grid
gave 10.13 days lost through day 180. The exact loss was 10.18 days.
The grid allowed an accurate estimate of the early loss.

The curve used 1.65 times the training time per update of scalar on eight
RTX PRO 6000 GPUs with the pilot cohort sizes. The standard training preset
continues to use scalar RMST. Performance from random initialization, over
a full training run, with multimodal inputs and on real patient records
remains open.

## Recheck early harm with the archived fits

The following command uses the 24 timing simulations. It verifies that
the first 180 days are identical across observation windows before evaluating
either fit. Each reported count is out of 48 study–fit pairs.
Set `R` to the original three-arm experiment directory.

```bash
python -m scripts.check_survival_timing --allow-historical \
  --checkpoints "$R/fits/rep0/curve/step400.pt" "$R/fits/rep1/curve/step400.pt"
```

The archived encoder combines event residuals across the whole observation
window and allows attention to later intervals. Replaying these weights
requires an explicit flag and the recorded encoder digest. For new
training and evaluation, use the [matched protocol](matched_survival_comparison.md).

## Using one fitted curve checkpoint

This example uses the archived model with its original settings. The current
native curve checkpoints use the same loader without `allow_historical`.
Each call takes a labeled context cohort for one endpoint.

```python
from pathlib import Path
from oci.tabular_pfn.cli import predict_tabular
from scripts.predict_survival_curves import load_curve_model

path = Path("artifacts/joint_survival_20261216/fits/rep0/curve/step400.pt")
model = load_curve_model(path, "cuda", allow_historical=True)
for kind in ("binary", "continuous"):
    predict_tabular(
        model.backbone, f"{kind}_context.parquet", "queries.parquet",
        f"{kind}_predictions.parquet", outcome_type=kind,
    )
```

For survival, construct `CurveInputs` from the context and query tables.
The prediction contains both arm estimates as well as contrasts.

```python
import pyarrow.parquet as pq
from scripts.predict_survival_curves import as_table, from_tables

ids, data = from_tables(
    model.backbone.cfg, pq.read_table("survival_context.parquet"),
    pq.read_table("queries.parquet"), ["risk_group"], "days",
)
prediction = model.predict_curve(data, [47, 180, 365, 547.5, 730, 1825])
pq.write_table(as_table(ids, prediction), "curve_predictions.parquet")
```

Replace `risk_group` with the pretreatment features for the study. The
[interval guide](patient_intervals.md) explains paired context resampling
and why a nominal interval can miss a biased estimate's target.
