# Matched survival pilot

## What the experiment asks

How much does predicting a curve change errors in patient-specific benefit
when both models learn from the same restricted mean survival time (RMST)
targets? The experiment uses the tabular PFN trained jointly on binary,
continuous and survival studies. This is a short, synthetic development
experiment. The comparison and reporting plan below were specified before
running the four fits on the G4 node.

### Analysis plan

The primary result is the **difference in treatment-effect RMSE in days at
730 days**, `curve_rmst_only` minus `direct_multi_rmst`. A negative value
favors the curve. Use the library panel under its original treatment assignment
with at least one observed patient still at risk in each arm at day 730. This
is a minimal empirical support check. It cannot guarantee adequate overlap for
an individual or independence of censoring.

Report all studies, those with at least ten still at risk in each arm, and
those with no support in at least one arm separately. Also report 180, 365
and 1,825 days and distinguish simulated hidden common causes from their
absence. Compare with randomized assignment in the same generated populations.
These panel-specific support filters can select different studies. Report
arm error, variation within studies, null and timing challenges, and the impact
on the two other outcome types. Report survival-probability errors only for
models that predict curves.

Use paired predictions for each study and training replicate, with equal
weight per study. Pool squared errors before taking the root. Show the three
replicate results and a paired percentile interval from resampling entire
studies 5,000 times. It conditions on these three fits per model. It measures
variation across synthetic studies and omits uncertainty from another training
run and simulator misspecification. Individual predictions from separate fits
are scored separately, without ensembling.

### Controlled changes

| Model | Prediction | Survival supervision |
| --- | --- | --- |
| `scalar_rmst` | Direct restricted mean | Latest supported training landmark |
| `direct_multi_rmst` | Direct restricted means | All supported training landmarks |
| `curve_rmst_only` | Interval hazards integrated to restricted means | Same targets as direct multi-landmark |
| `curve_rmst_plus_nll` | Same interval hazards | Adds the observed event-time likelihood |

Compare the likelihood arm to the curve trained on RMST alone and compare
the two direct arms to assess the value of supervision at more times. These
are separate contrasts. The four arms do not estimate every interaction
between output type and loss. The unmodified starting model is an additional
reference. The single-landmark arm uses the same new encoder as the other
three fits, so its results do not directly measure production training.

Each arm starts from step 4,000 of the same mixed-outcome model and optimizer.
Within each of three replicates (3, 4, 5) all four new heads have the same
random initialization. Each fit receives 200 updates of six binary,
three continuous and three survival studies with the same data in the same
order. This amounts to 600 survival studies per fit. The fits share earlier
exposure to the production RMST task. The experiment measures short-run
adaptation from this checkpoint. It cannot establish which model would win
after full training or justify selecting a model for clinical use.

## Results on December 16, 2026

**Keep the existing mixed-outcome model for this training run.** The curve
and direct multi-landmark models differed by less than a day in two-year
benefit error. Both lost a substantial part of the starting model’s ability
to distinguish patients in the same study.

Of 125 library studies, 119 met the primary follow-up criterion. Each
study supplied 800 observed patients and 32 query patients. For each query,
the target is the difference in expected days alive through day 730 between
treatments 1 and 0. An arm error compares each treatment prediction with
its corresponding simulated mean. An effect error compares the difference
with the true difference.

| Model | Effect RMSE, days | Arm RMSE, days | Within-study correlation | Predicted within-study SD, days |
| --- | ---: | ---: | ---: | ---: |
| Starting model at step 4,000 | 52.88 | 72.29 | 0.191 | 18.92 |
| Direct, single landmark | 60.64 | 93.70 | −0.016 | 9.59 |
| Direct, multiple landmarks | 60.68 | 93.36 | −0.024 | 8.75 |
| Curve, RMST loss | 59.94 | 92.33 | −0.005 | 8.11 |
| Curve, RMST and likelihood | 59.93 | 93.32 | −0.017 | 7.89 |
| Always predict zero benefit | 66.58 | — | — | 0.00 |

The primary paired difference was **−0.74 days**, with a 95% study
bootstrap interval of **−1.78 to +0.18**. The three replicate differences
were −1.02, −1.13 and −0.06. Adding the likelihood changed error by
−0.02 days (−0.54 to +0.43). Adding landmarks to direct regression changed
it by +0.04 days (−0.66 to +0.69). The RMST-only curve’s error exceeded
that of the starting model by 7.06 days (3.83 to 10.76). The starting model
had already trained its survival output for 4,000 steps. All four new heads
had only 200 updates. That difference in training limits the comparison
with the starting model.

True within-study SD was 51.13 days, computed as the root mean square
of the study SDs. The correlation averages the 87 studies where true SD
exceeded 0.073 days. After subtracting each study’s mean effect, the
RMST-only curve had slightly more squared error than predicting no
within-study variation. The starting model reduced that error by 18.6%.

### Sensitivity to follow-up and treatment assignment

Each entry is the curve minus direct multi-landmark effect RMSE, in days.
The intervals use the same paired study procedure as the primary analysis.
The additional contrasts are exploratory.

| Population | Studies | Difference | 95% interval |
| --- | ---: | ---: | ---: |
| All, 730 days | 125 | −0.77 | −1.81 to +0.14 |
| At least 10 in each arm, 730 days | 106 | −0.80 | −1.89 to +0.16 |
| No support in one or both arms, 730 days | 6 | −1.87 | −7.28 to −0.22 |
| Supported, hidden common cause flag, 730 days | 12 | −1.06 | −4.55 to +3.13 |
| Supported, flag absent, 730 days | 107 | −0.72 | −1.79 to +0.25 |
| Supported, randomized assignment, 730 days | 121 | −0.27 | −0.93 to +0.31 |
| Supported, 180 days | 125 | +0.02 | −0.26 to +0.25 |
| Supported, 365 days | 125 | −0.24 | −0.88 to +0.26 |
| Supported, 1,825 days | 77 | −3.30 | −7.36 to +0.25 |

The six unsupported studies are extrapolations. No practical conclusion
follows from their narrow comparison. The hidden-cause flag refers to the
original source design. Its absence cannot establish exchangeability.

### What the curves captured

* When early harm and later benefit cancel at one year, the true effect by
  day 180 was −10.18 days. The RMST-only and likelihood curves gave −5.72
  and −5.88 days. They got the direction right in 68 and 71 of 72 study-fit
  pairs, respectively. Extending observation from day 180 to day 1,825
  left every day-180 prediction unchanged.
* For the original assignment panel with follow-up capped at five years,
  both curve models always gave compatible restricted means. The direct
  multi-landmark head violated a survival constraint for at least one arm
  in 41.0% of study-fit-query combinations. Mean survival in successive
  intervals must lie in [0, 1] and cannot increase.
* One randomized challenge had a true difference of 160.7 days in treatment
  benefit between two risk groups. Without dropout the RMST-only curve
  predicted −4.2 days. In a separate null challenge with severe differential
  dropout it predicted 33.0 days of benefit for the higher-risk group.
  There were no higher-risk treated patients left at day 365 in 23 of 24
  such studies. These failures matter when using the curves for individuals.

On a separate panel of 800-patient studies with 500 variables, the RMST-only
curve and direct multi-landmark model had binary effect RMSE of 0.1076 and
0.1068 (101 studies) and continuous effect RMSE of 0.3209 and 0.3203 context
standard deviations (62 studies). Neither difference resolves the survival
question.

### Reproduction

The [trainer](../scripts/train_joint_survival.py) and
[evaluator](../scripts/evaluate_joint_survival.py) require matching code and
input hashes. The dated experiment bundle preserves the exact implementation,
the original plan, fitted models, predictions and checksums. Use its source
snapshot to replay that run. For a fresh development comparison with the
current checkout, set `BACKBONE` to a joint checkpoint and `OUT` to a new
directory. Use the original training schedule length for that checkpoint.

```bash
torchrun --standalone --nproc-per-node=8 -m scripts.train_joint_survival \
  --backbone "$BACKBONE" --out "$OUT/fits" --replicates 3 4 5 \
  --steps 200 --schedule-steps 45000
torchrun --standalone --nproc-per-node=8 -m scripts.evaluate_joint_survival \
  --backbone "$BACKBONE" --fits "$OUT/fits" --out "$OUT/evaluation" \
  --replicates 3 4 5 --step 200
python -m scripts.summarize_joint_survival "$OUT/evaluation" \
  --output "$OUT/summary.json"
```
