# How much should a study change the average prediction in each arm?

One new study can provide credible evidence about the average arm outcome even when there are too few patients to identify responders. The question here is whether to use a separate estimate of those averages to move all predictions up or down.

## A factual correction

Use the original treatment estimator to predict outcomes on both its context and query patients. For the context sample, cross-fit a second model that predicts arm outcomes and treatment assignment on held-out folds. Use three folds, probabilities clipped to .035 through .965 and arm-specific self-normalized inverse weights. For each arm, the second target for the shift is the average out-of-fold outcome prediction plus the weighted mean residual among patients in that arm. The estimates share observations and can have correlated errors. The [adjustment code](../oci/estimator_lab/adjustment.py) uses no query outcomes.

For arm $a$, let $v$ be the mean of the original context predictions and $w$ this second estimate, bounded to the allowable range for the endpoint. Choose the desired mean $v+t(w-v)$. The [implementation](../scripts/estimator_lab/align_means.py) shifts both context and query predictions in the arm by the same amount, clipping bounded outcomes. It chooses the amount that attains the desired **context** mean. For continuous outcomes the shift is exactly $t(w-v)$. For bounded outcomes a one-dimensional search solves the monotone constraint. The shift with clipping minimizes squared change subject to the mean and bounds, by a Lagrange multiplier on the mean constraint.

The target population for reporting the ATE is still the query population. In particular, we do not force its average to equal the context estimate. The procedure presumes the same additive calibration error in both populations. It can fail after transfer to a population with different treatment effects, hidden confounding or a different mix of treatments.

For intuition, ignore clipping. Write $b$ for the original query mean error and $d=w-v$ for a study's proposed shift. The change in average squared error over studies is $2tE[bd]+t^2E[d^2]$. The best $t$ for this criterion, if $E[d^2]>0$, is $-E[bd]/E[d^2]$ clipped to the unit interval. In particular the extra estimate must move against the initial error to be helpful. Greater variability in the correction can make aggressive adjustment worse. This argument applies to arm means and to their contrast. Neither the error nor the optimal multiplier is observed on new patients.

## Exploratory checks

Compare no shift, halfway and full correction. The [text illustration](../scripts/estimator_lab/repeated_demo.py) led to this question. We repeated that design on 192 independently generated sets of patients, including the 128 already used in the illustration. We also tried the original 37 studies of the [public development suite](pfn_estimator_other_suite_2026-12-19.md) at their original seeds. These experiments use the original hybrid reader. The columns show no shift, half and full correction, respectively.

| Panel | ATE error | CATE error | Arm error | Arm calibration error |
|---|---:|---:|---:|---:|
| Text illustration, binary | 2.26 / 1.79 / 1.89 | 4.00 / 3.76 / 3.81 | 2.38 / 2.28 / 2.33 | 2.21 / 2.11 / 2.15 |
| Public binary | 3.68 / 3.48 / 3.86 | 8.09 / 8.00 / 8.17 | 7.07 / 7.01 / 7.06 | 3.58 / 3.46 / 3.56 |
| Public continuous | .040 / .028 / .026 | .148 / .145 / .145 | .177 / .177 / .177 | .049 / .047 / .049 |

Values are RMSE in percentage points for binary outcomes or in context outcome SD for continuous outcomes. Within-study personalization was essentially unchanged, as expected for a nearly constant correction. In the original public binary studies the full correction increased the mean signed error from 1.10 to 2.04 percentage points.

## Planned check on new patients

Use [twelve more draws](../scripts/estimator_lab/offset_check.py) of the same 37 public specifications. Use a new seed range with offsets $683000000+1000000k$ for $k=0,\ldots,11$. These patients differ from those used to assess [within-study model selection](pfn_estimator_factual_choice_2026-12-19.md). Compare the halfway correction against no correction for ATE RMSE, then check arm error, calibration and CATE. Full correction and modality breakdowns are secondary. Keep both endpoints separate. Resample whole repetitions 4,000 times with replacement to summarize sensitivity to the observed sample. This is an assessment of simulation variability for this particular set of designs. There are no survival outcomes in this suite.

## Reproduction

Prepare the [public observations](pfn_estimator_information_2026-12-19.md) and use a new output directory for each experiment.

~~~bash
bundle=research_models/study_effects
id=$(sha256sum "$bundle/model.json" | cut -d' ' -f1)
for panel in public demo; do
    for part in 0 1; do
        python -m scripts.estimator_lab.align_checks "$part" --panel "$panel" --bundle "$bundle" --frozen "$id"
    done
    python -m scripts.estimator_lab.align_checks --panel "$panel" --bundle "$bundle" --frozen "$id"
done
for part in 0 1; do
    python -m scripts.estimator_lab.offset_check "$part" --bundle "$bundle" --frozen "$id"
done
python -m scripts.estimator_lab.offset_check --bundle "$bundle" --frozen "$id"
~~~

## Result on the 444 additional simulations

**The halfway correction helped on continuous outcomes. There was no clear improvement for binary outcomes.** These were 12 new draws of the same 37 study designs, with 27 binary and ten continuous designs per draw. They test sampling variation within the original collection. We kept the frozen model for the other comparisons.

| Outcome | Adjustment | ATE | CATE | Arm outcomes | Arm calibration |
|---|---|---:|---:|---:|---:|
| Binary | None | 2.623 | 7.839 | 7.256 | 2.966 |
| | Half | 2.626 | 7.840 | 7.275 | 3.011 |
| | Full | 3.161 | 8.035 | 7.372 | 3.238 |
| Continuous | None | .0479 | .1657 | .1635 | .0560 |
| | Half | .0420 | .1641 | .1630 | .0544 |
| | Full | .0482 | .1658 | .1637 | .0565 |

The changes in ATE RMSE for the halfway correction were +.003 percentage points for binary and −.0059 context standard deviations for continuous. The paired resampling ranges were [−.129, +.166] and [−.0099, −.0022]. Calibration error in the binary studies increased slightly. The halfway correction changed within-study gain by about .001 percentage points for binary and zero for continuous. A study-wide shift can help the average without improving the ranking of patients.

The result warrants a continuous-outcome comparison on new study designs. It provides no basis for a universal adjustment. The run used identifier `0d1e4c0ccd0a2bfd0bd508eed4e903d3a7dd34efdb49eb5463f71ff25c4283fe`.
