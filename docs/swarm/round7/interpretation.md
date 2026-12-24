# Where the Round 7 errors occurred

The [official decision](results/summary.json) uses matched, scaled absolute population errors and scaled query root mean squared errors. This note explains the averages using the [recorded draws](results/cells.csv). A positive change in an error favors the reference. Every row below represents five draws of a single law. These are small, synthetic samples.

## Population error despite a flat effect

On the three true nulls, the candidate missed zero on 7 of 15 draws. Predictions were flat on **six of those seven**. The only null with a positive gate coefficient in either method was Dexterity draw 1. The coefficient fell from .50 to .25 and the SD of the candidate's risk differences was .0154. Its population interval [.0483, .1488] still excluded the true zero. Its point estimate was .0985. The two additional Dexterity hits on draws 3 and 4 had lower endpoints of −.00189 and −.00114.

The [predeclared diagnostic](diagnostics.md) splits the realized signed ATE error into five terms. At a given set of baseline measurements, write the true probability for arm a as p, the held-out fitted Riesz weight as w, the initial arm prediction as m and the true arm mean as μ. The product below is the mean of (1−pw)(m−μ) for arm 1 minus arm 0. Other terms account for the sampled baseline mix, realized assignment and outcome residuals, and the difference from the pre-target augmented estimator. These are signed sample identities. They can cancel.

| Law | Method | Total signed error | Context mix | Weight × outcome error | Assignment | Outcome | Final update difference |
|---|---|---:|---:|---:|---:|---:|---:|
| Dexterity, risk | Reference | .10668 | 0 | .09647 | .00159 | .00892 | −.00029 |
| | Candidate | .08167 | 0 | .06696 | .00330 | .01143 | −.00001 |
| Repletion, percentage points | Reference | .09238 | 0 | .09987 | −.00684 | −.00068 | .00003 |
| | Candidate | .08198 | 0 | .08518 | −.00622 | .00319 | −.00017 |
| Burden, score | Reference | 1.04083 | 0 | 1.20163 | −.05028 | −.11020 | −.00032 |
| | Candidate | 1.01264 | 0 | 1.16445 | −.04979 | −.10136 | −.00066 |
| Endurance, meters | Reference | −14.23271 | −.08928 | −15.22031 | .44777 | .63613 | −.00702 |
| | Candidate | −10.17027 | −.08928 | −10.39121 | .02304 | .30873 | −.02156 |

In these examples the large signed product remains after the change. The final difference is small. For Endurance the candidate improved held-out propensity RMSE from .1727 to .1536 and query arm RMSE from 31.19 to 28.77 meters. Yet the average ATE remained negative, and the product averaged −10.39 meters. On Burden, five entirely flat results in each setting left about one score unit of average bias.

The hypothetical residual loss minimizer in the [theory calculation](theory.md) gives another view. On Dexterity the candidate's average drift under the stored fits was .0739 and its average within-draw SD was .1113. On Burden these were 1.19 and 1.99. The actual model applies additional restrictions and selection. These numbers do not predict whether the gate opens. On Jaw a +.0309 product and a −.0229 outcome residual partly canceled. On Pattern the +.00425 product even had the opposite sign to the −.01511 total. The [law summaries](results/laws.csv) contain all available terms. This calculation omits survival and unsupported cases.

## Fitting real variation

Compare each method with predicting its **own** scalar population estimate on every query. This removes the need to choose a different estimator to serve as the flat prediction. Ratios and correlations are per-draw statistics averaged over the five draws. All 15 powered draws had varying predictions in both methods. PEHE is in original units. Centered PEHE removes the query mean error.

| Powered law | Method | PEHE | Centered PEHE | Own flat PEHE | Predicted SD / true SD | Pearson r | Calibration slope |
|---|---|---:|---:|---:|---:|---:|---:|
| Endurance, meters | Reference | 33.45 | 30.38 | 35.44 | .222 | .418 | 3.03 |
| | Candidate | 28.74 | 26.90 | 34.04 | .290 | .674 | 2.53 |
| Swallow extended, days | Reference | 41.19 | 40.43 | 70.28 | .710 | .833 | 1.20 |
| | Candidate | 43.36 | 42.83 | 70.26 | .642 | .816 | 1.30 |
| Transfers shared, risk | Reference | .1996 | .1978 | .2352 | .288 | .647 | 3.22 |
| | Candidate | .1929 | .1914 | .2348 | .357 | .632 | 1.84 |

Both methods beat their flat alternatives on **every powered draw**. Both underestimated the spread of effects on average. The candidate's correlation improved on Endurance and fell on both other powered laws. The calibration slope is the regression slope of the true effect on the predicted effect, with an intercept. It can exceed one when predictions are too compressed. This observation cannot justify applying a correction learned from these targets.

The weak Jaw scenario opened only on draw 1 in both settings. The reference and candidate correlations on that one draw were −.309 and −.311. The candidate's PEHE of .0866 exceeded its flat error of .0622. The other four correlations are undefined. All five heterogeneous Pattern controls beat their respective flat predictions in each setting. The candidate's PEHE of .1395 compares with .1783 for the reference and .2809 for its own flat prediction.

## Exploratory split of squared query error

After publication I calculated a further descriptive identity from the already released [cell table](results/cells.csv). It made no change to the score, switch or implementation. Write b for mean predicted minus mean true effect over queries, s and t for their respective SDs, and c for their covariance. On each draw,

    PEHE² = b² + (s−t)² + 2(st−c).

The last term measures imperfect alignment of the centered predictions with the truth. With both SDs positive it equals 2st(1−r). When either is zero it vanishes and correlation stays undefined. Each component is averaged in squared outcome units. The square root of a mean square need not equal the official mean of per-draw roots. Never add the following rows across outcomes.

| Powered law | Method | Mean PEHE² | Mean shift² | SD gap² | Misalignment |
|---|---|---:|---:|---:|---:|
| Endurance | Reference | 1119.66 | 196.06 | 651.26 | 272.34 |
| | Candidate | 827.00 | 102.51 | 534.29 | 190.19 |
| Swallow extended | Reference | 1710.02 | 66.56 | 473.89 | 1169.57 |
| | Candidate | 1889.02 | 48.44 | 669.25 | 1171.32 |
| Transfers shared | Reference | .04025 | .00074 | .02909 | .01042 |
| | Candidate | .03747 | .00062 | .02315 | .01370 |

In Endurance, all three terms improved. On Swallow, the worsening came mainly from less spread in already compressed effects. On Transfers, better spread offset poorer alignment. These identities cannot attribute the effects to any one option. The [full breakdown](error_breakdown.csv) covers all 80 identifiable results. The [calculation](error_breakdown.py) checks the decomposition against centered errors, correlations where defined and each method's flat comparator. [Four unit tests](test_error_breakdown.py) include flat, perfectly ordered, reversed and inconsistent examples.

```bash
set -euo pipefail
d=docs/swarm/round7
out=$(mktemp)
~/thisenv/bin/python -I -B -S "$d/error_breakdown.py" > "$out"
cmp "$out" "$d/error_breakdown.csv"
```
