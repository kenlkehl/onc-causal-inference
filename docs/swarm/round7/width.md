# Public paired width check

24 December 2026 · After selection and before disclosure · Continuous outcome

**Extra columns still hurt the candidate.** The candidate reduced the average increase in patient-level error for all three nonconstant shapes. On the dense shape, adding irrelevant predictors increased candidate error by more than 25% on all eight draws. On the product shape the candidate was better able to detect effect modification. The [separate five-seed acceptance check](probes.md) still vetoes a switch.

## What changed under added noise

The [public generator](../../../scripts/swarm/round7_development.py) draws 640 training and 400 query patients. Each width pair has identical patients, treatments, responses, relevant covariates and truths. It adds 160 independent normal columns and permutes the columns. Shapes share covariates, treatments and residual noise within a draw. The dense coefficients also change between draws. The population effect is −0.20 except on the zero control. Each of the eight draws 3000–3007 yields four shapes, two widths and two estimators. All 128 fits returned estimates without advisories or recorded fallbacks.

PEHE is the root mean squared error of the treatment contrast on the 400 queries. Cost is PEHE at 178 columns minus PEHE at 18. Change is candidate cost minus reference cost. Its Monte Carlo SE uses the eight within-draw changes for each shape. Values are in outcome units. The last column counts draws where the candidate reduced the cost.

| Shape | Reference 18 → 178 | Candidate 18 → 178 | Reference cost | Candidate cost | Change (SE) | Lower cost |
|---|---:|---:|---:|---:|---:|---:|
| Sparse | .3118 → .3905 | .2785 → .3053 | .0786 | .0267 | −.0519 (.0167) | 7/8 |
| Dense | .4007 → .6264 | .3989 → .5910 | .2257 | .1921 | −.0336 (.0181) | 7/8 |
| Products | .5142 → .8304 | .3736 → .5105 | .3161 | .1369 | −.1793 (.0339) | 8/8 |
| Zero | .0867 → .0710 | .0816 → .0678 | −.0157 | −.0138 | +.0019 (.0055) | 3/8 |

At 178 columns on products, the reference opened its gate twice and beat its own constant ATE on one draw. The candidate opened and beat its own constant on all eight. Average PEHE after removing the error's mean was .8267 and .4982 respectively. These draws use a small number of products, a favorable case for a sparse prior. The test changes several options together. It cannot separate the effect prior from the assignment model.

## Average effects and false variation

| Shape | Reference absolute ATE error 18 → 178 | Candidate absolute ATE error 18 → 178 |
|---|---:|---:|
| Sparse | .0864 → .0535 | .0819 → .0490 |
| Dense | .0916 → .0798 | .0878 → .0766 |
| Products | .0834 → .0793 | .0805 → .0779 |
| Zero | .0858 → .0710 | .0813 → .0678 |

Both methods' intervals covered every population target in these draws. On the null each opened once, on the same narrow draw 3004, with predicted contrast SD .0443 and .0224 respectively. Neither opened on a wide null. Averaging across widths, many draws share the same patients. The hit counts provide limited information about interval calibration. Query propensity RMSE rose with width from .0711 to .0826 for the reference and .0700 to .0808 for the candidate. Small average-effect errors can coexist with large errors in patient differences.

## Evidence

The [128 fit records](public/width_check.tar.xz) from `7940dc96` replayed to identical [draws](public/width_check.csv), [comparisons](public/width_check_pairs.csv) and [panel summary](public/width_check.json). The [matched width changes](public/paired_width.csv) require both methods at both widths on every draw. In a clean export containing these files and the original local encoder, check the summary arithmetic without fitting.

```bash
set -eo pipefail
d=docs/swarm/round7
~/thisenv/bin/python -I -B "$d/public_replay.py" width_check
~/thisenv/bin/python -I -B "$d/paired_width.py" "$d/public/width_check.csv" | cmp - "$d/public/paired_width.csv"
```
