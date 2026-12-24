# Repeating the public sparse assignment comparison

24 December 2026 · Post-selection sensitivity · Synthetic tabular inputs

**The repairs restored the forest expert. They did not solve the oscillatory null.** On that scenario all eight intervals missed zero and all eight predictions had false variation. The option remains suitable for testing only.

## What was held fixed

The [original experiment](tabular.md) informed [selection](selection.md). This repeat used its [plan](tabular_plan.md) and the same 16 pairs of factual and target digests, case order and seed. We used a clean export of `1dca87c2c249aa1317425c48e626ac7800770edb`, including the [forest repair](repairs.md#signed-forest-predictions), auxiliary fold changes and constant-column fixes. Both settings have the sparse effect prior on. Only **q** adds the sparse treatment model. This isolates that option within the repaired version. Differences between the earlier run and this one cannot be attributed to any one repair. These arms differ from the main trial.

All 32 runs released without advisories or warnings. No attempt was replaced. The earlier records contained 1,600 forest exceptions. The repeat had no recorded fallbacks. The mean forest weight in the effect stack exceeded 10⁻⁸ on 11 of the 32 fits, reaching .169. Participation in a stack does not imply a nonconstant final estimate.

## Four draws per scenario

Absolute average-effect error compares with the population target. Conditional error (PEHE) is root mean squared error over queries. Propensity RMSE uses held-out context patients. Each arrow goes from the sparse prior alone to the same estimator with sparse treatment prediction. Values are in the units of the respective scenario.

| Scenario | Propensity RMSE | Absolute ATE error | PEHE | Interval hits | Gate opens |
|---|---:|---:|---:|---:|---:|
| Curved null | .1990 → .0966 | .2401 → .1581 | .2470 → .1581 | 2 → 4 | 2 → 0 |
| Oscillatory null | .1907 → .1906 | .4330 → .4335 | .5452 → .5477 | 0 → 0 | 4 → 4 |
| Mixed effect | .1887 → .1009 | .2812 → .0355 | .6243 → .4666 | 1 → 4 | 4 → 4 |
| Binary effect | .1411 → .1130 | .0266 → .0322 | .1340 → .1436 | 4 → 4 | 4 → 4 |

Although propensity error decreased in every scenario mean, absolute ATE error decreased on just 8 of 16 individual draws. The binary example lost PEHE on three draws, with the largest increase of .0371 on draw 5602. The mixed example improved PEHE on all four but had slightly worse ATE error on draw 5602. Even the curved null had a .0756 loss in absolute ATE error on draw 5603. The oscillatory null lost a little ATE accuracy on each draw. Overall there were five newly covered draws and no lost hits. Null openings went from six to four. The earlier selection rule would still pass. An aggregate pass cannot rule out a large systematic confounding error.

## Replay without fitting

The [roster](public/tabular_repaired_roster.csv), [attempts and predictions](public/tabular_repaired.tar.gz), [scores](public/tabular_repaired.csv) and [checksums](public/tabular_repaired.sha256) permit replay. The driver verifies a subset of the source files. Use the named Git export for the complete code. The following reproduces the CSV byte for byte in the study environment, checked with Python 3.13.7.

```bash
set -euo pipefail
src=$(mktemp -d)
out=$(mktemp -d)
pub=$PWD/docs/swarm/round7/public
(cd "$pub" && sha256sum -c tabular_repaired.sha256)
git archive 1dca87c2c249aa1317425c48e626ac7800770edb -- oci scripts docs/swarm/round7 | tar xf - -C "$src"
cd "$src"
export PYTHONPATH=$PWD OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
driver=docs/swarm/round7/tabular_pipeline.py
~/thisenv/bin/python "$driver" "$out/scoring" --prepare
cmp "$out/scoring/roster.csv" "$pub/tabular_repaired_roster.csv"
tar xf "$pub/tabular_repaired.tar.gz" -C "$out/scoring"
~/thisenv/bin/python "$driver" "$out/scoring" --score "$out/check.csv"
cmp "$out/check.csv" "$pub/tabular_repaired.csv"
```
