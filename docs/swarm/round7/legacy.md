# Historical pipeline behavior

24 December 2026 · Before disclosure of the new generator

## Nine inherited failures

The historical tests for V3.1, V3.2 and V3.3 try to reproduce versions of the shared implementation frozen at `1d0a2da`, `7609efd` and `e3bb9335`. On the untouched Round 7 starting revision `ab45964c`, all nine comparisons stop at the first continuous arm prediction. The same nine failures, including the same floating-point values in the assertion messages, occurred in the first Round 7 regression run. Keep the tests intact. Running `pytest -k invariance_vs_frozen` on these three test files exposes the discrepancies.

| Test file | Classes compared | Largest difference in arm 0 for each class |
|---|---|---|
| V3.1 | Small baseline, V3 | .00617144, .00196700 |
| V3.2 | Small baseline, V3, V3.1 | .02288265, .00128662, .00128662 |
| V3.3 | Small baseline, V3, V3.1, V3.2 | .00318125, .00134446, .00192334, .00145991 |

The legacy reviewer traced the first material continuous difference to `099ca0ee`, which standardized the training response for local midpoint fits. That revision also changed survival handling at the horizon. Later changes to the Huber regression solver (`dd3ae76a`), weighted log loss (`1e9b8a84`) and diagnostics prevent exact replication of the old implementation. For example, the largest difference in the V3 arm-0 prediction on the first fixture was .00196695 at the midpoint change. On that fixture the Huber update subsequently changed ATE by about 3.0 × 10⁻⁷ and CATE by up to 5.8 × 10⁻⁷.

A separate return-value trace on the V3.3 continuous fixture run through starting V3.5 checked 50 local midpoint fits in five outer folds. All checked targets, local center and scale, inverse predictions and outer validation and query arm rescaling agreed exactly. This trace was specific to that fixture. The older code also logged 50 fallback events. See [separate diagnosis of forest failures and repair](repairs.md#signed-forest-predictions).

## What actually changed this round

The older comparisons stop on their first failed assertion. They cannot rule out a second regression. The [additional check](legacy_compare.py) runs all 27 combinations of fixture, estimator and endpoint in fresh source exports. Use the same estimator classes and seed as the historical tests. Compare against the start of this round, including all binary and RMST studies that the first assertion never reaches.

Every arm value, treatment effect, query propensity, ATE, SE, interval endpoint and gate coefficient matched exactly against `ab45964c` in [every comparison](public/legacy.csv) at `7940dc96`. The set of diagnostic keys changed on all 27. Moving the pooling metadata into the common resolution record also emitted seven extra fields on the older classes, even with text disabled. The three V3.2 cells also reported numeric preparation.

## Preserving the older API

The [reporting patch](legacy_reporting.patch) limits the detailed text and numeric receipts to V3.5. It leaves all V3.5 receipts, settings, statistical calculations and decisions intact. We tested it in a separate copy before accessing the independent laws. The complete comparison JSON now agrees byte for byte with the starting revision. See the [corrected comparison](public/legacy_compatibility.csv) and [three machine-readable extracts](public/legacy_outputs.tar.xz). These extracts contain the eight numerical fields, the gate coefficient and diagnostic names. They do not compare every nested diagnostic value. All 95 targeted checks passed, including nine new tests of sparse-arm and follow-up exits.

Keep the trial source identical to the public selection. Apply this precommitted reporting change only after the prediction and score commits. The nine older numerical failures are expected to remain.

| File | SHA-256 |
|---|---|
| Trial unified_v3.py | `aaa6f7ba2bba0d16a9ae3834d927ff26b94ad3be16fc116cd74cbe6848e70bc5` |
| With legacy reporting change | `bafd4c71b5904dc94f7cf2d6d8c1db24c4eab701378fccb8b31cec29a39891b6` |
| Planned test_round7_legacy_diagnostics.py | `42c0a80f4f1b6358a5cc7a9b165b7f57bcf767e5f771b41297d5b09f51160724` |
| Starting and corrected extracts | `ee8c0c3366eb905c060c5ac41c2807fc873d22ab5b9e28b304ee7a01cce8917d` |
| Trial extract | `d041a46b672b51f7c5e92b87b7a89bc2842b6b5f80e32d6f23225b70061a786d` |

## Replay

For the original and trial code, export `oci`, `benchmarks`, `scripts`, `tests` and `pyproject.toml` into separate temporary directories with `git archive`. Use `ab45964c` and `7940dc96`. For the reporting change, make a third export of `7940dc96` and apply the supplied patch with `git apply --unidiff-zero` there. Save the absolute path to this directory's `legacy_compare.py`. From each export run `~/thisenv/bin/python -I -B "$script" --fit "$output"` with CPU and one thread per numerical library. Set a different unused output path per export. Use `--compare` with the starting and either candidate JSON to reproduce a table. To compare only the saved results without fitting, run from the repository root.

```bash
set -euo pipefail
out=$(mktemp -d)
dir=docs/swarm/round7
tar xf "$dir/public/legacy_outputs.tar.xz" -C "$out"
for name in verification compatibility
do
    ~/thisenv/bin/python "$dir/legacy_compare.py" --compare "$out/legacy_unchanged.json" "$out/legacy_$name.json" > "$out/$name.csv"
done
cmp "$out/verification.csv" "$dir/public/legacy.csv"
cmp "$out/compatibility.csv" "$dir/public/legacy_compatibility.csv"
cmp "$out/legacy_unchanged.json" "$out/legacy_compatibility.json"
```
