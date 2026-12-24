# V3.5 regression checks before the independent comparison

**611 passed, 9 failed, 1 skipped, 0 errors.** The [per-file counts](public/tests.csv) cover 621 distinct tests in 47 files. All 315 tests in the 25 files selected by the new-code group and all 40 selected V3.5 tests passed. The neural text GPU memory test skipped. This host could load the local TinyOncBERT files, but could not access an NVIDIA driver. Round 7 uses CPU throughout.

The nine failures were in the bit-for-bit historical comparisons for V3.1 through V3.3. We ran these comparisons again from the untouched starting revision. All nine test names and their full assertion messages, including the numerical discrepancies, matched. The [legacy audit](legacy.md) traces this difference, tests the later assertions skipped by each failure and records one API correction to apply after scoring. The historical tests and tolerances remain intact.

## Scope

This is a [selected regression suite](regression.py). The selection avoids executing prior private suites, old oracle replays, disallowed development draws and tests mixing those operations into other checks. It lists the ten omitted V3.5 functions, the omitted Round 4 integrity function and the six included benchmark functions individually. We used the existing optional SPLADE checkpoint for its historical tests. Neither trial arm uses SPLADE or MIL.

We ran 45 files on `7940dc96` and the two long-running files `test_neural_mil.py` and `test_unified_v35.py` on `1dca87c2`. The OCI implementation and both long test files were identical across these revisions. XML results were checked for duplicate tests. The totals do not add earlier passes, isolated debugging runs, generator checks, trial rehearsals or post-score tests. The twelve independent recount tests also passed separately.

## Reproduction

Use a clean checkout of `7940dc96` with the original Git history, offline model assets and the [selected tests](regression.py). Run from the root with an empty temporary output directory. The last command writes the complete table and returns a nonzero status when any test fails.

```bash
d=docs/swarm/round7
out=$(mktemp -d)
py=$HOME/thisenv/bin/python
"$py" "$d/regression.py" list "$out" > "$out/list"
while read -r key
do
    "$py" "$d/regression.py" "$key" "$out" || echo "$key failed"
done < "$out/list"
"$py" "$d/regression.py" results "$out" > "$out/tests.csv"
```
