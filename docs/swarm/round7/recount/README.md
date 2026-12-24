# Independent calculation

A separate reviewer wrote [recount.py](recount.py) from the public protocol and file formats, without reading the main scorer, actual results or generator. We clarified two representation details about the assignment ambiguity masks and the scope of advisory counts before disclosure. The reviewer checked that a query appearing in multiple ambiguity masks counts once. Twelve artificial tests passed. The coordinator formatted the code and wrote [compare.py](compare.py) to match the two output layouts. It compares every method and draw, the paired safety changes, primary averages and denominators, Monte Carlo standard errors and the two switch rules. Counts and decisions must match exactly. Floating-point values use relative tolerance 10⁻¹² and absolute tolerance 10⁻¹³.

On a separate disposable repository with a stand-in generator and estimator, the two implementations agreed across 50 mock cases. The comparison rejected deliberate changes to a conditional error, a primary Monte Carlo SE, a false-warning count and the final decision. The rehearsal produced no research estimates.

After official scoring only, use the clean generator archive as `source` and the working repository with the committed evidence as `repo`. The recount imports the generator directly, joins predictions by input digest and method, checks the frozen arrays and reconstructs the metrics. It never calls an estimator. It relies on the main read-only verifier for the source export and Git publication order. It shares the original generator and cannot rule out a shared error in those targets.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
folder=docs/swarm/round7
review=$source/$folder/recount
out=$(mktemp -d)
~/thisenv/bin/python -I -B "$review/recount.py" --source "$source" --repo "$repo" --after-scoring > "$out/audit.json"
~/thisenv/bin/python -I -B "$review/compare.py" "$repo/$folder/results" "$out/audit.json"
```
