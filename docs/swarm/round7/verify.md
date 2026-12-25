# Verify Round 7 from Git

Use the lab worktree with the original commit history. The suite is consumed. These commands check the evidence **without fitting the independent studies**. The [main report](report.md) explains the decision, the [preflight](preflight.md) explains who saw what, and the [research guide](using_v35.md) describes the current interface.

## Main check

Run from the repository root in the original environment. Keep the tracked evidence and results directories intact. Full verification reads several complete Git archives and regenerates all 50 datasets. On network storage it can take several minutes.

```bash
set -euo pipefail
py=$HOME/thisenv/bin/python
"$py" -I -B scripts/swarm/verify_round7.py --recount --also-public
```

The [wrapper](../../../scripts/swarm/verify_round7.py) uses the source, prediction and score commit IDs embedded in the script. It extracts the original estimator, generator, scoring and test code into a temporary directory. No subsequent code corrections are mixed into the trial. It checks the working evidence and results against the original Git objects. Changing an official file or placing additional files in those directories invalidates verification.

The wrapper now checks `compare.html`, `error_breakdown.csv`, `manual_columns.csv` and `independent.json` against publication commit `b2c24298`. It pins the amended report separately. With `--recount` the regenerated independent JSON must also match the published bytes. This verifies record integrity. It does not prove the accompanying interpretation or assess later estimators. [The audit response](../round7_response/report.md) describes the separate development checks on repaired code.

| Stage | Revision | Contents |
|---|---|---|
| E | `70d2350a` | [Estimator lock](lock.json) with settings, software, model and independent file digests |
| D | `0872ac6f` | Seven files from the generator and honesty reviewers |
| L | `96b850d2` | [Factual and truth inventory](evidence/seal.json) and [single launch](evidence/authorization.json) |
| P | `af2cefd2` | [Start](evidence/started.json), [jobs and logs](evidence/jobs.json), predictions and [frozen inventory](evidence/frozen.json) |
| C | `03a665c1` | [Cells](results/cells.csv), [pairs](results/paired.csv), [law averages](results/laws.csv) and [decision](results/summary.json) |
| After C | `fb99b854` | Retired launcher and both preannounced maintenance patches |

The five E through C revisions are consecutive. The verifier checks parentage, additions, worker receipts, input and target fingerprints, whole-file hashes and the score replay. The method and the anonymous factual hash bind each prediction to a study. The separate [recount](recount/README.md) recomputes the primary measures and decisions using the original generator and stored arrays. The main score replay checks all four output files byte for byte. The independent reviewer uses numeric tolerances and separate logic for the main measures.

The private replay relies on the Git record for model and environment provenance. It does not re-run models or re-establish the historical process environment. Use the environment matching the [lock](lock.json), including Python 3.13.7. The optional `--also-public` restores and checks 36 exposed development jobs and 128 paired-width jobs from their original archives. It does require the original encoder assets for the live fingerprint comparison. The 26 original public acceptance records are checked by the scorer. They contain the outcomes and component details, without full prediction arrays.

## Other published artifacts

These commands recreate the [offline display](compare.html), [independent calculations](independent.json) and [manual column inventory](manual_columns.csv). Use a clean export at D. The inventory is descriptive and does not test revised estimators.

```bash
set -euo pipefail
repo=$PWD
d=docs/swarm/round7
py=$HOME/thisenv/bin/python
out=$(mktemp -d)
mkdir "$out/source"
git archive 0872ac6f -- oci benchmarks scripts tests "$d" pyproject.toml | tar xf - -C "$out/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
(
    cd "$out/source"
    "$py" -I -B "$d/explore.py" "$repo/$d/results" > "$out/compare.html"
    "$py" -I -B "$d/recount/recount.py" --source "$PWD" --repo "$repo" --after-scoring > "$out/independent.json"
    "$py" -I -B "$d/manual_columns.py" "$repo" > "$out/manual_columns.csv"
)
for f in compare.html independent.json manual_columns.csv
do
    cmp "$out/$f" "$d/$f"
done
```

Use the later source archive for the [post-trial checks](maintenance/README.md). This replay uses only exposed inputs and the original public job records for that source. It also verifies the retrospective starting estimator on the same public draws and compares both sets of post-trial warnings patient by patient.

```bash
set -euo pipefail
repo=$PWD
d=docs/swarm/round7
py=$HOME/thisenv/bin/python
out=$(mktemp -d)
mkdir "$out/source"
git archive fb99b854 -- oci benchmarks scripts tests "$d" pyproject.toml | tar xf - -C "$out/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
(
    cd "$out/source"
    "$py" -I -B "$d/public_replay.py" development --out "$repo/$d/maintenance"
    "$py" -I -B "$repo/$d/maintenance/baseline_replay.py" --repo "$repo"
)
"$py" -I -B "$d/maintenance/check.py" > "$out/changes.json"
cmp "$out/changes.json" "$d/maintenance/changes.json"
"$py" -I -B -S "$d/maintenance/paired_history.py" > "$out/history.csv"
cmp "$out/history.csv" "$d/maintenance/history.csv"
```

## Boundaries of the checks

- These commands verify a fixed record. Reproducing the same calculation does not prove identification, independence of all historical activity, or correctness of a shared data generator. The [separate target checks](honesty.md) address the last question in part.
- General sealed launch and shard merge paths reject this suite. The current [coordinator](../../../scripts/swarm/round7_trial.py) rejects a new private run or score. Its fit helper is reserved for the two public rosters. Recovery and brand-new scoring remain unavailable.
- The dry run used a disposable repository and stand-in data, including a technical failure, a restricted recovery and detection of an altered prediction. The retirement rehearsal accepted the 18 development and 64 width entries and rejected the same 82 entries with changed payload hashes. The rehearsals were separate from the trial.
- A contributor with filesystem access can copy or modify source, and the Git history necessarily retains the old code. The checks prevent common mistakes and detect changes to this record. They are procedural safeguards under a shared account.
