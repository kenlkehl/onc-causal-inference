# What is verified after the Round 7 audit

The [historical verification](../round7/verify.md) and the following experiments answer different questions. The former reconstructs the recorded comparison from its original Git tree and saved predictions. None of the post-trial fits used a retired scenario. The independent generator and eligibility rules are unchanged.

## Acceptance checks

The [results](probes.json) were computed for all 13 inputs under each setting with the repaired estimator at `370c4012`. The fingerprint `9674bcba589b0863430ed6e2be9bb3fa9ea2b02f1edc0c790d85ee42d1239bae` covers Python estimator files, the factual worker, acceptance runner and public probe dependencies. These are known regression and stress examples. The thresholds have not been relaxed.

Both methods passed all eight checks outside the noise experiment. All 13 reference checks agreed on every reported detail with their original trial counterparts. The candidate's numerical details changed on every check. No pass or fail changed. The maximum error under coding changes was .00116 for the reference and .00141 with all six options (tolerance .002). Changing the other query patients changed the recorded arm predictions by less than 5 × 10⁻¹⁰.

### Additional irrelevant measurements

Here PEHE is the root mean squared error of the predicted conditional effects on query patients. The first pair of columns for each method shows PEHE on the same draw with eight original features and with 200 unrelated features appended. The study seed is 61 plus the estimator seed.

| Estimator seed | Reference clean | With noise | Ratio | All six clean | With noise | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.24544 | 0.36334 | 1.48034 | 0.23934 | 0.42420 | 1.77233 |
| 1 | 0.34220 | 0.61752 | 1.80456 | 0.33898 | 0.59679 | 1.76056 |
| 2 | 0.41991 | 0.56055 | 1.33495 | 0.41485 | 0.56001 | 1.34993 |
| 3 | 0.29061 | 0.46517 | 1.60067 | 0.29344 | 0.45846 | 1.56236 |
| 4 | 0.26734 | 0.47443 | 1.77461 | 0.26985 | 0.45283 | 1.67809 |

The [test](../../../scripts/swarm/round7_probes.py) requires a ratio no higher than 1.25 and separately limits error in the population effect. All ten comparisons met the population-error criterion and **all ten failed the ratio criterion**. The median ratio was 1.601 for the repaired reference and 1.678 for the revised bundle. The bundle had slightly lower noisy PEHE on four of five seeds. On the first seed it was .061 higher, enough to leave its mean noisy PEHE slightly worse overall (.49846 versus .49620). Changing both the data sample and algorithm seed limits attribution. Five paired results do not establish either method's general superiority.

## Regression selection

**760 passes, one GPU skip, nine inherited failures and no errors across 770 tests in 59 files.** This includes 40 direct V3.5 passes, 26 recovered checks and nine publication verification tests. The nine failures in legacy V3.1, V3.2 and V3.3 each reproduced the exact assertion message and numerical discrepancy recorded on the untouched starting code. The CPU run skipped the neural text GPU memory test. The original test tolerances remain intact.

In addition, the separate comparison utilities passed [six maintenance checks](../round7/maintenance/test_check.py), [four tests of the error breakdown](../round7/test_error_breakdown.py) and [ten summary and matching tests](test_summarize.py). Their 20 passes are outside the 770. The 2,000 supplemental [support screens](support.md) also reproduced the recorded CSV exactly.

The [full file counts](tests.csv) use the expanded [runner](../round7/regression.py) at `f1f37267`. The ledger below explains why the exclusions remain explicit. A passing test of one current artifact format would not validate every historical merger. See also the earlier [inherited failures](../round7/legacy.md) and [pretrial selection](../round7/regression.md).

| Excluded historical function or area | What is tested independently now |
|---|---|
| December 21 risk sets and positivity | Exhaustion, strict JSON, positivity cliffs, query independence, bound scaling, outcomes beyond horizon and slash syntax |
| D22-3 and D22-6 | Encoder-invariant support and worst subgroup on new examples, plus four text-policy configurations |
| F49-2 | Late loss, arm reversal, small complement, seven reference withdrawals and paired controls |
| F49-3 | Two-inner-fold isolation and arm-specific horizon reporting |
| A0B-3/4/6 and A60-4 | Stack sizes, normalized propensity, empty survival stacks, five out-of-fold arrays, current prediction round trip and tamper rejection |
| Archived integrity test | Active rejection of an uncommitted source tree without executing the archived verifier |
| Historical provenance, F49-5 and R5 driver | Still excluded. Historical manifest, retired-suite, merger, serializer and exact generator assertions are outside this check. |

The [26 recovered cases](../../../tests/test_round7_public_legacy_coverage.py) include a test that initially assumed the historical subfold seed 547. Round 7 aligns the midpoint stack with the earlier training split using seed 419 in the first fold. The earlier test selected ten different patients out of 24. The corrected check verifies both the patient indices and the split, alters only held-out outcomes, and requires exactly unchanged predictions for every captured midpoint candidate before fitting stack weights. It detects influence on a candidate even if its final weight is zero.

I also ran the [trajectory example](../round7/trajectory_example.py) against the updated source export. Reversing the earlier readings separately for a lab, vital and patient-reported outcome changed the respective slope and arm predictions with no notes or manual columns. The complete example output matched that at `fb99b854`. The estimated effect stayed flat at .48287. This is a check of the input path.

## Verification status

I ran the [historical replay](../round7/verify.md) with both independent recount and public verification. All 100 saved fits, 50 paired comparisons, primary losses, paired Monte Carlo standard errors and decision rules matched. The public replay verified 36 development and 128 width fits. The separate [maintenance replay](../round7/maintenance/README.md) verified the 36 later development fits and 18 retrospective starting fits, then reproduced both comparison tables. These checks use previously recorded results and matching historical source.

## Reproduce

Use the lab's offline Python and encoder files, the original Git history and the optional assets for the legacy tests. The following command verifies the additional [exposed development comparison](development.md) from the preserved 65 outputs. It uses the exact source with the new advisory-aware public scorer. It does not fit a model.

```bash
set -euo pipefail
repo=$PWD
a=docs/swarm/round7_response
py=$HOME/thisenv/bin/python
tmp=$(mktemp -d)
git archive 5828850f -- oci scripts benchmarks docs/swarm/round7/public "$a" pyproject.toml | tar xf - -C "$tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false
(
    cd "$tmp"
    "$py" -I -B "$a/development.py" verify "$repo/$a"
    "$py" -I -B "$repo/$a/projections.py" > "$tmp/projections.csv"
    cmp "$tmp/projections.csv" "$repo/$a/projections.csv"
    "$py" -I -B - "$repo/$a/probes.json" <<'PYTHON'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path.cwd()))
from scripts.swarm.round7_score import checked_probes
print(checked_probes(json.loads(pathlib.Path(sys.argv[1]).read_bytes())))
PYTHON
)
"$py" -I -B -S "$a/summarize.py" > "$tmp/summary.json"
cmp "$tmp/summary.json" "$a/summary.json"
"$py" -I -B "$a/versions.py" > "$tmp/versions.csv"
cmp "$tmp/versions.csv" "$a/versions.csv"
```

For the expanded regression selection follow the [regression instructions](../round7/regression.md) at `f1f37267`. Use [the original acceptance runner](../../../scripts/swarm/round7_probes.py) at `370c4012` to rerun only the public probes. Keep any regenerated files in a fresh temporary directory. The probe file contains component results and metrics. It has no per-patient predictions. Its source digest and settings bind the implementation checked here.
