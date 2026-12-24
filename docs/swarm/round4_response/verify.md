# Verifying the audit response

Use a trusted checkout containing this response. The estimator and trial guards are at `be0481bd`. The archived candidate in the matched comparison uses `82949bab`. The current trial command only verifies evidence. The computations below never fit on R6.

The recorded CPU environment used Python 3.13.7, NumPy 2.3.5, SciPy 1.15.3, scikit-learn 1.6.1, LightGBM 4.7.0, PyTorch 2.13.0, Transformers 5.19.0, PyArrow 25.0.0 and pytest 9.1.1.

## Read-only checks

Use Bash at the swarm lab root, the local environment with the clinical encoder, and empty scratch directories. The legacy fixture tests require the synthetic examples, including the Parquet files in `synthetic_data/example_synthetic_datasets`. The checksums bind the new data files and scripts to this checkout.

```bash
set -euo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
py="$HOME/thisenv/bin/python"
response="$PWD/docs/swarm/round4_response"
scratch="$(mktemp -d)"
export OCI_ROUND4_ARCHIVE="$scratch/archive"
mkdir "$OCI_ROUND4_ARCHIVE"
git archive 82949bab7955645065e5b016f7f3b068d9c0ab8a \
    oci benchmarks scripts tests docs/swarm/round4 pyproject.toml |
    tar -xf - -C "$OCI_ROUND4_ARCHIVE"
"$py" -m scripts.swarm.round4_trial verify docs/swarm/round4 --archive "$OCI_ROUND4_ARCHIVE"
sha256sum --check --quiet "$response/SHA256SUMS"
"$py" -m docs.swarm.round4_response.recheck "$scratch/recomputed"
for file in matched.csv factorial.csv support.csv noise.csv diagnostics.json
do
    cmp "$scratch/recomputed/$file" "$response/$file"
done
```

See the [historical numerical verification](../round4/verify.md) to recompute the original scores and summaries using the original archive. The [publication hashes](../round4/integrity.md) are retrospective. Rechecking the stored files is distinct from generating independent new evidence.

## Test coverage

[Results by file](tests.csv) total **553 passed and one skipped** across 554 distinct cases, including the 471 from the original review. PyTorch reported zero CUDA devices, so the GPU memory check in `test_neural_text.py` remains unverified. One harness test failed in the minimal source export because its synthetic Parquet fixture was absent. It passed with access to the original worktree fixture. The legacy SPLADE checkpoint test initially skipped in the export and passed using a local copy of the existing worktree checkpoint. The CPU test totals include both reruns once each. The separate noise diagnostic still fails all five comparisons.

Run the following selection in the full checkout. The audit run distributed these tests over CPU processes. The count is by distinct test ID and includes the fixture rerun once.

```bash
"$py" -m pytest -p no:cacheprovider -q -rs \
    tests/test_adversarial_healthcare{,_power,_r2,_r4,_r5,_r6,_unseen_text}_dgps.py \
    tests/test_{assertion_lexical_controls,tokenizer_surface_controls,neural_text,neural_mil,neural_numeric,clinical_splade}.py \
    tests/test_{swarm_bench_v1,swarm_featurizer_v2,unified_v34,unified_v35,round4_tensor,swarm_support_r4,round4_trial}.py \
    tests/test_audit_r4_{integrity,support,rmst}.py tests/test_round4_probe_gate.py
```

## Public development experiments

The following commands can be slow on CPU. They write outside the checkout. Historical baseline predictions already exist in `docs/swarm/round4/corrected`. Use the archived runner for the historical pairing and the present runner for the four explicit switches and support diagnostics. Each pairs the same draw and seed. Compare numerical outputs, as runtime and file bytes can change on rerun.

```bash
mkdir "$scratch/archived_centered"
(
    cd "$OCI_ROUND4_ARCHIVE"
    export PYTHONPATH="$PWD"
    for law in r4_01 r5_{01..08}
    do
        "$py" -m scripts.swarm.round4_dev "$law" centered "$scratch/archived_centered"
    done
)
for law in r5_02 r5_08
do
    for mode in baseline signed_only center_only centered
    do
        "$py" -m scripts.swarm.round4_dev "$law" "$mode" "$scratch/factorial"
    done
done
for law in r5_03 r5_05
do
    "$py" -m scripts.swarm.round4_dev "$law" baseline "$scratch/support"
done
"$py" -m scripts.swarm.round4_factorial "$scratch/components.csv"
cmp "$scratch/components.csv" "$response/components.csv"
"$py" -m docs.swarm.round4_response.pair_screen "$scratch/pair_screen.csv"
cmp "$scratch/pair_screen.csv" "$response/pair_screen.csv"
```

## Release checks

The following command **exits nonzero** on the stored results. All five noise comparisons fail. Keep this exit status visible in any release decision.

```bash
"$py" -m scripts.swarm.post_round4_probes check "$response/probes"
```

To run new checks from scratch in the same environment, use the command below. Each job can also run in its own process with the job name in place of `all`, followed by `check` on the resulting directory.

```bash
"$py" -m scripts.swarm.post_round4_probes all "$scratch/probes"
```
