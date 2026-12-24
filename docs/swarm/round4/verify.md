# Rechecking Round 4

R6 has been used. Keep the results as regression evidence. A fresh comparison requires fresh laws. The commands below only read the held-out predictions. The two generator checks independently inspect the finite populations and compare the cohort fingerprints to the declared development roster.

For the current driver, use the [publication integrity check](integrity.md). The commands below run the archived numerical scorer in its original environment. The historical test selection at the end records the original run. See the [audit response](../round4_response/report.md) for expanded verification.

## Reproduce the scores from the frozen outputs

From the swarm lab root, in Bash, use the offline environment and local TinyOncBERT directory described in the seal and `oci/swarm_pipeline/neural_text.py`. The model files are external to Git. Single-thread numerical libraries matter for byte-level fingerprints. The hashes here point to one particular execution.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
py="$HOME/thisenv/bin/python"
out="$PWD/docs/swarm/round4"
scratch="$(mktemp -d)"
rev=82949bab7955645065e5b016f7f3b068d9c0ab8a
git archive "$rev" oci benchmarks scripts tests docs/swarm/round4 pyproject.toml |
    tar -xf - -C "$scratch"
cd "$scratch"
export PYTHONPATH="$scratch"
seal=6429003a5c17ade88e9c097b9118dc3166c68f9aec4fdb137d8734a35fc1f3c5
index=f90423aeb44173169136f7d4fad9375e21e656593d4036625dbfb0cdb2f69435
"$py" -m scripts.swarm.round4_trial verify "$out" --seal "$seal" --frozen "$index"
"$py" "$out/inspect_truth.py"
"$py" "$out/inspect_roster.py"
"$py" "$out/summarize.py" "$out" "$scratch/regenerated"
for artifact in summary.json draws.csv pilot.csv corrected.csv
do
    cmp "$out/$artifact" "$scratch/regenerated/$artifact"
done
```

The last scorer line should contain `9ba3d0e1a7e01c3b765e997c0564031bacf4ccab074e77d7099578493816975c`. The independent checks should report no collisions. The sorted hashes of the 16 scrubbed inputs and targets should be `62b5dd5deb1cfe95a21e96455cc4d54e07a270e88c137ec5a1c8589b5151a841` and `e95c97d2749487f97269ebef3ea4268a29284c633182f238bf6a02ada1b09d4f`.

`verify` checks the code inventory, declared methods and seed, text model files, regenerated input and target roster, launch and job digests, complete prediction inventory, individual payloads and recalculated scores. The summary program checks selected numerical losses from the saved arrays independently of the score extractor. `inspect_roster.py` and `inspect_truth.py` are portable, formatted copies of the honesty agent’s checks. Run them with assertions enabled. The record in `honesty.md` predates launch. Local hashes establish consistency with these checkpoints. They cannot establish access denial, an independent timestamp or absence of other runs elsewhere.

## Reconstruct the separate development pilot source

The exact pilot command used the stored runner in both copies. To reconstruct those copies without fitting anything, start in the swarm lab root.

```bash
set -euo pipefail
pilot="$PWD/docs/swarm/round4/pilot"
dev="$(mktemp -d)"
mkdir "$dev/baseline"
git archive bf06c95077a9371b6349abd0d46ea3f8fd974e83 oci benchmarks scripts tests pyproject.toml |
    tar -xf - -C "$dev/baseline"
cp "$pilot/runner.py.txt" "$dev/baseline/scripts/swarm/round4_dev.py"
cp -a "$dev/baseline" "$dev/centered"
cd "$dev/centered"
patch -p1 < "$pilot/centered.patch"
sha256sum -c "$pilot/centered.sha256"
```

The command pattern was `python -m scripts.swarm.round4_dev LAW METHOD OUTPUT_DIRECTORY` with the matching source directory as working directory and Python path. Methods are `baseline` and `centered`. The only laws were `r4_01` and `r5_01` through `r5_08`, each on development draw zero. The pilot score files preserve the original scorer, which can output a zero rank correlation for a flat prediction. The CSV leaves undefined correlations blank. Both methods in the held-out trial share the final fixes. The post-score development check in `corrected/` uses the frozen trial baseline on all nine original development draws with `scripts/swarm/round4_dev.py` from the trial archive.

## Additional public checks

For the five separate, public probing studies, use the exported trial archive as working directory and Python path. Invoke `"$py" "$out/public_probes.py" INDEX EMPTY_RESULTS_DIR` for indices 1 through 5, with an existing output directory. This step fits estimators on public fixtures and can be slow. The public checks have no access to study data through their estimator interface other than the synthetic fixtures built by the public probe functions.

## Test selection

Run in the **full swarm lab** with the same CPU and thread settings as above. The final command is the two-test repeat. These selections cover 72 distinct tests. The legacy merger tests require the historical JSON fixtures under `docs/swarm`. An optional R5 branch also checks historical local shards and arrays when available.

```bash
export PYTHONPATH="$PWD"
py="$HOME/thisenv/bin/python"
"$py" -m pytest -q tests/test_round4_tensor.py tests/test_swarm_support_r4.py \
    tests/test_round4_trial.py tests/test_assertion_lexical_controls.py
"$py" -m pytest -q tests/test_adversarial_healthcare_r6_dgps.py tests/test_unified_v35.py \
    -k 'adversarial_healthcare_r6 or cross_visit_sentence or swap_symmetry or v35_phase4 or v35_phase2_modality or rloss_baseline or neural_text_patient'
"$py" -m pytest -q tests/test_unified_v35.py \
    -k 'round3 or a60 or a0b or f49_1 or f49_2 or f49_6'
"$py" -m pytest -q tests/test_unified_v35.py -k 'a0b3_a0b4 or a60_4_sealed'
```
