# Reproducing the PFN audit

The [main report](../pfn_foundations_audit_2026-12-18.md) covers checkout `669ce42a7ddd559cf44ea8cf62ce2f9460dba105` and the fixed `SparseTabularCausalPFN` run described by [train_args.json](./train_args.json). The frozen step-5,200 model used mixed-precision ridge and FP32 evaluation attention. The SHA-256 of the checkpoint was `2a12a6d0c5e8bfd665bc4ccee54872a790558459cc225e220e75098c49a79ca6`. The checkpoint itself is not bundled. The prior SHA-256 was `7e92f60dc9a16fb6d01f52747776706ade075f70b8e5358b8d565988587cf086`.

## Recompute the numbers from the saved synthetic results

Run from the repository root with the project Python environment, including NumPy, pandas and Matplotlib. This section uses no GPU and needs no checkpoint or training cache. The two scripts print additional diagnostics. `summarize.py` also regenerates tables and the figure. Output tables use proportions, except for explicitly percentage-valued gain columns. Multiply risk differences by 100 for percentage points.

```bash
audit=reports/pfn_foundations_audit_2026-12-18
python "$audit/score.py"
python "$audit/summarize.py"
```

- `monitors.jsonl` holds selected fields for the five evaluations. `draws.jsonl.gz` holds step, mean context size and gains keyed by training seed. The logged gains are measured before the update.
- `prefix.jsonl.gz` is a simple random sample without replacement of 12,000 of 62,400 study draws, permutation seed 1918. The replay checks the mean context size for every step and looks up every study seed in the production log. The exposure table uses direct structural supports. All columns can still be statistically correlated. In the duplicate check a conflict requires residual normalized MSE above 1e−10.
- `panels0.jsonl.gz` and `panels1.jsonl.gz` contain 768 model invocations. In `stress.csv`, `obs=0` means randomized and `obs=1` means measured confounding by A. In `confounding.csv` the −1 row reverses that preference. `ard` denotes the raw treatment fit. `cells` uses all eight combinations of the original three binary variables, which gives privileged knowledge of which columns to use in the 500-column setting. The report compares cells only at width three. For the column-permutation test, compare predictions alone since internal indices are in permuted coordinates. In `gates.csv` the recorded gate is the pre-intervention learned value. In `exact.csv` the intermediate column `hist` excludes the attention logits.
- `nulls.jsonl.gz` uses 32 independent seeds. For the full directional difference, double the half-difference and interval printed by `summarize.py`. `exact.jsonl.gz` uses fixed cell counts. `queryprobe.jsonl.gz` uses generated input records and does not run the PFN. `designprobe.json` describes planned selections and the challenge audit.

## Replay the experiments

Make a fresh working copy for each later model. Outputs are written next to the scripts. Fresh uncompressed JSONL results take precedence over the archived compressed results. A later checkpoint changes the stress tests. The archived learning curves are specific to the original run. Rebuild the log extracts separately before drawing conclusions about the learning trajectory of a different run.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
cp -R reports/pfn_foundations_audit_2026-12-18/. "$work/"
export PFN_AUDIT_RUN=/path/to/trusted/directory/containing/checkpoint.pt
python "$work/panels.py" 0
python "$work/panels.py" 1
python "$work/gateprobe.py"
python "$work/nullprobe.py"
python "$work/exactprobe.py"
python "$work/summarize.py"
```

The CUDA scripts load an evaluation copy and make no optimizer updates. The gate and attention diagnostics apply only to that process. The original probes ran on local A6000 GPUs. No treatment labels, outcomes or model inputs from a sealed test set are required.

To regenerate the prior and input diagnostics at the pinned checkout use the following commands. `designprobe.py` reads the mixed RMST cache's training cohort index and manifest. `prefix.py` uses seven CPU processes and `queryprobe.py` uses four. The final command regenerates the tables. Never compare changes to a prior using the old run's recorded gains as though those gains belonged to the new prior.

```bash
python "$work/prefix.py" 12000
python "$work/queryprobe.py"
python "$work/designprobe.py"
python "$work/summarize.py"
```
